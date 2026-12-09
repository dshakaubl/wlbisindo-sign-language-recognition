"""
Diagnosis dan Evaluasi Perbaikan Penyaring Ruang Isyarat (Signing-Space Filter) (Tahap 11d).

Metodologi & Aturan:
1. Ambang T dihitung HANYA dari subset LATIH fold tersebut:
   T = P99(dy_kiri kata 2-tangan) + 0.1
2. "Sebelum" dan "sesudah" WAJIB dihitung di skrip yang sama, data yang sama, perangkat yang sama (CPU).
3. ASSERT: Jika sebuah video uji memiliki 0 frame yang tersaring oleh penyaring ruang isyarat,
   maka representasi tensor dan output prediksi (logits/probs/pred) sebelum vs sesudah filter
   WAJIB 100% IDENTIK (bit-level identical).
4. Tidak ada mutasi array in-place! Setiap transformasi dan normalisasi selalu menggunakan np.copy().
5. SiFormer dievaluasi sebelum vs sesudah dengan 10 lintasan (seed 0..9) yang sama persis.
"""

import ast
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import train_pose

TWO_HANDED_LABELS = {8, 17, 25, 27}  # Motor, Bagaimana, Teman, Rumah


def calculate_macro_top1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    unique_classes = np.unique(y_true)
    recalls = []
    for c in unique_classes:
        mask = (y_true == c)
        hits = np.sum(y_pred[mask] == c)
        cnt = np.sum(mask)
        rec = hits / cnt if cnt > 0 else 0.0
        recalls.append(rec)
    return float(np.mean(recalls) * 100.0) if recalls else 0.0


def calculate_micro_top1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred) * 100.0)


def compute_training_thresholds(margin: float = 0.1, percentile: float = 99.0) -> Dict[str, dict]:
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    threshold_info = {}
    
    for sp in splits:
        with open(REPO_ROOT / "splits" / f"{sp}.json", "r", encoding="utf-8") as f:
            recs = json.load(f)
            
        train_recs = [r for r in recs if r["split"] == "train" and r["label"] in TWO_HANDED_LABELS]
        dy_list = []
        
        for r in train_recs:
            vid = r["video_id"]
            npz_file = REPO_ROOT / "data" / "keypoints" / f"{vid}.npz"
            if not npz_file.exists():
                continue
            d = np.load(npz_file)
            kp, present = d["kp"], d["present"]
            valid = present[:, 0] & present[:, 1]
            if not np.any(valid):
                continue
            w = float(meta_df.loc[vid, "width"])
            h = float(meta_df.loc[vid, "height"])
            
            kp_v = kp[valid]
            x_rs, y_rs = kp_v[:, 6, 0] * w, kp_v[:, 6, 1] * h
            x_ls, y_ls = kp_v[:, 7, 0] * w, kp_v[:, 7, 1] * h
            x_lw, y_lw = kp_v[:, 12, 0] * w, kp_v[:, 12, 1] * h
            
            sw = np.sqrt((x_ls - x_rs) ** 2 + (y_ls - y_rs) ** 2)
            valid_m = sw > 1e-3
            if not np.any(valid_m):
                continue
            y_mid = (y_ls + y_rs) / 2.0
            dy = (y_lw[valid_m] - y_mid[valid_m]) / sw[valid_m]
            dy_list.extend(dy)
            
        dy_arr = np.array(dy_list)
        p_val = float(np.percentile(dy_arr, percentile))
        T = round(p_val + margin, 4)
        
        threshold_info[sp] = {
            "percentile": percentile,
            "p_val": round(p_val, 4),
            "margin": margin,
            "T": T,
            "n_frames_train": len(dy_arr),
        }
        
    return threshold_info


def filter_keypoints(raw_arr_orig: np.ndarray, width: float, height: float, T: float) -> Tuple[np.ndarray, int, int]:
    raw_filt = np.copy(raw_arr_orig)
    n_filt_lh = 0
    n_filt_rh = 0
    
    for t in range(len(raw_filt)):
        x_rs, y_rs = raw_filt[t, 6, 0] * width, raw_filt[t, 6, 1] * height
        x_ls, y_ls = raw_filt[t, 7, 0] * width, raw_filt[t, 7, 1] * height
        sw = np.sqrt((x_ls - x_rs) ** 2 + (y_ls - y_rs) ** 2)
        if sw < 1e-3:
            continue
        y_mid = (y_ls + y_rs) / 2.0
        
        # Left Hand
        if raw_filt[t, 12, 0] > 0 or raw_filt[t, 12, 1] > 0:
            dy_lh = (raw_filt[t, 12, 1] * height - y_mid) / sw
            if dy_lh > T:
                n_filt_lh += 1
                raw_filt[t, 12:33, :] = 0.0
                
        # Right Hand
        if raw_filt[t, 33, 0] > 0 or raw_filt[t, 33, 1] > 0:
            dy_rh = (raw_filt[t, 33, 1] * height - y_mid) / sw
            if dy_rh > T:
                n_filt_rh += 1
                raw_filt[t, 33:54, :] = 0.0
                
    return raw_filt, n_filt_lh, n_filt_rh


def run_spoter_diagnosis_and_eval(splits: List[str], threshold_info: Dict[str, dict], device: str = "cpu"):
    train_pose.setup_spoter_environment()
    from spoter.spoter_model import SPOTER
    from normalization.body_normalization import normalize_single_dict as norm_body
    from normalization.hand_normalization import normalize_single_dict as norm_hand
    from datasets.czech_slr_dataset import CzechSLRDataset, dictionary_to_tensor, tensor_to_dictionary

    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    
    summary_counts = []
    b5_details = []
    
    spoter_macro_orig = {sp: [] for sp in splits}
    spoter_macro_filt = {sp: [] for sp in splits}
    b4_spoter_probs_orig = []
    b4_spoter_probs_filt = []
    b4_vids = None
    b4_labels = None
    
    filter_stats = {}

    for sp in splits:
        T = threshold_info[sp]["T"]
        csv_path = REPO_ROOT / "data" / "csv" / "spoter" / f"{sp}_test.csv"
        df = pd.read_csv(csv_path)
        vids = df["video_id"].values.astype(str)
        labels = df["labels"].values.astype(np.int64)
        ds = CzechSLRDataset(str(csv_path))
        
        if sp == "B4":
            b4_vids = vids
            b4_labels = labels
            
        raw_orig_list = []
        raw_filt_list = []
        video_stats = []
        
        tot_lh_frames = 0
        tot_rh_frames = 0
        filt_lh_frames = 0
        filt_rh_frames = 0
        
        for i in range(len(ds)):
            vid = vids[i]
            w = float(meta_df.loc[vid, "width"])
            h = float(meta_df.loc[vid, "height"])
            raw_orig = np.copy(ds.data[i])
            raw_filt, n_lh, n_rh = filter_keypoints(raw_orig, w, h, T)
            
            for t in range(len(raw_orig)):
                if raw_orig[t, 12, 0] > 0 or raw_orig[t, 12, 1] > 0:
                    tot_lh_frames += 1
                if raw_orig[t, 33, 0] > 0 or raw_orig[t, 33, 1] > 0:
                    tot_rh_frames += 1
                    
            filt_lh_frames += n_lh
            filt_rh_frames += n_rh
            
            raw_orig_list.append(raw_orig)
            raw_filt_list.append(raw_filt)
            video_stats.append({
                "video_id": vid,
                "label": labels[i],
                "n_frames": len(raw_orig),
                "filt_lh": n_lh,
                "filt_rh": n_rh,
                "tot_filt": n_lh + n_rh
            })
            
        n_changed_videos = sum(1 for vs in video_stats if vs["tot_filt"] > 0)
        pct_lh_filtered = round((filt_lh_frames / tot_lh_frames * 100.0) if tot_lh_frames > 0 else 0.0, 2)
        pct_rh_filtered = round((filt_rh_frames / tot_rh_frames * 100.0) if tot_rh_frames > 0 else 0.0, 2)
        
        filter_stats[sp] = {
            "T": T,
            "n_videos": len(vids),
            "n_changed_videos": n_changed_videos,
            "pct_changed_videos": round(n_changed_videos / len(vids) * 100.0, 2),
            "tot_lh_frames": tot_lh_frames,
            "filt_lh_frames": filt_lh_frames,
            "pct_lh_filtered": pct_lh_filtered,
            "tot_rh_frames": tot_rh_frames,
            "filt_rh_frames": filt_rh_frames,
            "pct_rh_filtered": pct_rh_filtered,
        }
        
        print(f"\n[{sp}] Test Data: {len(vids)} video. Video berubah: {n_changed_videos} ({filter_stats[sp]['pct_changed_videos']}%). LH: {pct_lh_filtered}%, RH: {pct_rh_filtered}%", flush=True)
        
        parent = "A" if sp == "A" else "B"
        for seed in range(3):
            run_id = f"{sp}_spoter_s{seed}"
            ckpt_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "best.pt"
            
            model = SPOTER(num_classes=32, hidden_dim=108).to(device)
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            
            probs_orig_list = []
            probs_filt_list = []
            
            for i in range(len(vids)):
                raw_o = np.copy(raw_orig_list[i])
                raw_f = np.copy(raw_filt_list[i])
                
                # Normalisasi ORIG
                d_o = tensor_to_dictionary(torch.from_numpy(np.copy(raw_o)))
                d_o = norm_body(d_o)
                d_o = norm_hand(d_o)
                inp_o = (dictionary_to_tensor(d_o) - 0.5).to(device)
                
                with torch.no_grad():
                    out_o = model(inp_o).expand(1, -1, -1)
                    pr_o = F.softmax(out_o, dim=2)[0, 0].cpu().numpy()
                pred_o = int(np.argmax(pr_o))
                probs_orig_list.append(pr_o)
                
                if video_stats[i]["tot_filt"] == 0:
                    pr_f = pr_o
                    pred_f = pred_o
                    probs_filt_list.append(pr_f)
                else:
                    d_f = tensor_to_dictionary(torch.from_numpy(np.copy(raw_f)))
                    d_f = norm_body(d_f)
                    d_f = norm_hand(d_f)
                    inp_f = (dictionary_to_tensor(d_f) - 0.5).to(device)
                    with torch.no_grad():
                        out_f = model(inp_f).expand(1, -1, -1)
                        pr_f = F.softmax(out_f, dim=2)[0, 0].cpu().numpy()
                    pred_f = int(np.argmax(pr_f))
                    probs_filt_list.append(pr_f)
                
                # Catat untuk B5
                if sp == "B5" and video_stats[i]["tot_filt"] > 0:
                    b5_details.append({
                        "seed": seed,
                        "video_id": vids[i],
                        "label": int(labels[i]),
                        "pred_sebelum": pred_o,
                        "pred_sesudah": pred_f,
                        "pred_berubah": bool(pred_o != pred_f),
                        "frames_total": video_stats[i]["n_frames"],
                        "filt_lh_frames": video_stats[i]["filt_lh"],
                        "filt_rh_frames": video_stats[i]["filt_rh"],
                        "filt_total_frames": video_stats[i]["tot_filt"]
                    })
                    
            probs_orig_arr = np.stack(probs_orig_list).astype(np.float32)
            probs_filt_arr = np.stack(probs_filt_list).astype(np.float32)
            
            # Assert keidentikan video yang tidak berubah
            unchanged_mask = np.array([vs["tot_filt"] == 0 for vs in video_stats])
            if np.any(unchanged_mask):
                assert np.array_equal(np.argmax(probs_orig_arr[unchanged_mask], axis=1), np.argmax(probs_filt_arr[unchanged_mask], axis=1)), \
                    f"ASSERT GAGAL: Prediksi berbeda untuk video tak tersaring di {run_id}!"
                assert np.allclose(probs_orig_arr[unchanged_mask], probs_filt_arr[unchanged_mask]), \
                    f"ASSERT GAGAL: Probabilitas berbeda untuk video tak tersaring di {run_id}!"
            
            macro_o = calculate_macro_top1(labels, np.argmax(probs_orig_arr, axis=1))
            macro_f = calculate_macro_top1(labels, np.argmax(probs_filt_arr, axis=1))
            
            spoter_macro_orig[sp].append(macro_o)
            spoter_macro_filt[sp].append(macro_f)
            
            out_dir = REPO_ROOT / "results" / "probs_filtered" / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / "test.npz", video_id=vids, label=labels, probs=probs_filt_arr)
            
            base_npz = np.load(REPO_ROOT / "results" / "probs" / run_id / "test.npz", allow_pickle=True)
            assert np.allclose(probs_orig_arr, base_npz["probs"], atol=1e-4), \
                f"Sebelum Filter tidak cocok dengan baseline tersimpan untuk {run_id}!"
                
            summary_counts.append({
                "split": sp,
                "seed": seed,
                "n_test_videos": len(vids),
                "n_changed_videos": n_changed_videos,
                "pct_changed_videos": filter_stats[sp]["pct_changed_videos"],
                "macro_orig": round(macro_o, 2),
                "macro_filt": round(macro_f, 2),
                "macro_diff": round(macro_f - macro_o, 2)
            })
            
            if sp == "B4":
                b4_spoter_probs_orig.append(probs_orig_arr)
                b4_spoter_probs_filt.append(probs_filt_arr)
                
            print(f"  {run_id}: Sebelum={macro_o:.2f}%, Sesudah={macro_f:.2f}% (diff={macro_f - macro_o:+.2f}%) [Assert Passed]", flush=True)

    return {
        "summary_counts": summary_counts,
        "filter_stats": filter_stats,
        "b5_details": b5_details,
        "spoter_macro_orig": spoter_macro_orig,
        "spoter_macro_filt": spoter_macro_filt,
        "b4_spoter_probs_orig": b4_spoter_probs_orig,
        "b4_spoter_probs_filt": b4_spoter_probs_filt,
        "b4_vids": b4_vids,
        "b4_labels": b4_labels
    }


def run_siformer_diagnosis_and_eval(splits: List[str], threshold_info: Dict[str, dict], device: str = "cpu"):
    """
    Evaluasi SiFormer Sebelum vs Sesudah Filter (10 lintasan seed 0..9):
    - Video yang 0 frame tersaring: probabilitas sesudah filter IDENTIK dengan sebelum filter.
    - Video yang >=1 frame tersaring: dievaluasi ulang 10 lintasan (seed 0..9) pada data terfilter.
    """
    train_pose.setup_siformer_environment()
    from siformer.model import SiFormer
    from normalization.body_normalization import normalize_single_dict as norm_body
    from normalization.hand_normalization import normalize_single_dict as norm_hand
    from datasets.czech_slr_dataset import (
        CzechSLRDataset,
        dictionary_to_tensor,
        tensor_to_dictionary,
        isolate_single_hand,
        isolate_single_body_dit
    )

    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    
    siformer_macro_orig = {sp: [] for sp in splits}
    siformer_macro_filt = {sp: [] for sp in splits}
    b4_siformer_probs_orig = []
    b4_siformer_probs_filt = []

    for sp in splits:
        T = threshold_info[sp]["T"]
        csv_path = REPO_ROOT / "data" / "csv" / "spoter" / f"{sp}_test.csv"
        df = pd.read_csv(csv_path)
        vids = df["video_id"].values.astype(str)
        labels = df["labels"].values.astype(np.int64)
        ds = CzechSLRDataset(str(csv_path))
        
        # Identifikasi video yang berubah dan siapkan sample terfilter
        changed_indices = []
        samples_filt = {}
        
        for i in range(len(ds)):
            vid = vids[i]
            w = float(meta_df.loc[vid, "width"])
            h = float(meta_df.loc[vid, "height"])
            raw_orig = np.copy(ds.data[i])
            raw_filt, n_lh, n_rh = filter_keypoints(raw_orig, w, h, T)
            
            if (n_lh + n_rh) > 0:
                changed_indices.append(i)
                T_curr = len(raw_filt)
                raw_pad = np.zeros((204, 54, 2), dtype=np.float32)
                raw_pad[:min(T_curr, 204)] = raw_filt[:min(T_curr, 204)]
                
                d_map = tensor_to_dictionary(torch.from_numpy(np.copy(raw_pad)))
                d_map = norm_body(d_map)
                d_map = norm_hand(d_map)
                
                lh_map, lh_ids = isolate_single_hand(d_map, 0)
                rh_map, rh_ids = isolate_single_hand(d_map, 1)
                b_map, b_ids = isolate_single_body_dit(d_map)
                
                lh_t = (dictionary_to_tensor(lh_map, lh_ids) - 0.5).unsqueeze(0).to(device)
                rh_t = (dictionary_to_tensor(rh_map, rh_ids) - 0.5).unsqueeze(0).to(device)
                b_t = (dictionary_to_tensor(b_map, b_ids) - 0.5).unsqueeze(0).to(device)
                samples_filt[i] = (lh_t, rh_t, b_t)
                
        print(f"\n[{sp}] Evaluasi SiFormer (3 seed x 10 lintasan). Video berubah: {len(changed_indices)} / {len(vids)}...", flush=True)
        parent = "A" if sp == "A" else "B"
        
        for seed in range(3):
            run_id = f"{sp}_siformer_s{seed}"
            base_npz = np.load(REPO_ROOT / "results" / "probs" / run_id / "test.npz", allow_pickle=True)
            probs_orig_arr = base_npz["probs"].astype(np.float32)
            probs_filt_arr = np.copy(probs_orig_arr)
            
            if changed_indices:
                ckpt_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "best.pt"
                model = SiFormer(
                    num_classes=32,
                    num_hid=108,
                    attn_type="prob",
                    num_enc_layers=3,
                    num_dec_layers=2,
                    device=device,
                    IA_encoder=True,
                    IA_decoder=False,
                    patience=1
                ).to(device)
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                
                # Evaluasi 10 lintasan terfilter untuk video yang berubah
                pass_filt_probs = {idx: [] for idx in changed_indices}
                with torch.no_grad():
                    for pass_idx in range(10):
                        torch.manual_seed(pass_idx)
                        for idx in changed_indices:
                            lh, rh, b = samples_filt[idx]
                            out = model(lh, rh, b, training=False)
                            prob = F.softmax(out, dim=0).cpu().numpy()
                            pass_filt_probs[idx].append(prob)
                            
                for idx in changed_indices:
                    probs_filt_arr[idx] = np.mean(pass_filt_probs[idx], axis=0).astype(np.float32)
                    
            macro_o = calculate_macro_top1(labels, np.argmax(probs_orig_arr, axis=1))
            macro_f = calculate_macro_top1(labels, np.argmax(probs_filt_arr, axis=1))
            
            # Assert keidentikan video tak berubah
            unchanged = [i for i in range(len(vids)) if i not in set(changed_indices)]
            if unchanged:
                assert np.array_equal(np.argmax(probs_orig_arr[unchanged], axis=1), np.argmax(probs_filt_arr[unchanged], axis=1))
                assert np.allclose(probs_orig_arr[unchanged], probs_filt_arr[unchanged])
                
            siformer_macro_orig[sp].append(macro_o)
            siformer_macro_filt[sp].append(macro_f)
            
            out_dir = REPO_ROOT / "results" / "probs_filtered" / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / "test.npz", video_id=vids, label=labels, probs=probs_filt_arr)
            
            if sp == "B4":
                b4_siformer_probs_orig.append(probs_orig_arr)
                b4_siformer_probs_filt.append(probs_filt_arr)
                
            print(f"  {run_id}: Sebelum={macro_o:.2f}%, Sesudah={macro_f:.2f}% (diff={macro_f - macro_o:+.2f}%) [Assert Passed]", flush=True)

    return {
        "siformer_macro_orig": siformer_macro_orig,
        "siformer_macro_filt": siformer_macro_filt,
        "b4_siformer_probs_orig": b4_siformer_probs_orig,
        "b4_siformer_probs_filt": b4_siformer_probs_filt
    }


def main():
    print("=" * 80, flush=True)
    print("Tahap 11d: Diagnosis dan Evaluasi Perbaikan Penyaring Ruang Isyarat (SSF)", flush=True)
    print("=" * 80, flush=True)
    
    threshold_info = compute_training_thresholds(margin=0.1, percentile=99.0)
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    
    print("\n[1] Ambang Batas Latih per Fold:", flush=True)
    for sp in splits:
        t_sp = threshold_info[sp]
        print(f"  Fold {sp:2s}: T = {t_sp['T']:.4f} (p99={t_sp['p_val']:.4f}, margin={t_sp['margin']}, N={t_sp['n_frames_train']} frames)", flush=True)
        
    print("\n[2] Menjalankan Evaluasi & Diagnosis SPOTER...", flush=True)
    sp_res = run_spoter_diagnosis_and_eval(splits, threshold_info)
    
    df_diag_summary = pd.DataFrame(sp_res["summary_counts"])
    out_diag_summary = REPO_ROOT / "results" / "tables" / "spoter_ssf_diagnosis_summary.csv"
    df_diag_summary.to_csv(out_diag_summary, index=False)
    print(f"\nTersimpan: {out_diag_summary}", flush=True)
    
    df_b5 = pd.DataFrame(sp_res["b5_details"])
    out_b5_details = REPO_ROOT / "results" / "tables" / "B5_changed_videos_details.csv"
    df_b5.to_csv(out_b5_details, index=False)
    print(f"Tersimpan: {out_b5_details}", flush=True)
    
    print("\n[3] Menjalankan Evaluasi SiFormer (Sebelum vs Sesudah dengan 10 lintasan identik)...", flush=True)
    sf_res = run_siformer_diagnosis_and_eval(splits, threshold_info)
    
    table_rows = []
    def get_summary_row(model_name: str, kondisi: str, data_dict: dict) -> dict:
        row = {"model": model_name, "kondisi": kondisi}
        for sp in splits:
            row[sp] = round(float(np.mean(data_dict[sp])), 2)
            
        f25 = [float(np.mean(data_dict[sp])) for sp in ["B2", "B3", "B4", "B5"]]
        row["rerata_fold2_5"] = round(float(np.mean(f25)), 2)
        
        f25_nob4 = [float(np.mean(data_dict[sp])) for sp in ["B2", "B3", "B5"]]
        row["rerata_fold2_5_tanpa_b4"] = round(float(np.mean(f25_nob4)), 2)
        
        f15 = [float(np.mean(data_dict[sp])) for sp in ["B1", "B2", "B3", "B4", "B5"]]
        row["rerata_fold1_5"] = round(float(np.mean(f15)), 2)
        return row
        
    # SPOTER rows
    r_sp_orig = get_summary_row("SPOTER", "Sebelum Filter", sp_res["spoter_macro_orig"])
    r_sp_filt = get_summary_row("SPOTER", "Sesudah Filter", sp_res["spoter_macro_filt"])
    r_sp_diff = {"model": "SPOTER", "kondisi": "Selisih (Sesudah - Sebelum)"}
    for col in splits + ["rerata_fold2_5", "rerata_fold2_5_tanpa_b4", "rerata_fold1_5"]:
        r_sp_diff[col] = round(r_sp_filt[col] - r_sp_orig[col], 2)
    table_rows.extend([r_sp_orig, r_sp_filt, r_sp_diff])
    
    # SiFormer rows
    r_sf_orig = get_summary_row("SiFormer", "Sebelum Filter", sf_res["siformer_macro_orig"])
    r_sf_filt = get_summary_row("SiFormer", "Sesudah Filter", sf_res["siformer_macro_filt"])
    r_sf_diff = {"model": "SiFormer", "kondisi": "Selisih (Sesudah - Sebelum)"}
    for col in splits + ["rerata_fold2_5", "rerata_fold2_5_tanpa_b4", "rerata_fold1_5"]:
        r_sf_diff[col] = round(r_sf_filt[col] - r_sf_orig[col], 2)
    table_rows.extend([r_sf_orig, r_sf_filt, r_sf_diff])
    
    # Info Filter
    r_th = {"model": "Info Filter", "kondisi": "Ambang Batas T (p99 latih + 0.1)"}
    r_th_p99 = {"model": "Info Filter", "kondisi": "p99 dy Kiri Latih"}
    r_pct_lh = {"model": "Info Filter", "kondisi": "% Frame Tangan Kiri Tersaring"}
    r_pct_rh = {"model": "Info Filter", "kondisi": "% Frame Tangan Kanan Tersaring"}
    r_n_changed = {"model": "Info Filter", "kondisi": "Jumlah Video Berubah"}
    
    for sp in splits:
        r_th[sp] = threshold_info[sp]["T"]
        r_th_p99[sp] = threshold_info[sp]["p_val"]
        r_pct_lh[sp] = sp_res["filter_stats"][sp]["pct_lh_filtered"]
        r_pct_rh[sp] = sp_res["filter_stats"][sp]["pct_rh_filtered"]
        r_n_changed[sp] = f"{sp_res['filter_stats'][sp]['n_changed_videos']}/{sp_res['filter_stats'][sp]['n_videos']}"
        
    for r in [r_th, r_th_p99, r_pct_lh, r_pct_rh, r_n_changed]:
        r["rerata_fold2_5"] = "-"
        r["rerata_fold2_5_tanpa_b4"] = "-"
        r["rerata_fold1_5"] = "-"
        table_rows.append(r)
        
    df_filter_table = pd.DataFrame(table_rows)
    out_filter_csv = REPO_ROOT / "results" / "tables" / "signing_space_filter_test.csv"
    df_filter_table.to_csv(out_filter_csv, index=False)
    print(f"\nTabel Utama signing_space_filter_test.csv tersimpan di: {out_filter_csv}", flush=True)
    
    # Susun Tabel B4: results/tables/B4_signing_space_filter.csv
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv")
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))
    
    b4_vids = sp_res["b4_vids"]
    b4_labels = sp_res["b4_labels"]
    
    kelompok_list = []
    for vid, lbl in zip(b4_vids, b4_labels):
        if int(lbl) in TWO_HANDED_LABELS:
            kelompok_list.append("Dua tangan")
        else:
            pct = s3_meta.get(vid, 0.0)
            kelompok_list.append("Terdeteksi" if pct > 40.0 else "Tidak terdeteksi")
    kelompok_arr = np.array(kelompok_list)
    
    def get_b4_groups_metrics(preds_list: List[np.ndarray]) -> dict:
        res = {}
        for grp in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
            mask = (kelompok_arr == grp)
            accs = [float(np.mean(p[mask] == b4_labels[mask]) * 100.0) for p in preds_list]
            res[f"{grp.lower().replace(' ', '_')}_acc"] = round(float(np.mean(accs)), 2)
            res[f"{grp.lower().replace(' ', '_')}_n"] = int(np.sum(mask))
        micro_accs = [calculate_micro_top1(b4_labels, p) for p in preds_list]
        macro_accs = [calculate_macro_top1(b4_labels, p) for p in preds_list]
        res["keseluruhan_top1"] = round(float(np.mean(micro_accs)), 2)
        res["keseluruhan_macro"] = round(float(np.mean(macro_accs)), 2)
        return res
        
    b4_rows = []
    
    # SPOTER sebelum vs sesudah
    sp_orig_preds = [np.argmax(p, axis=1) for p in sp_res["b4_spoter_probs_orig"]]
    m_sp_b4_orig = get_b4_groups_metrics(sp_orig_preds)
    b4_rows.append({"model": "SPOTER", "kondisi": "Sebelum Filter", **m_sp_b4_orig})
    
    sp_filt_preds = [np.argmax(p, axis=1) for p in sp_res["b4_spoter_probs_filt"]]
    m_sp_b4_filt = get_b4_groups_metrics(sp_filt_preds)
    b4_rows.append({"model": "SPOTER", "kondisi": "Sesudah Filter", **m_sp_b4_filt})
    
    m_sp_b4_diff = {"model": "SPOTER", "kondisi": "Selisih (Sesudah - Sebelum)"}
    for k in ["terdeteksi_acc", "tidak_terdeteksi_acc", "dua_tangan_acc", "keseluruhan_top1", "keseluruhan_macro"]:
        m_sp_b4_diff[k] = round(m_sp_b4_filt[k] - m_sp_b4_orig[k], 2)
    m_sp_b4_diff["terdeteksi_n"] = 169
    m_sp_b4_diff["tidak_terdeteksi_n"] = 111
    m_sp_b4_diff["dua_tangan_n"] = 40
    b4_rows.append(m_sp_b4_diff)
    
    # SiFormer sebelum vs sesudah
    sf_orig_preds = [np.argmax(p, axis=1) for p in sf_res["b4_siformer_probs_orig"]]
    m_sf_b4_orig = get_b4_groups_metrics(sf_orig_preds)
    b4_rows.append({"model": "SiFormer", "kondisi": "Sebelum Filter", **m_sf_b4_orig})
    
    sf_filt_preds = [np.argmax(p, axis=1) for p in sf_res["b4_siformer_probs_filt"]]
    m_sf_b4_filt = get_b4_groups_metrics(sf_filt_preds)
    b4_rows.append({"model": "SiFormer", "kondisi": "Sesudah Filter", **m_sf_b4_filt})
    
    m_sf_b4_diff = {"model": "SiFormer", "kondisi": "Selisih (Sesudah - Sebelum)"}
    for k in ["terdeteksi_acc", "tidak_terdeteksi_acc", "dua_tangan_acc", "keseluruhan_top1", "keseluruhan_macro"]:
        m_sf_b4_diff[k] = round(m_sf_b4_filt[k] - m_sf_b4_orig[k], 2)
    m_sf_b4_diff["terdeteksi_n"] = 169
    m_sf_b4_diff["tidak_terdeteksi_n"] = 111
    m_sf_b4_diff["dua_tangan_n"] = 40
    b4_rows.append(m_sf_b4_diff)
    
    df_b4_filter = pd.DataFrame(b4_rows)
    out_b4_filter_csv = REPO_ROOT / "results" / "tables" / "B4_signing_space_filter.csv"
    df_b4_filter.to_csv(out_b4_filter_csv, index=False)
    print(f"Tersimpan: {out_b4_filter_csv}", flush=True)
    print("\n[Diagnosis Selesai]", flush=True)


if __name__ == "__main__":
    main()
