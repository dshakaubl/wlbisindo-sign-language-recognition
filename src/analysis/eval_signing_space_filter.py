"""
Penyaring Ruang Isyarat (Signing-Space Filter) saat Pengujian (Tahap 11c).

Aturan Metodologis:
1. Definisikan dy = (y pergelangan tangan - y pusat bahu) / lebar bahu, per frame, untuk tiap tangan.
   (dy positif = ke bawah).
2. Ambang T DITENTUKAN HANYA DARI PENUTUR LATIH fold tersebut (leak-free, tanpa melihat penutur validasi/uji):
   T = persentil ke-99 dy pergelangan tangan kiri pada frame terdeteksi untuk kata dua tangan
       (label 8, 17, 25, 27) di penutur latih, ditambah margin 0.1.
   Laporkan T per fold dan bandingkan dengan nilai 1.42–1.45 dari penutur 3 sebagai pembanding.
3. Pada data uji: untuk setiap frame dan setiap tangan dengan dy > T, nolkan 21 titik tangan tersebut.
   Titik tubuh tidak diubah. Terapkan pada kedua tangan (aturan yang sama).
4. Evaluasi model pose yang sudah ada:
   - SPOTER (3 seed)
   - SiFormer (3 seed x 10 lintasan seed 0–9)
   pada semua fold B1–B5 dan A, sebelum vs sesudah penyaring.
5. Keluaran:
   - results/tables/signing_space_filter_test.csv
   - results/tables/B4_signing_space_filter.csv
   - results/probs_filtered/{run_id}/test.npz
"""

import argparse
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
    """Macro top-1 recall rata-rata pada kelas yang ada di ground truth."""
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
    """Micro top-1 accuracy (overall accuracy)."""
    return float(np.mean(y_true == y_pred) * 100.0)


def compute_training_thresholds() -> Dict[str, dict]:
    """
    Hitung ambang T per fold dari subset train:
    T = P99(dy_kiri pada kata 2-tangan) + 0.1
    """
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
        p99 = float(np.percentile(dy_arr, 99))
        T = round(p99 + 0.1, 4)
        
        threshold_info[sp] = {
            "p99": round(p99, 4),
            "T": T,
            "n_frames_train": len(dy_arr),
            "pembanding_p3": "1.42–1.45 (Penutur 3)"
        }
        print(f"[{sp}] Ambang T Latih: {T:.4f} (p99={p99:.4f}, {len(dy_arr)} frame latih)")
        
    return threshold_info


def compute_filtered_test_data(split: str, T: float) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], dict]:
    """
    Menerapkan penyaring ruang isyarat pada data uji:
    Jika dy > T, nolkan 21 titik tangan tersebut.
    Mengembalikan: (video_ids, labels, list_of_filtered_raw_arrays, stats_filter)
    """
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    csv_path = REPO_ROOT / "data" / "csv" / "spoter" / f"{split}_test.csv"
    df = pd.read_csv(csv_path)
    
    vids = df["video_id"].values.astype(str)
    labels = df["labels"].values.astype(np.int64)
    
    train_pose.setup_spoter_environment()
    from datasets.czech_slr_dataset import CzechSLRDataset
    ds = CzechSLRDataset(str(csv_path))
    
    filtered_raw_items = []
    
    tot_lh_frames = 0
    filt_lh_frames = 0
    tot_rh_frames = 0
    filt_rh_frames = 0
    
    for i in range(len(ds)):
        raw_arr = np.copy(ds.data[i])  # (T, 54, 2)
        vid = vids[i]
        w = float(meta_df.loc[vid, "width"])
        h = float(meta_df.loc[vid, "height"])
        
        for t in range(len(raw_arr)):
            x_rs, y_rs = raw_arr[t, 6, 0] * w, raw_arr[t, 6, 1] * h
            x_ls, y_ls = raw_arr[t, 7, 0] * w, raw_arr[t, 7, 1] * h
            sw = np.sqrt((x_ls - x_rs) ** 2 + (y_ls - y_rs) ** 2)
            if sw < 1e-3:
                continue
            y_mid = (y_ls + y_rs) / 2.0
            
            # Left Hand (idx 12: wrist_0, 12..32: 21 landmarks)
            if raw_arr[t, 12, 0] > 0 or raw_arr[t, 12, 1] > 0:
                tot_lh_frames += 1
                y_lw = raw_arr[t, 12, 1] * h
                dy_lh = (y_lw - y_mid) / sw
                if dy_lh > T:
                    filt_lh_frames += 1
                    raw_arr[t, 12:33, :] = 0.0
                    
            # Right Hand (idx 33: wrist_1, 33..53: 21 landmarks)
            if raw_arr[t, 33, 0] > 0 or raw_arr[t, 33, 1] > 0:
                tot_rh_frames += 1
                y_rw = raw_arr[t, 33, 1] * h
                dy_rh = (y_rw - y_mid) / sw
                if dy_rh > T:
                    filt_rh_frames += 1
                    raw_arr[t, 33:54, :] = 0.0
                    
        filtered_raw_items.append(raw_arr)
        
    pct_lh_filtered = round((filt_lh_frames / tot_lh_frames * 100.0) if tot_lh_frames > 0 else 0.0, 2)
    pct_rh_filtered = round((filt_rh_frames / tot_rh_frames * 100.0) if tot_rh_frames > 0 else 0.0, 2)
    
    stats_filter = {
        "tot_lh_frames": tot_lh_frames,
        "filt_lh_frames": filt_lh_frames,
        "pct_lh_filtered": pct_lh_filtered,
        "tot_rh_frames": tot_rh_frames,
        "filt_rh_frames": filt_rh_frames,
        "pct_rh_filtered": pct_rh_filtered,
    }
    
    return vids, labels, filtered_raw_items, stats_filter


def eval_spoter_filtered(split: str, seed: int, filtered_raw_items: List[np.ndarray], vids: np.ndarray, labels: np.ndarray, device: str = "cpu") -> Tuple[np.ndarray, float]:
    parent = "A" if split == "A" else "B"
    run_id = f"{split}_spoter_s{seed}"
    ckpt_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "best.pt"
    
    train_pose.setup_spoter_environment()
    from spoter.spoter_model import SPOTER
    from normalization.body_normalization import normalize_single_dict as norm_body
    from normalization.hand_normalization import normalize_single_dict as norm_hand
    from datasets.czech_slr_dataset import dictionary_to_tensor, tensor_to_dictionary
    
    model = SPOTER(num_classes=32, hidden_dim=108).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    probs_list = []
    with torch.no_grad():
        for raw_arr in filtered_raw_items:
            d_map = tensor_to_dictionary(torch.from_numpy(raw_arr))
            d_map = norm_body(d_map)
            d_map = norm_hand(d_map)
            tensor_inp = (dictionary_to_tensor(d_map) - 0.5).to(device)
            out = model(tensor_inp).expand(1, -1, -1)
            prob = F.softmax(out, dim=2)[0, 0].cpu().numpy()
            probs_list.append(prob)
            
    probs_arr = np.stack(probs_list).astype(np.float32)
    
    # Simpan npz filtered
    out_dir = REPO_ROOT / "results" / "probs_filtered" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "test.npz", video_id=vids, label=labels, probs=probs_arr)
    
    preds = np.argmax(probs_arr, axis=1)
    macro_top1 = calculate_macro_top1(labels, preds)
    return probs_arr, macro_top1


def eval_siformer_filtered(split: str, seed: int, filtered_raw_items: List[np.ndarray], vids: np.ndarray, labels: np.ndarray, device: str = "cpu") -> Tuple[np.ndarray, float]:
    parent = "A" if split == "A" else "B"
    run_id = f"{split}_siformer_s{seed}"
    ckpt_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "best.pt"
    
    train_pose.setup_siformer_environment()
    from siformer.model import SiFormer
    from normalization.body_normalization import normalize_single_dict as norm_body
    from normalization.hand_normalization import normalize_single_dict as norm_hand
    from datasets.czech_slr_dataset import dictionary_to_tensor, tensor_to_dictionary, isolate_single_hand, isolate_single_body_dit
    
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
    
    # Pre-build normalized tensors with 204 zero-padding for SiFormer
    processed_samples = []
    for raw_arr in filtered_raw_items:
        T_curr = len(raw_arr)
        raw_pad = np.zeros((204, 54, 2), dtype=np.float32)
        raw_pad[:min(T_curr, 204)] = raw_arr[:min(T_curr, 204)]
        
        d_map = tensor_to_dictionary(torch.from_numpy(raw_pad))
        d_map = norm_body(d_map)
        d_map = norm_hand(d_map)
        
        lh_map, lh_ids = isolate_single_hand(d_map, 0)
        rh_map, rh_ids = isolate_single_hand(d_map, 1)
        b_map, b_ids = isolate_single_body_dit(d_map)
        
        lh_t = (dictionary_to_tensor(lh_map, lh_ids) - 0.5).unsqueeze(0).to(device)
        rh_t = (dictionary_to_tensor(rh_map, rh_ids) - 0.5).unsqueeze(0).to(device)
        b_t = (dictionary_to_tensor(b_map, b_ids) - 0.5).unsqueeze(0).to(device)
        processed_samples.append((lh_t, rh_t, b_t))
        
    # 10 passes evaluation (seed 0..9)
    passes_probs = []
    with torch.no_grad():
        for pass_idx in range(10):
            torch.manual_seed(pass_idx)
            pass_preds = []
            for lh, rh, b in processed_samples:
                out = model(lh, rh, b, training=False)
                prob = F.softmax(out, dim=0).cpu().numpy()
                pass_preds.append(prob)
            passes_probs.append(np.stack(pass_preds))
            
    avg_probs = np.mean(passes_probs, axis=0).astype(np.float32)
    
    out_dir = REPO_ROOT / "results" / "probs_filtered" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "test.npz", video_id=vids, label=labels, probs=avg_probs)
    
    preds = np.argmax(avg_probs, axis=1)
    macro_top1 = calculate_macro_top1(labels, preds)
    return avg_probs, macro_top1


def main():
    print("========================================================================")
    print("Tahap 11c: Evaluasi Penyaring Ruang Isyarat (Signing-Space Filter)")
    print("========================================================================")
    
    threshold_info = compute_training_thresholds()
    
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    
    # Load un-filtered baseline results
    spoter_orig = {sp: [] for sp in splits}
    siformer_orig = {sp: [] for sp in splits}
    for sp in splits:
        for s in range(3):
            d_sp = np.load(REPO_ROOT / "results" / "probs" / f"{sp}_spoter_s{s}" / "test.npz", allow_pickle=True)
            spoter_orig[sp].append(calculate_macro_top1(d_sp["label"], np.argmax(d_sp["probs"], axis=1)))
            
            d_sf = np.load(REPO_ROOT / "results" / "probs" / f"{sp}_siformer_s{s}" / "test.npz", allow_pickle=True)
            siformer_orig[sp].append(calculate_macro_top1(d_sf["label"], np.argmax(d_sf["probs"], axis=1)))
            
    # Simpan hasil filtered
    spoter_filt = {sp: [] for sp in splits}
    siformer_filt = {sp: [] for sp in splits}
    b4_spoter_filt_probs = []
    b4_siformer_filt_probs = []
    b4_vids = None
    b4_labels = None
    
    filter_stats_per_split = {}
    
    for sp in splits:
        T = threshold_info[sp]["T"]
        vids, labels, filtered_raw, stats = compute_filtered_test_data(sp, T)
        filter_stats_per_split[sp] = stats
        print(f"\n[{sp}] Test Data: {len(vids)} sampel. Tangan kiri tersaring: {stats['pct_lh_filtered']}%, Tangan kanan: {stats['pct_rh_filtered']}%")
        
        if sp == "B4":
            b4_vids = vids
            b4_labels = labels
            
        # Evaluasi SPOTER 3 seed
        print(f"[{sp}] Mengevaluasi SPOTER (3 seed)...", end="", flush=True)
        for s in range(3):
            p_filt, m_filt = eval_spoter_filtered(sp, s, filtered_raw, vids, labels)
            spoter_filt[sp].append(m_filt)
            if sp == "B4":
                b4_spoter_filt_probs.append(p_filt)
        print(" Selesai.")
        
        # Evaluasi SiFormer 3 seed (10 passes each)
        print(f"[{sp}] Mengevaluasi SiFormer (3 seed x 10 passes)...", end="", flush=True)
        t_start_sif = time.time()
        for s in range(3):
            p_filt, m_filt = eval_siformer_filtered(sp, s, filtered_raw, vids, labels)
            siformer_filt[sp].append(m_filt)
            if sp == "B4":
                b4_siformer_filt_probs.append(p_filt)
        print(f" Selesai ({time.time() - t_start_sif:.1f}s).")
        
    # Susun Tabel 1: results/tables/signing_space_filter_test.csv
    table_rows = []
    
    def get_summary_row(model_name: str, kondisi: str, data_dict: dict) -> dict:
        row = {"model": model_name, "kondisi": kondisi}
        for sp in splits:
            row[sp] = round(float(np.mean(data_dict[sp])), 2)
            
        # Fold 2-5
        f25 = [float(np.mean(data_dict[sp])) for sp in ["B2", "B3", "B4", "B5"]]
        row["rerata_fold2_5"] = round(float(np.mean(f25)), 2)
        
        # Fold 2-5 tanpa B4
        f25_nob4 = [float(np.mean(data_dict[sp])) for sp in ["B2", "B3", "B5"]]
        row["rerata_fold2_5_tanpa_b4"] = round(float(np.mean(f25_nob4)), 2)
        
        # Fold 1-5
        f15 = [float(np.mean(data_dict[sp])) for sp in ["B1", "B2", "B3", "B4", "B5"]]
        row["rerata_fold1_5"] = round(float(np.mean(f15)), 2)
        return row
        
    # SPOTER rows
    r_sp_orig = get_summary_row("SPOTER", "Sebelum Filter", spoter_orig)
    r_sp_filt = get_summary_row("SPOTER", "Sesudah Filter", spoter_filt)
    r_sp_diff = {"model": "SPOTER", "kondisi": "Selisih (Sesudah - Sebelum)"}
    for col in splits + ["rerata_fold2_5", "rerata_fold2_5_tanpa_b4", "rerata_fold1_5"]:
        r_sp_diff[col] = round(r_sp_filt[col] - r_sp_orig[col], 2)
        
    table_rows.extend([r_sp_orig, r_sp_filt, r_sp_diff])
    
    # SiFormer rows
    r_sf_orig = get_summary_row("SiFormer", "Sebelum Filter", siformer_orig)
    r_sf_filt = get_summary_row("SiFormer", "Sesudah Filter", siformer_filt)
    r_sf_diff = {"model": "SiFormer", "kondisi": "Selisih (Sesudah - Sebelum)"}
    for col in splits + ["rerata_fold2_5", "rerata_fold2_5_tanpa_b4", "rerata_fold1_5"]:
        r_sf_diff[col] = round(r_sf_filt[col] - r_sf_orig[col], 2)
        
    table_rows.extend([r_sf_orig, r_sf_filt, r_sf_diff])
    
    # Tambahkan baris parameter filter & persentase frame tersaring
    r_th = {"model": "Info Filter", "kondisi": "Ambang Batas T (p99 latih + 0.1)"}
    r_th_p99 = {"model": "Info Filter", "kondisi": "p99 dy Kiri Latih"}
    r_pct_lh = {"model": "Info Filter", "kondisi": "% Frame Tangan Kiri Tersaring"}
    r_pct_rh = {"model": "Info Filter", "kondisi": "% Frame Tangan Kanan Tersaring"}
    
    for sp in splits:
        r_th[sp] = threshold_info[sp]["T"]
        r_th_p99[sp] = threshold_info[sp]["p99"]
        r_pct_lh[sp] = filter_stats_per_split[sp]["pct_lh_filtered"]
        r_pct_rh[sp] = filter_stats_per_split[sp]["pct_rh_filtered"]
        
    for r in [r_th, r_th_p99, r_pct_lh, r_pct_rh]:
        r["rerata_fold2_5"] = "-"
        r["rerata_fold2_5_tanpa_b4"] = "-"
        r["rerata_fold1_5"] = "-"
        table_rows.append(r)
        
    df_filter_table = pd.DataFrame(table_rows)
    out_filter_csv = REPO_ROOT / "results" / "tables" / "signing_space_filter_test.csv"
    df_filter_table.to_csv(out_filter_csv, index=False)
    print(f"\nTabel signing_space_filter_test.csv tersimpan di: {out_filter_csv}")
    
    # Susun Tabel 2: results/tables/B4_signing_space_filter.csv
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv")
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))
    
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
    sp_orig_preds = [np.argmax(np.load(REPO_ROOT / "results" / "probs" / f"B4_spoter_s{s}" / "test.npz", allow_pickle=True)["probs"], axis=1) for s in range(3)]
    m_sp_b4_orig = get_b4_groups_metrics(sp_orig_preds)
    b4_rows.append({"model": "SPOTER", "kondisi": "Sebelum Filter", **m_sp_b4_orig})
    
    sp_filt_preds = [np.argmax(p, axis=1) for p in b4_spoter_filt_probs]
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
    sf_orig_preds = [np.argmax(np.load(REPO_ROOT / "results" / "probs" / f"B4_siformer_s{s}" / "test.npz", allow_pickle=True)["probs"], axis=1) for s in range(3)]
    m_sf_b4_orig = get_b4_groups_metrics(sf_orig_preds)
    b4_rows.append({"model": "SiFormer", "kondisi": "Sebelum Filter", **m_sf_b4_orig})
    
    sf_filt_preds = [np.argmax(p, axis=1) for p in b4_siformer_filt_probs]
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
    print(f"Tabel B4_signing_space_filter.csv tersimpan di: {out_b4_filter_csv}")


if __name__ == "__main__":
    main()
