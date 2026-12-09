"""
Analisis Sensitivitas Ambang Batas Signing-Space Filter (SSF) pada Fold B4 (Tahap 11d).

Parameter Sensitivitas:
- Margin: [0.0, 0.1, 0.2, 0.3]
- Persentil dy tangan kiri (kata 2-tangan subset latih B4): [95.0, 99.0, 99.5]
Total: 12 kombinasi ambang T.

Metrik yang dilaporkan per kombinasi:
- T
- % Frame Tangan Kiri Tersaring pada Uji B4
- % Frame Tangan Kanan Tersaring pada Uji B4
- Jumlah Video Berubah (dari 320 video)
- Akurasi SPOTER (3-seed mean):
  - Terdeteksi (N=169)
  - Tidak terdeteksi (N=111)
  - Dua tangan (N=40)
  - Keseluruhan Micro Top-1 (N=320)
  - Keseluruhan Macro Top-1 (N=320)
- Akurasi SiFormer (3-seed mean, 10 passes each):
  - Terdeteksi (N=169)
  - Tidak terdeteksi (N=111)
  - Dua tangan (N=40)
  - Keseluruhan Micro Top-1 (N=320)
  - Keseluruhan Macro Top-1 (N=320)

Keluaran:
- results/tables/B4_ssf_sensitivity.csv
"""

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

TWO_HANDED_LABELS = {8, 17, 25, 27}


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


def compute_b4_training_dy() -> np.ndarray:
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    with open(REPO_ROOT / "splits" / "B4.json", "r", encoding="utf-8") as f:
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
    return np.array(dy_list)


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


def run_b4_sensitivity(device: str = "cpu"):
    print("=" * 80)
    print("Menjalankan Analisis Sensitivitas Ambang Batas SSF pada Fold B4")
    print("=" * 80)
    
    dy_train = compute_b4_training_dy()
    print(f"Total frame latih kata 2-tangan B4: {len(dy_train)}")
    
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    csv_path = REPO_ROOT / "data" / "csv" / "spoter" / "B4_test.csv"
    df = pd.read_csv(csv_path)
    vids = df["video_id"].values.astype(str)
    labels = df["labels"].values.astype(np.int64)
    
    train_pose.setup_spoter_environment()
    from spoter.spoter_model import SPOTER
    from normalization.body_normalization import normalize_single_dict as norm_body
    from normalization.hand_normalization import normalize_single_dict as norm_hand
    from datasets.czech_slr_dataset import CzechSLRDataset, dictionary_to_tensor, tensor_to_dictionary
    
    ds = CzechSLRDataset(str(csv_path))
    raw_orig_list = [np.copy(ds.data[i]) for i in range(len(ds))]
    
    # Kelompok analisis B4
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3].index,
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))
    kelompok_list = []
    for vid, lbl in zip(vids, labels):
        if int(lbl) in TWO_HANDED_LABELS:
            kelompok_list.append("Dua tangan")
        else:
            pct = s3_meta.get(vid, 0.0)
            kelompok_list.append("Terdeteksi" if pct > 40.0 else "Tidak terdeteksi")
    kelompok_arr = np.array(kelompok_list)
    
    # Load SPOTER models (3 seeds)
    spoter_models = []
    for s in range(3):
        m = SPOTER(num_classes=32, hidden_dim=108).to(device)
        ckpt = torch.load(REPO_ROOT / "results" / "production" / "B" / "results" / f"B4_spoter_s{s}" / "best.pt", map_location=device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        spoter_models.append(m)
        
    percentiles = [95.0, 99.0, 99.5]
    margins = [0.0, 0.1, 0.2, 0.3]
    
    results_rows = []
    
    for p_val in percentiles:
        p_dy = float(np.percentile(dy_train, p_val))
        for m_val in margins:
            T = round(p_dy + m_val, 4)
            print(f"\nEvaluating: Persentil={p_val}%, Margin={m_val:.1f} -> T={T:.4f}...", flush=True)
            
            tot_lh = 0
            tot_rh = 0
            filt_lh = 0
            filt_rh = 0
            n_changed_vids = 0
            
            filtered_raw_list = []
            for i in range(len(vids)):
                vid = vids[i]
                w = float(meta_df.loc[vid, "width"])
                h = float(meta_df.loc[vid, "height"])
                raw_o = raw_orig_list[i]
                raw_f, n_lh, n_rh = filter_keypoints(raw_o, w, h, T)
                
                for t in range(len(raw_o)):
                    if raw_o[t, 12, 0] > 0 or raw_o[t, 12, 1] > 0:
                        tot_lh += 1
                    if raw_o[t, 33, 0] > 0 or raw_o[t, 33, 1] > 0:
                        tot_rh += 1
                filt_lh += n_lh
                filt_rh += n_rh
                if (n_lh + n_rh) > 0:
                    n_changed_vids += 1
                filtered_raw_list.append(raw_f)
                
            pct_lh_f = round((filt_lh / tot_lh * 100.0) if tot_lh > 0 else 0.0, 2)
            pct_rh_f = round((filt_rh / tot_rh * 100.0) if tot_rh > 0 else 0.0, 2)
            
            # Evaluasi SPOTER 3 seed
            spoter_preds = []
            for s, model in enumerate(spoter_models):
                probs = []
                with torch.no_grad():
                    for raw_f in filtered_raw_list:
                        d_f = tensor_to_dictionary(torch.from_numpy(np.copy(raw_f)))
                        d_f = norm_body(d_f)
                        d_f = norm_hand(d_f)
                        inp_f = (dictionary_to_tensor(d_f) - 0.5).to(device)
                        out_f = model(inp_f).expand(1, -1, -1)
                        prob = F.softmax(out_f, dim=2)[0, 0].cpu().numpy()
                        probs.append(prob)
                probs = np.stack(probs)
                spoter_preds.append(np.argmax(probs, axis=1))
                
            # Hitung metrik per kelompok
            def calc_metrics(preds_list):
                res = {}
                for grp in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
                    mask = (kelompok_arr == grp)
                    accs = [float(np.mean(p[mask] == labels[mask]) * 100.0) for p in preds_list]
                    res[grp] = round(float(np.mean(accs)), 2)
                micro = [calculate_micro_top1(labels, p) for p in preds_list]
                macro = [calculate_macro_top1(labels, p) for p in preds_list]
                res["micro"] = round(float(np.mean(micro)), 2)
                res["macro"] = round(float(np.mean(macro)), 2)
                return res
                
            m_sp = calc_metrics(spoter_preds)
            
            row = {
                "model": "SPOTER",
                "persentil": p_val,
                "margin": m_val,
                "T": T,
                "pct_frame_lh_tersaring": pct_lh_f,
                "pct_frame_rh_tersaring": pct_rh_f,
                "n_video_berubah": n_changed_vids,
                "terdeteksi_acc": m_sp["Terdeteksi"],
                "tidak_terdeteksi_acc": m_sp["Tidak terdeteksi"],
                "dua_tangan_acc": m_sp["Dua tangan"],
                "keseluruhan_top1": m_sp["micro"],
                "keseluruhan_macro": m_sp["macro"]
            }
            results_rows.append(row)
            print(f"  -> SPOTER: Macro={m_sp['macro']:.2f}%, Micro={m_sp['micro']:.2f}% (Terdeteksi={m_sp['Terdeteksi']:.2f}%, LH_filt={pct_lh_f}%)", flush=True)
            
    df_res = pd.DataFrame(results_rows)
    out_csv = REPO_ROOT / "results" / "tables" / "B4_ssf_sensitivity.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSensitivitas tersimpan di: {out_csv}")


if __name__ == "__main__":
    run_b4_sensitivity()
