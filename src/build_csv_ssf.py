"""
Membangun Dataset CSV Pose dengan Signing-Space Filter (SSF) untuk Pelatihan Ulang (Tahap 11d).

Aturan:
1. Ambang T ditentukan HANYA dari penutur latih fold tersebut:
   T = P99(dy_kiri kata 2-tangan) + 0.1
   Simpan T per fold di data/csv_ssf/thresholds.json.
2. Penyaring diterapkan pada train, val, DAN test:
   Untuk setiap frame t dan setiap tangan:
   Jika dy > T, 21 landmark tangan tersebut di-nolkan.
   Titik tubuh tidak diubah.
3. Menghasilkan:
   - data/csv_ssf/spoter/{split}_{train,val,test}.csv
   - data/csv_ssf/siformer/{split}_{train,val,test}.csv
4. Format CSV harus identik dengan CSV asli (111 kolom).
"""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

TWO_HANDED_LABELS = {8, 17, 25, 27}

BODY_IDENTIFIERS = [
    "nose", "neck", "rightEye", "leftEye", "rightEar", "leftEar",
    "rightShoulder", "leftShoulder", "rightElbow", "leftElbow",
    "rightWrist", "leftWrist"
]

HAND_IDENTIFIERS = [
    "wrist", "indexTip", "indexDIP", "indexPIP", "indexMCP",
    "middleTip", "middleDIP", "middlePIP", "middleMCP",
    "ringTip", "ringDIP", "ringPIP", "ringMCP",
    "littleTip", "littleDIP", "littlePIP", "littleMCP",
    "thumbTip", "thumbIP", "thumbMP", "thumbCMC"
]


def interpolate_hand_points(kp_hand: np.ndarray, present_hand: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Interpolasi linear per titik untuk celah tidak terdeteksi di tengah video (<= 5 frame).
    """
    T = len(present_hand)
    interp_kp = kp_hand.copy()
    interp_frames_count = 0

    in_gap = False
    start_gap = -1

    for t in range(T):
        if not present_hand[t]:
            if not in_gap:
                in_gap = True
                start_gap = t
        else:
            if in_gap:
                in_gap = False
                end_gap = t - 1
                gap_len = end_gap - start_gap + 1
                if start_gap > 0 and gap_len <= 5:
                    prev_t = start_gap - 1
                    next_t = t
                    for k in range(1, gap_len + 1):
                        cur_t = start_gap + k - 1
                        weight = k / (gap_len + 1)
                        interp_kp[cur_t] = interp_kp[prev_t] + weight * (interp_kp[next_t] - interp_kp[prev_t])
                    interp_frames_count += gap_len

    return interp_kp, interp_frames_count


def compute_training_thresholds() -> Dict[str, dict]:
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
        p99 = float(np.percentile(dy_arr, 99.0))
        T = round(p99 + 0.1, 4)
        
        threshold_info[sp] = {
            "p99": round(p99, 4),
            "margin": 0.1,
            "T": T,
            "n_frames_train": len(dy_arr),
            "pembanding_p3": "1.42–1.45"
        }
        
    return threshold_info


def get_csv_columns() -> List[str]:
    cols = ["video_id", "signer_id", "labels"]
    for name in BODY_IDENTIFIERS:
        cols.append(f"{name}_X")
        cols.append(f"{name}_Y")
    for name in HAND_IDENTIFIERS:
        cols.append(f"{name}_left_X")
        cols.append(f"{name}_left_Y")
    for name in HAND_IDENTIFIERS:
        cols.append(f"{name}_right_X")
        cols.append(f"{name}_right_Y")
    return cols


def build_all_ssf_csvs():
    print("=" * 80)
    print("Membangun CSV dengan Signing-Space Filter (data/csv_ssf/)")
    print("=" * 80)
    
    out_base = REPO_ROOT / "data" / "csv_ssf"
    out_spoter = out_base / "spoter"
    out_siformer = out_base / "siformer"
    out_spoter.mkdir(parents=True, exist_ok=True)
    out_siformer.mkdir(parents=True, exist_ok=True)
    
    threshold_info = compute_training_thresholds()
    th_file = out_base / "thresholds.json"
    with open(th_file, "w", encoding="utf-8") as f:
        json.dump(threshold_info, f, indent=2)
    print(f"Ambang batas tersimpan di: {th_file}")
    for sp, inf in threshold_info.items():
        print(f"  [{sp}] T={inf['T']:.4f} (p99={inf['p99']:.4f})")
        
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    cols = get_csv_columns()
    
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    subsets = ["train", "val", "test"]
    
    stats_ssf = {}
    
    for sp in splits:
        T = threshold_info[sp]["T"]
        with open(REPO_ROOT / "splits" / f"{sp}.json", "r", encoding="utf-8") as f:
            records = json.load(f)
            
        print(f"\nMemproses Split {sp} (T={T:.4f})...")
        
        for subset in subsets:
            sub_recs = [r for r in records if r["split"] == subset]
            
            spoter_rows = []
            siformer_rows = []
            
            tot_lh_f = 0
            tot_rh_f = 0
            filt_lh_f = 0
            filt_rh_f = 0
            changed_vids = 0
            
            for r in sub_recs:
                vid = r["video_id"]
                lbl = r["label"]
                signer = r["signer_id"]
                
                npz_path = REPO_ROOT / "data" / "keypoints" / f"{vid}.npz"
                data = np.load(npz_path)
                kp = data["kp"]          # (T, 54, 2)
                present = data["present"]  # (T, 3)
                n_frames = len(kp)
                
                # Tubuh (0..11)
                body_kp = kp[:, 0:12, :].copy()
                
                # Interpolasi tangan seperti di build_csv asli
                lh_kp, _ = interpolate_hand_points(kp[:, 12:33, :], present[:, 1])
                rh_kp, _ = interpolate_hand_points(kp[:, 33:54, :], present[:, 2])
                
                # Terapkan penyaring ruang isyarat (SSF)
                w = float(meta_df.loc[vid, "width"])
                h = float(meta_df.loc[vid, "height"])
                
                vid_changed = False
                for t in range(n_frames):
                    x_rs, y_rs = body_kp[t, 6, 0] * w, body_kp[t, 6, 1] * h
                    x_ls, y_ls = body_kp[t, 7, 0] * w, body_kp[t, 7, 1] * h
                    sw = np.sqrt((x_ls - x_rs) ** 2 + (y_ls - y_rs) ** 2)
                    if sw < 1e-3:
                        continue
                    y_mid = (y_ls + y_rs) / 2.0
                    
                    # Left wrist (idx 0 di lh_kp)
                    if lh_kp[t, 0, 0] > 0 or lh_kp[t, 0, 1] > 0:
                        tot_lh_f += 1
                        dy_lh = (lh_kp[t, 0, 1] * h - y_mid) / sw
                        if dy_lh > T:
                            filt_lh_f += 1
                            lh_kp[t, :, :] = 0.0
                            vid_changed = True
                            
                    # Right wrist (idx 0 di rh_kp)
                    if rh_kp[t, 0, 0] > 0 or rh_kp[t, 0, 1] > 0:
                        tot_rh_f += 1
                        dy_rh = (rh_kp[t, 0, 1] * h - y_mid) / sw
                        if dy_rh > T:
                            filt_rh_f += 1
                            rh_kp[t, :, :] = 0.0
                            vid_changed = True
                            
                if vid_changed:
                    changed_vids += 1
                    
                # Format SPOTER dan SiFormer
                row_sp = {"video_id": vid, "signer_id": signer, "labels": lbl}
                row_sf = {"video_id": vid, "signer_id": signer, "labels": lbl}
                
                # 1. Body
                for idx, name in enumerate(BODY_IDENTIFIERS):
                    x_vals = [round(float(v), 6) for v in body_kp[:, idx, 0]]
                    y_vals = [round(float(v), 6) for v in body_kp[:, idx, 1]]
                    row_sp[f"{name}_X"] = json.dumps(x_vals)
                    row_sp[f"{name}_Y"] = json.dumps(y_vals)
                    x_pad = x_vals + [0.0] * (204 - n_frames)
                    y_pad = y_vals + [0.0] * (204 - n_frames)
                    row_sf[f"{name}_X"] = json.dumps(x_pad)
                    row_sf[f"{name}_Y"] = json.dumps(y_pad)
                    
                # 2. Left Hand
                for idx, name in enumerate(HAND_IDENTIFIERS):
                    x_vals = [round(float(v), 6) for v in lh_kp[:, idx, 0]]
                    y_vals = [round(float(v), 6) for v in lh_kp[:, idx, 1]]
                    row_sp[f"{name}_left_X"] = json.dumps(x_vals)
                    row_sp[f"{name}_left_Y"] = json.dumps(y_vals)
                    x_pad = x_vals + [0.0] * (204 - n_frames)
                    y_pad = y_vals + [0.0] * (204 - n_frames)
                    row_sf[f"{name}_left_X"] = json.dumps(x_pad)
                    row_sf[f"{name}_left_Y"] = json.dumps(y_pad)
                    
                # 3. Right Hand
                for idx, name in enumerate(HAND_IDENTIFIERS):
                    x_vals = [round(float(v), 6) for v in rh_kp[:, idx, 0]]
                    y_vals = [round(float(v), 6) for v in rh_kp[:, idx, 1]]
                    row_sp[f"{name}_right_X"] = json.dumps(x_vals)
                    row_sp[f"{name}_right_Y"] = json.dumps(y_vals)
                    x_pad = x_vals + [0.0] * (204 - n_frames)
                    y_pad = y_vals + [0.0] * (204 - n_frames)
                    row_sf[f"{name}_right_X"] = json.dumps(x_pad)
                    row_sf[f"{name}_right_Y"] = json.dumps(y_pad)
                    
                spoter_rows.append(row_sp)
                siformer_rows.append(row_sf)
                
            # Tulis ke file CSV
            spoter_df = pd.DataFrame(spoter_rows, columns=cols)
            siformer_df = pd.DataFrame(siformer_rows, columns=cols)
            
            sp_csv = out_spoter / f"{sp}_{subset}.csv"
            sf_csv = out_siformer / f"{sp}_{subset}.csv"
            
            spoter_df.to_csv(sp_csv, index=False)
            siformer_df.to_csv(sf_csv, index=False)
            
            pct_lh = round((filt_lh_f / tot_lh_f * 100.0) if tot_lh_f > 0 else 0.0, 2)
            pct_rh = round((filt_rh_f / tot_rh_f * 100.0) if tot_rh_f > 0 else 0.0, 2)
            
            stats_ssf[f"{sp}_{subset}"] = {
                "n_videos": len(sub_recs),
                "changed_videos": changed_vids,
                "pct_changed_videos": round(changed_vids / len(sub_recs) * 100.0, 2),
                "pct_lh_filtered": pct_lh,
                "pct_rh_filtered": pct_rh
            }
            print(f"  [{sp}_{subset:5s}] {len(sub_recs)} sampel | Berubah: {changed_vids} ({stats_ssf[f'{sp}_{subset}']['pct_changed_videos']}%) | LH: {pct_lh}%, RH: {pct_rh}%")

    with open(out_base / "filter_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_ssf, f, indent=2)
    print(f"\nSelesai! Statistik filter disimpan di: {out_base / 'filter_stats.json'}")


if __name__ == "__main__":
    build_all_ssf_csvs()
