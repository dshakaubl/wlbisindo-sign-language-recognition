"""
Ensemble (Late Fusion) Visual MViTv2-S dan Pose (SPOTER & SiFormer) untuk WL-BISINDO (Tahap 11).

Kombinasi yang diuji:
1. MViTv2 + SPOTER
2. MViTv2 + SiFormer
3. MViTv2 + SPOTER + SiFormer
(Pose menggunakan rerata probabilitas dari 3 seed)

Varian Ensemble:
a. Varian utama: rerata probabilitas bobot sama (equal weight, tanpa tuning).
   - 2 model: 0.5 * P_visual + 0.5 * P_pose
   - 3 model: 1/3 * P_visual + 1/3 * P_spoter + 1/3 * P_siformer
b. Varian kedua: bobot visual w in {0.0, 0.1, ..., 1.0} dipilih HANYA dari macro top-1 VALIDASI per fold,
   lalu diterapkan satu kali ke data uji.
   - 2 model: w * P_visual + (1 - w) * P_pose
   - 3 model: w * P_visual + ((1 - w)/2) * P_spoter + ((1 - w)/2) * P_siformer

Keluaran Tabel:
1. results/tables/ensemble_v1.csv
   Macro top-1 uji per split (A, B1..B5) untuk setiap model tunggal dan setiap kombinasi/varian,
   plus rerata fold 2-5, rerata fold 2-5 tanpa B4, dan rerata fold 1-5.
2. results/tables/B4_ensemble_left_hand.csv
   Akurasi B4 per kelompok tangan kiri (Terdeteksi, Tidak terdeteksi, Dua tangan, Keseluruhan)
   untuk setiap kombinasi dibandingkan MViTv2 tunggal dan model pose tunggal.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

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


def load_pose_probs(split: str, model_name: str, subset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Memuat dan merata-ratakan probabilitas pose dari 3 seed (s0, s1, s2).
    Mengembalikan (video_id, label, avg_probs).
    """
    probs_list = []
    vids = None
    labels = None
    
    for s in [0, 1, 2]:
        run_id = f"{split}_{model_name}_s{s}"
        npz_path = REPO_ROOT / "results" / "probs" / run_id / f"{subset}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Berkas probabilitas pose tidak ditemukan: {npz_path}")
            
        data = np.load(npz_path, allow_pickle=True)
        if vids is None:
            vids = data["video_id"]
            labels = data["label"]
        else:
            assert np.array_equal(vids, data["video_id"]), f"Ketidakcocokan video_id pada {run_id}"
            assert np.array_equal(labels, data["label"]), f"Ketidakcocokan label pada {run_id}"
            
        probs_list.append(data["probs"])
        
    avg_probs = np.mean(probs_list, axis=0).astype(np.float32)
    return vids, labels, avg_probs


def load_mvit_probs(split: str, subset: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Memuat probabilitas MViTv2-S (s0).
    Jika subset == 'val' dan belum diunduh, mengembalikan None untuk probs.
    """
    run_id = f"{split}_mvit_s0"
    npz_path = REPO_ROOT / "results" / "probs" / run_id / f"{subset}.npz"
    if not npz_path.exists():
        return None, None, None
        
    data = np.load(npz_path, allow_pickle=True)
    return data["video_id"], data["label"], data["probs"].astype(np.float32)


def tune_weight_on_val(
    p_mvit_val: np.ndarray,
    p_pose1_val: np.ndarray,
    p_pose2_val: Optional[np.ndarray],
    y_val: np.ndarray
) -> Tuple[float, float]:
    """
    Pilih bobot visual w in {0.0, 0.1, ..., 1.0} HANYA dari macro top-1 data VALIDASI.
    Jika ada nilai seri (tie), pilih w yang paling mendekati 0.5.
    Mengembalikan (best_w, best_val_macro).
    """
    weights = [round(w, 1) for w in np.linspace(0.0, 1.0, 11)]
    best_w = 0.5
    best_score = -1.0
    
    candidate_scores = []
    
    for w in weights:
        if p_pose2_val is None:
            p_ens = w * p_mvit_val + (1.0 - w) * p_pose1_val
        else:
            w_pose = (1.0 - w) / 2.0
            p_ens = w * p_mvit_val + w_pose * p_pose1_val + w_pose * p_pose2_val
            
        preds = np.argmax(p_ens, axis=1)
        score = calculate_macro_top1(y_val, preds)
        candidate_scores.append((w, score))
        
        # Seleksi: maksimalkan macro top-1, tie break pilih yang paling dekat dengan 0.5
        if score > best_score:
            best_score = score
            best_w = w
        elif np.isclose(score, best_score, atol=1e-5):
            if abs(w - 0.5) < abs(best_w - 0.5):
                best_w = w
                best_score = score
                
    return best_w, best_score


def evaluate_split(split: str) -> Dict[str, dict]:
    """
    Evaluasi model tunggal dan seluruh varian ensemble untuk satu split.
    """
    # 1. Muat probabilitas UJI
    vids_test, y_test, p_spoter_test = load_pose_probs(split, "spoter", "test")
    _, _, p_siformer_test = load_pose_probs(split, "siformer", "test")
    vids_mvit_test, y_mvit_test, p_mvit_test = load_mvit_probs(split, "test")
    
    assert np.array_equal(vids_test, vids_mvit_test), f"Ketidakcocokan urutan video test split {split}"
    assert np.array_equal(y_test, y_mvit_test), f"Ketidakcocokan urutan label test split {split}"
    
    # 2. Muat probabilitas VALIDASI
    vids_val, y_val, p_spoter_val = load_pose_probs(split, "spoter", "val")
    _, _, p_siformer_val = load_pose_probs(split, "siformer", "val")
    _, _, p_mvit_val = load_mvit_probs(split, "val")
    
    has_mvit_val = p_mvit_val is not None
    
    results = {}
    
    # Model Tunggal
    pred_spoter = np.argmax(p_spoter_test, axis=1)
    results["SPOTER (3-seed mean)"] = {
        "variant": "Tunggal",
        "macro_test": calculate_macro_top1(y_test, pred_spoter),
        "micro_test": calculate_micro_top1(y_test, pred_spoter),
        "preds": pred_spoter,
        "probs": p_spoter_test,
        "w": "-",
    }
    
    pred_siformer = np.argmax(p_siformer_test, axis=1)
    results["SiFormer (3-seed mean)"] = {
        "variant": "Tunggal",
        "macro_test": calculate_macro_top1(y_test, pred_siformer),
        "micro_test": calculate_micro_top1(y_test, pred_siformer),
        "preds": pred_siformer,
        "probs": p_siformer_test,
        "w": "-",
    }
    
    pred_mvit = np.argmax(p_mvit_test, axis=1)
    results["MViTv2-S (1 seed)"] = {
        "variant": "Tunggal",
        "macro_test": calculate_macro_top1(y_test, pred_mvit),
        "micro_test": calculate_micro_top1(y_test, pred_mvit),
        "preds": pred_mvit,
        "probs": p_mvit_test,
        "w": "-",
    }
    
    # Kombinasi 1: MViTv2 + SPOTER
    # a. Bobot sama
    p_ens_ms_eq = 0.5 * p_mvit_test + 0.5 * p_spoter_test
    pred_ms_eq = np.argmax(p_ens_ms_eq, axis=1)
    results["MViTv2 + SPOTER (Bobot Sama)"] = {
        "variant": "Bobot Sama",
        "macro_test": calculate_macro_top1(y_test, pred_ms_eq),
        "micro_test": calculate_micro_top1(y_test, pred_ms_eq),
        "preds": pred_ms_eq,
        "probs": p_ens_ms_eq,
        "w": 0.5,
    }
    
    # b. Val-tuned w
    if has_mvit_val:
        w_ms, _ = tune_weight_on_val(p_mvit_val, p_spoter_val, None, y_val)
        p_ens_ms_opt = w_ms * p_mvit_test + (1.0 - w_ms) * p_spoter_test
        pred_ms_opt = np.argmax(p_ens_ms_opt, axis=1)
        results["MViTv2 + SPOTER (Val-Tuned w)"] = {
            "variant": "Val-Tuned w",
            "macro_test": calculate_macro_top1(y_test, pred_ms_opt),
            "micro_test": calculate_micro_top1(y_test, pred_ms_opt),
            "preds": pred_ms_opt,
            "probs": p_ens_ms_opt,
            "w": w_ms,
        }
    else:
        results["MViTv2 + SPOTER (Val-Tuned w)"] = {
            "variant": "Val-Tuned w",
            "macro_test": np.nan,
            "micro_test": np.nan,
            "preds": None,
            "probs": None,
            "w": "Pending val_dump",
        }
        
    # Kombinasi 2: MViTv2 + SiFormer
    # a. Bobot sama
    p_ens_m_sif_eq = 0.5 * p_mvit_test + 0.5 * p_siformer_test
    pred_m_sif_eq = np.argmax(p_ens_m_sif_eq, axis=1)
    results["MViTv2 + SiFormer (Bobot Sama)"] = {
        "variant": "Bobot Sama",
        "macro_test": calculate_macro_top1(y_test, pred_m_sif_eq),
        "micro_test": calculate_micro_top1(y_test, pred_m_sif_eq),
        "preds": pred_m_sif_eq,
        "probs": p_ens_m_sif_eq,
        "w": 0.5,
    }
    
    # b. Val-tuned w
    if has_mvit_val:
        w_m_sif, _ = tune_weight_on_val(p_mvit_val, p_siformer_val, None, y_val)
        p_ens_m_sif_opt = w_m_sif * p_mvit_test + (1.0 - w_m_sif) * p_siformer_test
        pred_m_sif_opt = np.argmax(p_ens_m_sif_opt, axis=1)
        results["MViTv2 + SiFormer (Val-Tuned w)"] = {
            "variant": "Val-Tuned w",
            "macro_test": calculate_macro_top1(y_test, pred_m_sif_opt),
            "micro_test": calculate_micro_top1(y_test, pred_m_sif_opt),
            "preds": pred_m_sif_opt,
            "probs": p_ens_m_sif_opt,
            "w": w_m_sif,
        }
    else:
        results["MViTv2 + SiFormer (Val-Tuned w)"] = {
            "variant": "Val-Tuned w",
            "macro_test": np.nan,
            "micro_test": np.nan,
            "preds": None,
            "probs": None,
            "w": "Pending val_dump",
        }
        
    # Kombinasi 3: MViTv2 + SPOTER + SiFormer
    # a. Bobot sama (1/3 masing-masing)
    p_ens_all_eq = (1.0 / 3.0) * p_mvit_test + (1.0 / 3.0) * p_spoter_test + (1.0 / 3.0) * p_siformer_test
    pred_all_eq = np.argmax(p_ens_all_eq, axis=1)
    results["MViTv2 + SPOTER + SiFormer (Bobot Sama)"] = {
        "variant": "Bobot Sama",
        "macro_test": calculate_macro_top1(y_test, pred_all_eq),
        "micro_test": calculate_micro_top1(y_test, pred_all_eq),
        "preds": pred_all_eq,
        "probs": p_ens_all_eq,
        "w": round(1.0 / 3.0, 3),
    }
    
    # b. Val-tuned w (w visual, sisa (1-w)/2 dibagi rata SPOTER & SiFormer)
    if has_mvit_val:
        w_all, _ = tune_weight_on_val(p_mvit_val, p_spoter_val, p_siformer_val, y_val)
        w_pose = (1.0 - w_all) / 2.0
        p_ens_all_opt = w_all * p_mvit_test + w_pose * p_spoter_test + w_pose * p_siformer_test
        pred_all_opt = np.argmax(p_ens_all_opt, axis=1)
        results["MViTv2 + SPOTER + SiFormer (Val-Tuned w)"] = {
            "variant": "Val-Tuned w",
            "macro_test": calculate_macro_top1(y_test, pred_all_opt),
            "micro_test": calculate_micro_top1(y_test, pred_all_opt),
            "preds": pred_all_opt,
            "probs": p_ens_all_opt,
            "w": w_all,
        }
    else:
        results["MViTv2 + SPOTER + SiFormer (Val-Tuned w)"] = {
            "variant": "Val-Tuned w",
            "macro_test": np.nan,
            "micro_test": np.nan,
            "preds": None,
            "probs": None,
            "w": "Pending val_dump",
        }
        
    return results, vids_test, y_test


def compute_b4_groups(split_res_b4: dict, vids_b4: np.ndarray, y_b4: np.ndarray) -> pd.DataFrame:
    """
    Hitung akurasi per kelompok tangan kiri untuk B4:
    - Terdeteksi (left_hand_pct > 40%, kata satu tangan)
    - Tidak terdeteksi (left_hand_pct <= 40%, kata satu tangan)
    - Dua tangan (label in {8, 17, 25, 27})
    """
    meta_path = REPO_ROOT / "data" / "keypoints" / "meta.csv"
    meta_df = pd.read_csv(meta_path)
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))
    
    kelompok_list = []
    for vid, lbl in zip(vids_b4, y_b4):
        if int(lbl) in TWO_HANDED_LABELS:
            kelompok_list.append("Dua tangan")
        else:
            pct = s3_meta.get(vid, 0.0)
            if pct > 40.0:
                kelompok_list.append("Terdeteksi")
            else:
                kelompok_list.append("Tidak terdeteksi")
                
    kelompok_arr = np.array(kelompok_list)
    
    rows = []
    for model_name, data in split_res_b4.items():
        preds = data["preds"]
        if preds is None:
            continue
            
        row = {
            "model_kombinasi": model_name,
            "varian": data["variant"],
        }
        
        for grp in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
            mask = (kelompok_arr == grp)
            n_grp = int(np.sum(mask))
            if n_grp > 0:
                hits = int(np.sum(preds[mask] == y_b4[mask]))
                acc = round((hits / n_grp) * 100.0, 2)
            else:
                acc = 0.0
            row[f"{grp.lower().replace(' ', '_')}_acc"] = acc
            row[f"{grp.lower().replace(' ', '_')}_n"] = n_grp
            
        row["keseluruhan_top1"] = round(calculate_micro_top1(y_b4, preds), 2)
        row["keseluruhan_macro"] = round(calculate_macro_top1(y_b4, preds), 2)
        rows.append(row)
        
    return pd.DataFrame(rows)


def main():
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    all_split_results = {}
    vids_per_split = {}
    y_per_split = {}
    
    print("======================================================================")
    print("Mengevaluasi Ensemble Late Fusion untuk seluruh Split A dan B1..B5")
    print("======================================================================")
    
    for sp in splits:
        try:
            res, vids, y = evaluate_split(sp)
            all_split_results[sp] = res
            vids_per_split[sp] = vids
            y_per_split[sp] = y
            print(f"[OK] Split {sp} berhasil dievaluasi.")
        except Exception as e:
            print(f"[ERROR] Split {sp} gagal: {e}")
            
    if not all_split_results:
        print("[ERROR] Tidak ada split yang berhasil dievaluasi!")
        return
        
    # Susun Tabel ensemble_v1.csv
    # Model list:
    sample_sp = next(iter(all_split_results.keys()))
    models = list(all_split_results[sample_sp].keys())
    
    table_rows = []
    for m in models:
        row = {
            "model_kombinasi": m,
            "varian": all_split_results[sample_sp][m]["variant"],
        }
        
        for sp in splits:
            if sp in all_split_results and m in all_split_results[sp]:
                row[sp] = round(all_split_results[sp][m]["macro_test"], 2)
            else:
                row[sp] = np.nan
                
        # Rerata Fold 2-5 (B2, B3, B4, B5)
        f25_vals = [row[sp] for sp in ["B2", "B3", "B4", "B5"] if not np.isnan(row.get(sp, np.nan))]
        row["rerata_fold2_5"] = round(float(np.mean(f25_vals)), 2) if len(f25_vals) == 4 else np.nan
        
        # Rerata Fold 2-5 tanpa B4 (B2, B3, B5)
        f25_nob4_vals = [row[sp] for sp in ["B2", "B3", "B5"] if not np.isnan(row.get(sp, np.nan))]
        row["rerata_fold2_5_tanpa_b4"] = round(float(np.mean(f25_nob4_vals)), 2) if len(f25_nob4_vals) == 3 else np.nan
        
        # Rerata Fold 1-5 (B1..B5)
        f15_vals = [row[sp] for sp in ["B1", "B2", "B3", "B4", "B5"] if not np.isnan(row.get(sp, np.nan))]
        row["rerata_fold1_5"] = round(float(np.mean(f15_vals)), 2) if len(f15_vals) == 5 else np.nan
        
        # Bobot terpilih w
        w_strs = []
        for sp in splits:
            if sp in all_split_results and m in all_split_results[sp]:
                w_val = all_split_results[sp][m]["w"]
                w_strs.append(f"{sp}:{w_val}")
        row["w_terpilih"] = "; ".join(w_strs)
        table_rows.append(row)
        
    df_ensemble = pd.DataFrame(table_rows)
    out_ensemble_csv = REPO_ROOT / "results" / "tables" / "ensemble_v1.csv"
    out_ensemble_csv.parent.mkdir(parents=True, exist_ok=True)
    df_ensemble.to_csv(out_ensemble_csv, index=False)
    print(f"\nTabel Ensemble v1 tersimpan di: {out_ensemble_csv}")
    
    # Analisis Kelompok Tangan Kiri B4
    if "B4" in all_split_results:
        print("\nMenghitung akurasi per kelompok tangan kiri untuk B4...")
        df_b4 = compute_b4_groups(all_split_results["B4"], vids_per_split["B4"], y_per_split["B4"])
        out_b4_csv = REPO_ROOT / "results" / "tables" / "B4_ensemble_left_hand.csv"
        df_b4.to_csv(out_b4_csv, index=False)
        print(f"Tabel B4 kelompok tangan kiri tersimpan di: {out_b4_csv}")


if __name__ == "__main__":
    main()
