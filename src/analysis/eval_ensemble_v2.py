"""
Evaluasi Ensemble Visual MViTv2-S dan Pose (SPOTER & SiFormer) Versi 2 (Tahap 11b).

Perbaikan perbandingan yang adil:
1. Model tunggal pose:
   - Akurasi dihitung per seed (k = 0, 1, 2) lalu dirata-rata (sama persis dengan tabel versi 3).
2. Ensemble per-seed:
   - MViTv2 + pose seed k dihitung terpisah untuk k in {0, 1, 2}.
   - Laporkan rerata +/- rentang (max - min) akurasi antar-k untuk:
     * MViTv2 + SPOTER
     * MViTv2 + SiFormer
     * MViTv2 + SPOTER_k + SiFormer_k
3. Seed-ensemble:
   - Probabilitas pose dirata-rata antar-seed terlebih dahulu (seed-ensemble),
     kemudian di-ensemble dengan visual (disimpan sebagai baris terpisah berlabel 'seed-ensemble').
4. Varian Val-Tuned w:
   - Dihitung jika val_dump.pkl MViTv2 tersedia.

Keluaran:
- results/tables/ensemble_v2.csv
- results/tables/B4_ensemble_left_hand_v2.csv
(Tidak menimpa berkas v1)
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


def load_pose_seed_probs(split: str, model_name: str, seed: int, subset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    run_id = f"{split}_{model_name}_s{seed}"
    npz_path = REPO_ROOT / "results" / "probs" / run_id / f"{subset}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Berkas probabilitas pose tidak ditemukan: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    return data["video_id"], data["label"], data["probs"].astype(np.float32)


def load_mvit_probs(split: str, subset: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    run_id = f"{split}_mvit_s0"
    npz_path = REPO_ROOT / "results" / "probs" / run_id / f"{subset}.npz"
    if not npz_path.exists():
        return None, None, None
    data = np.load(npz_path, allow_pickle=True)
    return data["video_id"], data["label"], data["probs"].astype(np.float32)


def format_mean_range(vals: List[float], include_range_span: bool = True) -> str:
    """Format string rerata +/- rentang (min–max)."""
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    mean_val = float(np.mean(vals))
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))
    span = max_val - min_val
    if include_range_span:
        return f"{mean_val:.2f} ± {span:.2f} ({min_val:.2f}–{max_val:.2f})"
    return f"{mean_val:.2f}"


def evaluate_all():
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    
    # Simpan per-split:
    # {split: {kategori: [nilai_k0, nilai_k1, nilai_k2]}}
    split_metrics = {sp: {} for sp in splits}
    b4_details = {}
    
    for sp in splits:
        # Load MViTv2 test
        vids_mvit, y_test, p_mvit = load_mvit_probs(sp, "test")
        
        # Load SPOTER & SiFormer seeds
        p_spoter_seeds = []
        p_sif_seeds = []
        for s in [0, 1, 2]:
            _, _, p_sp = load_pose_seed_probs(sp, "spoter", s, "test")
            _, _, p_sf = load_pose_seed_probs(sp, "siformer", s, "test")
            p_spoter_seeds.append(p_sp)
            p_sif_seeds.append(p_sf)
            
        # 1. Single Models
        # MViTv2
        pred_mvit = np.argmax(p_mvit, axis=1)
        acc_mvit = calculate_macro_top1(y_test, pred_mvit)
        split_metrics[sp]["mvit_single"] = [acc_mvit]
        
        # SPOTER per seed
        acc_spoter_seeds = [
            calculate_macro_top1(y_test, np.argmax(p_spoter_seeds[s], axis=1))
            for s in range(3)
        ]
        split_metrics[sp]["spoter_single_seeds"] = acc_spoter_seeds
        
        # SiFormer per seed
        acc_sif_seeds = [
            calculate_macro_top1(y_test, np.argmax(p_sif_seeds[s], axis=1))
            for s in range(3)
        ]
        split_metrics[sp]["siformer_single_seeds"] = acc_sif_seeds
        
        # 2. Ensemble Per-Seed (Bobot Sama)
        # MViTv2 + SPOTER_k (0.5 + 0.5)
        acc_ms_per_seed = [
            calculate_macro_top1(y_test, np.argmax(0.5 * p_mvit + 0.5 * p_spoter_seeds[s], axis=1))
            for s in range(3)
        ]
        split_metrics[sp]["ens_ms_per_seed"] = acc_ms_per_seed
        
        # MViTv2 + SiFormer_k (0.5 + 0.5)
        acc_msif_per_seed = [
            calculate_macro_top1(y_test, np.argmax(0.5 * p_mvit + 0.5 * p_sif_seeds[s], axis=1))
            for s in range(3)
        ]
        split_metrics[sp]["ens_msif_per_seed"] = acc_msif_per_seed
        
        # MViTv2 + SPOTER_k + SiFormer_k (1/3 masing-masing)
        acc_all_per_seed = [
            calculate_macro_top1(y_test, np.argmax((1.0 / 3.0) * p_mvit + (1.0 / 3.0) * p_spoter_seeds[s] + (1.0 / 3.0) * p_sif_seeds[s], axis=1))
            for s in range(3)
        ]
        split_metrics[sp]["ens_all_per_seed"] = acc_all_per_seed
        
        # 3. Seed-Ensemble (Rerata probabilitas pose 3 seed)
        p_spoter_ens = np.mean(p_spoter_seeds, axis=0)
        p_sif_ens = np.mean(p_sif_seeds, axis=0)
        
        acc_spoter_seedens = calculate_macro_top1(y_test, np.argmax(p_spoter_ens, axis=1))
        acc_sif_seedens = calculate_macro_top1(y_test, np.argmax(p_sif_ens, axis=1))
        split_metrics[sp]["spoter_seedens"] = [acc_spoter_seedens]
        split_metrics[sp]["siformer_seedens"] = [acc_sif_seedens]
        
        acc_ms_seedens = calculate_macro_top1(y_test, np.argmax(0.5 * p_mvit + 0.5 * p_spoter_ens, axis=1))
        acc_msif_seedens = calculate_macro_top1(y_test, np.argmax(0.5 * p_mvit + 0.5 * p_sif_ens, axis=1))
        acc_all_seedens = calculate_macro_top1(y_test, np.argmax((1.0 / 3.0) * p_mvit + (1.0 / 3.0) * p_spoter_ens + (1.0 / 3.0) * p_sif_ens, axis=1))
        
        split_metrics[sp]["ens_ms_seedens"] = [acc_ms_seedens]
        split_metrics[sp]["ens_msif_seedens"] = [acc_msif_seedens]
        split_metrics[sp]["ens_all_seedens"] = [acc_all_seedens]
        
        # Khusus Split B4: simpan prediksi per kelompok
        if sp == "B4":
            b4_details = {
                "vids": vids_mvit,
                "y_true": y_test,
                "p_mvit": p_mvit,
                "p_spoter_seeds": p_spoter_seeds,
                "p_sif_seeds": p_sif_seeds,
                "p_spoter_ens": p_spoter_ens,
                "p_sif_ens": p_sif_ens,
            }
            
    # Susun Tabel ensemble_v2.csv
    # Definisi baris yang dilaporkan
    row_configs = [
        # (Model label, Varian, Key di split_metrics, is_per_seed)
        ("SPOTER (3-seed acc mean)", "Tunggal", "spoter_single_seeds", True),
        ("SiFormer (3-seed acc mean)", "Tunggal", "siformer_single_seeds", True),
        ("MViTv2-S (1 seed)", "Tunggal", "mvit_single", False),
        ("MViTv2 + SPOTER", "Bobot Sama (Per-seed)", "ens_ms_per_seed", True),
        ("MViTv2 + SiFormer", "Bobot Sama (Per-seed)", "ens_msif_per_seed", True),
        ("MViTv2 + SPOTER + SiFormer", "Bobot Sama (Per-seed)", "ens_all_per_seed", True),
        ("SPOTER (seed-ensemble)", "Seed-Ensemble Probs", "spoter_seedens", False),
        ("SiFormer (seed-ensemble)", "Seed-Ensemble Probs", "siformer_seedens", False),
        ("MViTv2 + SPOTER (seed-ensemble)", "Seed-Ensemble Probs", "ens_ms_seedens", False),
        ("MViTv2 + SiFormer (seed-ensemble)", "Seed-Ensemble Probs", "ens_msif_seedens", False),
        ("MViTv2 + SPOTER + SiFormer (seed-ensemble)", "Seed-Ensemble Probs", "ens_all_seedens", False),
        ("MViTv2 + SPOTER (Val-Tuned w)", "Val-Tuned w", None, False),
        ("MViTv2 + SiFormer (Val-Tuned w)", "Val-Tuned w", None, False),
        ("MViTv2 + SPOTER + SiFormer (Val-Tuned w)", "Val-Tuned w", None, False),
    ]
    
    rows_v2 = []
    for model_label, var_label, metric_key, is_per_seed in row_configs:
        row = {
            "model_kombinasi": model_label,
            "varian": var_label,
        }
        
        if metric_key is None:
            # Val-tuned pending
            for sp in splits:
                row[sp] = ""
            row["rerata_fold2_5"] = ""
            row["rerata_fold2_5_tanpa_b4"] = ""
            row["rerata_fold1_5"] = ""
            row["w_terpilih"] = "Pending val_dump"
            rows_v2.append(row)
            continue
            
        for sp in splits:
            vals = split_metrics[sp][metric_key]
            if is_per_seed:
                row[sp] = format_mean_range(vals, include_range_span=True)
            else:
                row[sp] = f"{vals[0]:.2f}"
                
        # Hitung rerata fold per seed k, lalu format rerata +/- rentang
        if is_per_seed:
            # Rerata Fold 2-5
            f25_per_seed = [
                float(np.mean([split_metrics[sp][metric_key][s] for sp in ["B2", "B3", "B4", "B5"]]))
                for s in range(3)
            ]
            row["rerata_fold2_5"] = format_mean_range(f25_per_seed, include_range_span=True)
            
            # Rerata Fold 2-5 tanpa B4
            f25_nob4_per_seed = [
                float(np.mean([split_metrics[sp][metric_key][s] for sp in ["B2", "B3", "B5"]]))
                for s in range(3)
            ]
            row["rerata_fold2_5_tanpa_b4"] = format_mean_range(f25_nob4_per_seed, include_range_span=True)
            
            # Rerata Fold 1-5
            f15_per_seed = [
                float(np.mean([split_metrics[sp][metric_key][s] for sp in ["B1", "B2", "B3", "B4", "B5"]]))
                for s in range(3)
            ]
            row["rerata_fold1_5"] = format_mean_range(f15_per_seed, include_range_span=True)
            row["w_terpilih"] = "0.5 (equal)" if "SPOTER + SiFormer" not in model_label else "0.333 (equal)"
            if var_label == "Tunggal":
                row["w_terpilih"] = "-"
        else:
            # Nilai tunggal
            f25_val = float(np.mean([split_metrics[sp][metric_key][0] for sp in ["B2", "B3", "B4", "B5"]]))
            row["rerata_fold2_5"] = f"{f25_val:.2f}"
            
            f25_nob4_val = float(np.mean([split_metrics[sp][metric_key][0] for sp in ["B2", "B3", "B5"]]))
            row["rerata_fold2_5_tanpa_b4"] = f"{f25_nob4_val:.2f}"
            
            f15_val = float(np.mean([split_metrics[sp][metric_key][0] for sp in ["B1", "B2", "B3", "B4", "B5"]]))
            row["rerata_fold1_5"] = f"{f15_val:.2f}"
            
            if "seed-ensemble" in var_label.lower() and "MViTv2" in model_label:
                row["w_terpilih"] = "0.5 (equal)" if "SPOTER + SiFormer" not in model_label else "0.333 (equal)"
            else:
                row["w_terpilih"] = "-"
                
        rows_v2.append(row)
        
    df_v2 = pd.DataFrame(rows_v2)
    out_v2_path = REPO_ROOT / "results" / "tables" / "ensemble_v2.csv"
    df_v2.to_csv(out_v2_path, index=False)
    print(f"\nTabel Ensemble v2 tersimpan di: {out_v2_path}")
    
    # Susun Tabel B4_ensemble_left_hand_v2.csv
    meta_path = REPO_ROOT / "data" / "keypoints" / "meta.csv"
    meta_df = pd.read_csv(meta_path)
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))
    
    vids_b4 = b4_details["vids"]
    y_b4 = b4_details["y_true"]
    
    kelompok_list = []
    for vid, lbl in zip(vids_b4, y_b4):
        if int(lbl) in TWO_HANDED_LABELS:
            kelompok_list.append("Dua tangan")
        else:
            pct = s3_meta.get(vid, 0.0)
            kelompok_list.append("Terdeteksi" if pct > 40.0 else "Tidak terdeteksi")
    kelompok_arr = np.array(kelompok_list)
    
    # Fungsi pembantu untuk menghitung metrik kelompok per set prediksi
    def compute_group_metrics(preds_list: List[np.ndarray]) -> Dict[str, str]:
        # preds_list bisa 1 array (tunggal / seed-ensemble) atau 3 array (per seed)
        res = {}
        for grp in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
            mask = (kelompok_arr == grp)
            n_grp = int(np.sum(mask))
            grp_accs = [
                float(np.mean(p[mask] == y_b4[mask]) * 100.0) for p in preds_list
            ]
            res[f"{grp.lower().replace(' ', '_')}_acc"] = format_mean_range(grp_accs, include_range_span=(len(preds_list) > 1))
            res[f"{grp.lower().replace(' ', '_')}_n"] = n_grp
            
        micro_accs = [calculate_micro_top1(y_b4, p) for p in preds_list]
        macro_accs = [calculate_macro_top1(y_b4, p) for p in preds_list]
        res["keseluruhan_top1"] = format_mean_range(micro_accs, include_range_span=(len(preds_list) > 1))
        res["keseluruhan_macro"] = format_mean_range(macro_accs, include_range_span=(len(preds_list) > 1))
        return res
        
    p_mvit = b4_details["p_mvit"]
    p_sp = b4_details["p_spoter_seeds"]
    p_sf = b4_details["p_sif_seeds"]
    p_sp_ens = b4_details["p_spoter_ens"]
    p_sf_ens = b4_details["p_sif_ens"]
    
    b4_rows = []
    
    # 1. Model Tunggal Pose (Akurasi per seed lalu dirata-rata)
    preds_spoter_seeds = [np.argmax(p_sp[s], axis=1) for s in range(3)]
    m_sp = compute_group_metrics(preds_spoter_seeds)
    b4_rows.append({"model_kombinasi": "SPOTER (3-seed acc mean)", "varian": "Tunggal", **m_sp})
    
    preds_sif_seeds = [np.argmax(p_sf[s], axis=1) for s in range(3)]
    m_sf = compute_group_metrics(preds_sif_seeds)
    b4_rows.append({"model_kombinasi": "SiFormer (3-seed acc mean)", "varian": "Tunggal", **m_sf})
    
    # MViTv2 Tunggal
    pred_mvit = [np.argmax(p_mvit, axis=1)]
    m_mv = compute_group_metrics(pred_mvit)
    b4_rows.append({"model_kombinasi": "MViTv2-S (1 seed)", "varian": "Tunggal", **m_mv})
    
    # 2. Ensemble Per-Seed (Bobot Sama)
    preds_ms_seeds = [np.argmax(0.5 * p_mvit + 0.5 * p_sp[s], axis=1) for s in range(3)]
    m_ms_per = compute_group_metrics(preds_ms_seeds)
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER", "varian": "Bobot Sama (Per-seed)", **m_ms_per})
    
    preds_msif_seeds = [np.argmax(0.5 * p_mvit + 0.5 * p_sf[s], axis=1) for s in range(3)]
    m_msif_per = compute_group_metrics(preds_msif_seeds)
    b4_rows.append({"model_kombinasi": "MViTv2 + SiFormer", "varian": "Bobot Sama (Per-seed)", **m_msif_per})
    
    preds_all_seeds = [np.argmax((1.0 / 3.0) * p_mvit + (1.0 / 3.0) * p_sp[s] + (1.0 / 3.0) * p_sf[s], axis=1) for s in range(3)]
    m_all_per = compute_group_metrics(preds_all_seeds)
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER + SiFormer", "varian": "Bobot Sama (Per-seed)", **m_all_per})
    
    # 3. Seed-Ensemble Probs
    m_sp_ens = compute_group_metrics([np.argmax(p_sp_ens, axis=1)])
    b4_rows.append({"model_kombinasi": "SPOTER (seed-ensemble)", "varian": "Seed-Ensemble Probs", **m_sp_ens})
    
    m_sf_ens = compute_group_metrics([np.argmax(p_sf_ens, axis=1)])
    b4_rows.append({"model_kombinasi": "SiFormer (seed-ensemble)", "varian": "Seed-Ensemble Probs", **m_sf_ens})
    
    m_ms_ens = compute_group_metrics([np.argmax(0.5 * p_mvit + 0.5 * p_sp_ens, axis=1)])
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER (seed-ensemble)", "varian": "Seed-Ensemble Probs", **m_ms_ens})
    
    m_msif_ens = compute_group_metrics([np.argmax(0.5 * p_mvit + 0.5 * p_sf_ens, axis=1)])
    b4_rows.append({"model_kombinasi": "MViTv2 + SiFormer (seed-ensemble)", "varian": "Seed-Ensemble Probs", **m_msif_ens})
    
    m_all_ens = compute_group_metrics([np.argmax((1.0 / 3.0) * p_mvit + (1.0 / 3.0) * p_sp_ens + (1.0 / 3.0) * p_sf_ens, axis=1)])
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER + SiFormer (seed-ensemble)", "varian": "Seed-Ensemble Probs", **m_all_ens})
    
    df_b4_v2 = pd.DataFrame(b4_rows)
    out_b4_v2_path = REPO_ROOT / "results" / "tables" / "B4_ensemble_left_hand_v2.csv"
    df_b4_v2.to_csv(out_b4_v2_path, index=False)
    print(f"Tabel B4 Kelompok Tangan Kiri v2 tersimpan di: {out_b4_v2_path}")


if __name__ == "__main__":
    evaluate_all()
