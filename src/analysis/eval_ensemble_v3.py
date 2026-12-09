"""
Evaluasi Ensemble Visual MViTv2-S dan Pose (SPOTER & SiFormer) Versi 3 (Tahap 11c).

Mencakup:
1. Model tunggal pose (3-seed acc mean) & MViTv2 tunggal.
2. Varian Bobot Sama (Per-seed): rerata +/- rentang antar seed.
3. Varian Val-Tuned w (Per-seed): w in {0.0, 0.1, ..., 1.0} dipilih per fold dari
   macro top-1 VALIDASI untuk tiap seed k in {0, 1, 2}, lalu diterapkan sekali ke data uji.
4. Versi Seed-Ensemble Probs (Bobot Sama & Val-Tuned w).
5. Analisis akurasi per kelompok B4 untuk seluruh kombinasi dan varian.

Keluaran:
- results/tables/ensemble_v3.csv
- results/tables/B4_ensemble_left_hand_v3.csv
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TWO_HANDED_LABELS = {8, 17, 25, 27}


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


def load_mvit_probs(split: str, subset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    run_id = f"{split}_mvit_s0"
    npz_path = REPO_ROOT / "results" / "probs" / run_id / f"{subset}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Berkas probabilitas mvit tidak ditemukan: {npz_path}")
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
    Tie-breaking: pilih w yang paling mendekati 0.5.
    """
    weights = [round(w, 1) for w in np.linspace(0.0, 1.0, 11)]
    best_w = 0.5
    best_score = -1.0
    
    for w in weights:
        if p_pose2_val is None:
            p_ens = w * p_mvit_val + (1.0 - w) * p_pose1_val
        else:
            w_pose = (1.0 - w) / 2.0
            p_ens = w * p_mvit_val + w_pose * p_pose1_val + w_pose * p_pose2_val
            
        preds = np.argmax(p_ens, axis=1)
        score = calculate_macro_top1(y_val, preds)
        
        if score > best_score:
            best_score = score
            best_w = w
        elif np.isclose(score, best_score, atol=1e-5):
            if abs(w - 0.5) < abs(best_w - 0.5):
                best_w = w
                best_score = score
                
    return best_w, best_score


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


def run_evaluation_v3():
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    
    split_metrics = {sp: {} for sp in splits}
    split_w = {sp: {} for sp in splits}
    b4_details = {}
    
    for sp in splits:
        # Load MViTv2 val & test
        _, y_val, p_mv_val = load_mvit_probs(sp, "val")
        vids_mvit_test, y_test, p_mv_test = load_mvit_probs(sp, "test")
        
        # Load SPOTER & SiFormer seeds (val & test)
        p_sp_val_seeds, p_sp_test_seeds = [], []
        p_sf_val_seeds, p_sf_test_seeds = [], []
        for s in [0, 1, 2]:
            _, _, p_sp_v = load_pose_seed_probs(sp, "spoter", s, "val")
            _, _, p_sp_t = load_pose_seed_probs(sp, "spoter", s, "test")
            _, _, p_sf_v = load_pose_seed_probs(sp, "siformer", s, "val")
            _, _, p_sf_t = load_pose_seed_probs(sp, "siformer", s, "test")
            p_sp_val_seeds.append(p_sp_v)
            p_sp_test_seeds.append(p_sp_t)
            p_sf_val_seeds.append(p_sf_v)
            p_sf_test_seeds.append(p_sf_t)
            
        # 1. Single Models (test)
        pred_mvit = np.argmax(p_mv_test, axis=1)
        split_metrics[sp]["mvit_single"] = [calculate_macro_top1(y_test, pred_mvit)]
        split_w[sp]["mvit_single"] = ["-"]
        
        acc_sp_single = [calculate_macro_top1(y_test, np.argmax(p_sp_test_seeds[s], axis=1)) for s in range(3)]
        split_metrics[sp]["spoter_single_seeds"] = acc_sp_single
        split_w[sp]["spoter_single_seeds"] = ["-", "-", "-"]
        
        acc_sf_single = [calculate_macro_top1(y_test, np.argmax(p_sf_test_seeds[s], axis=1)) for s in range(3)]
        split_metrics[sp]["siformer_single_seeds"] = acc_sf_single
        split_w[sp]["siformer_single_seeds"] = ["-", "-", "-"]
        
        # 2. Ensemble Per-Seed: Bobot Sama
        acc_ms_eq = [calculate_macro_top1(y_test, np.argmax(0.5 * p_mv_test + 0.5 * p_sp_test_seeds[s], axis=1)) for s in range(3)]
        split_metrics[sp]["ens_ms_eq"] = acc_ms_eq
        split_w[sp]["ens_ms_eq"] = [0.5, 0.5, 0.5]
        
        acc_msif_eq = [calculate_macro_top1(y_test, np.argmax(0.5 * p_mv_test + 0.5 * p_sf_test_seeds[s], axis=1)) for s in range(3)]
        split_metrics[sp]["ens_msif_eq"] = acc_msif_eq
        split_w[sp]["ens_msif_eq"] = [0.5, 0.5, 0.5]
        
        acc_all_eq = [calculate_macro_top1(y_test, np.argmax((1.0/3.0) * p_mv_test + (1.0/3.0) * p_sp_test_seeds[s] + (1.0/3.0) * p_sf_test_seeds[s], axis=1)) for s in range(3)]
        split_metrics[sp]["ens_all_eq"] = acc_all_eq
        split_w[sp]["ens_all_eq"] = [0.333, 0.333, 0.333]
        
        # 3. Ensemble Per-Seed: Val-Tuned w
        # MViTv2 + SPOTER_k
        w_ms_list = []
        acc_ms_opt = []
        preds_ms_opt = []
        for s in range(3):
            w_best, _ = tune_weight_on_val(p_mv_val, p_sp_val_seeds[s], None, y_val)
            w_ms_list.append(w_best)
            p_opt = w_best * p_mv_test + (1.0 - w_best) * p_sp_test_seeds[s]
            pred_opt = np.argmax(p_opt, axis=1)
            preds_ms_opt.append(pred_opt)
            acc_ms_opt.append(calculate_macro_top1(y_test, pred_opt))
        split_metrics[sp]["ens_ms_opt"] = acc_ms_opt
        split_w[sp]["ens_ms_opt"] = w_ms_list
        
        # MViTv2 + SiFormer_k
        w_msif_list = []
        acc_msif_opt = []
        preds_msif_opt = []
        for s in range(3):
            w_best, _ = tune_weight_on_val(p_mv_val, p_sf_val_seeds[s], None, y_val)
            w_msif_list.append(w_best)
            p_opt = w_best * p_mv_test + (1.0 - w_best) * p_sf_test_seeds[s]
            pred_opt = np.argmax(p_opt, axis=1)
            preds_msif_opt.append(pred_opt)
            acc_msif_opt.append(calculate_macro_top1(y_test, pred_opt))
        split_metrics[sp]["ens_msif_opt"] = acc_msif_opt
        split_w[sp]["ens_msif_opt"] = w_msif_list
        
        # MViTv2 + SPOTER_k + SiFormer_k
        w_all_list = []
        acc_all_opt = []
        preds_all_opt = []
        for s in range(3):
            w_best, _ = tune_weight_on_val(p_mv_val, p_sp_val_seeds[s], p_sf_val_seeds[s], y_val)
            w_all_list.append(w_best)
            wp = (1.0 - w_best) / 2.0
            p_opt = w_best * p_mv_test + wp * p_sp_test_seeds[s] + wp * p_sf_test_seeds[s]
            pred_opt = np.argmax(p_opt, axis=1)
            preds_all_opt.append(pred_opt)
            acc_all_opt.append(calculate_macro_top1(y_test, pred_opt))
        split_metrics[sp]["ens_all_opt"] = acc_all_opt
        split_w[sp]["ens_all_opt"] = w_all_list
        
        # 4. Seed-Ensemble Probs (Bobot Sama & Val-Tuned w)
        p_sp_val_ens = np.mean(p_sp_val_seeds, axis=0)
        p_sf_val_ens = np.mean(p_sf_val_seeds, axis=0)
        p_sp_test_ens = np.mean(p_sp_test_seeds, axis=0)
        p_sf_test_ens = np.mean(p_sf_test_seeds, axis=0)
        
        # Pose tunggal seed-ensemble
        split_metrics[sp]["spoter_seedens"] = [calculate_macro_top1(y_test, np.argmax(p_sp_test_ens, axis=1))]
        split_w[sp]["spoter_seedens"] = ["-"]
        split_metrics[sp]["siformer_seedens"] = [calculate_macro_top1(y_test, np.argmax(p_sf_test_ens, axis=1))]
        split_w[sp]["siformer_seedens"] = ["-"]
        
        # Bobot sama seed-ensemble
        split_metrics[sp]["ens_ms_seedens_eq"] = [calculate_macro_top1(y_test, np.argmax(0.5 * p_mv_test + 0.5 * p_sp_test_ens, axis=1))]
        split_w[sp]["ens_ms_seedens_eq"] = [0.5]
        split_metrics[sp]["ens_msif_seedens_eq"] = [calculate_macro_top1(y_test, np.argmax(0.5 * p_mv_test + 0.5 * p_sf_test_ens, axis=1))]
        split_w[sp]["ens_msif_seedens_eq"] = [0.5]
        split_metrics[sp]["ens_all_seedens_eq"] = [calculate_macro_top1(y_test, np.argmax((1.0/3.0)*p_mv_test + (1.0/3.0)*p_sp_test_ens + (1.0/3.0)*p_sf_test_ens, axis=1))]
        split_w[sp]["ens_all_seedens_eq"] = [0.333]
        
        # Val-tuned w seed-ensemble
        w_ms_se, _ = tune_weight_on_val(p_mv_val, p_sp_val_ens, None, y_val)
        p_ms_se_opt = w_ms_se * p_mv_test + (1.0 - w_ms_se) * p_sp_test_ens
        split_metrics[sp]["ens_ms_seedens_opt"] = [calculate_macro_top1(y_test, np.argmax(p_ms_se_opt, axis=1))]
        split_w[sp]["ens_ms_seedens_opt"] = [w_ms_se]
        
        w_msif_se, _ = tune_weight_on_val(p_mv_val, p_sf_val_ens, None, y_val)
        p_msif_se_opt = w_msif_se * p_mv_test + (1.0 - w_msif_se) * p_sf_test_ens
        split_metrics[sp]["ens_msif_seedens_opt"] = [calculate_macro_top1(y_test, np.argmax(p_msif_se_opt, axis=1))]
        split_w[sp]["ens_msif_seedens_opt"] = [w_msif_se]
        
        w_all_se, _ = tune_weight_on_val(p_mv_val, p_sp_val_ens, p_sf_val_ens, y_val)
        wp_se = (1.0 - w_all_se) / 2.0
        p_all_se_opt = w_all_se * p_mv_test + wp_se * p_sp_test_ens + wp_se * p_sf_test_ens
        split_metrics[sp]["ens_all_seedens_opt"] = [calculate_macro_top1(y_test, np.argmax(p_all_se_opt, axis=1))]
        split_w[sp]["ens_all_seedens_opt"] = [w_all_se]
        
        # Simpan detail B4 untuk tabel B4
        if sp == "B4":
            b4_details = {
                "vids": vids_mvit_test,
                "y_true": y_test,
                "p_mv_test": p_mv_test,
                "p_sp_test_seeds": p_sp_test_seeds,
                "p_sf_test_seeds": p_sf_test_seeds,
                "p_sp_test_ens": p_sp_test_ens,
                "p_sf_test_ens": p_sf_test_ens,
                "preds_ms_opt": preds_ms_opt,
                "preds_msif_opt": preds_msif_opt,
                "preds_all_opt": preds_all_opt,
                "p_ms_se_opt": p_ms_se_opt,
                "p_msif_se_opt": p_msif_se_opt,
                "p_all_se_opt": p_all_se_opt,
            }
            
    # Susun Tabel ensemble_v3.csv
    row_configs = [
        # (Model label, Varian, Key di split_metrics, is_per_seed)
        ("SPOTER (3-seed acc mean)", "Tunggal", "spoter_single_seeds", True),
        ("SiFormer (3-seed acc mean)", "Tunggal", "siformer_single_seeds", True),
        ("MViTv2-S (1 seed)", "Tunggal", "mvit_single", False),
        ("MViTv2 + SPOTER", "Bobot Sama (Per-seed)", "ens_ms_eq", True),
        ("MViTv2 + SPOTER", "Val-Tuned w (Per-seed)", "ens_ms_opt", True),
        ("MViTv2 + SiFormer", "Bobot Sama (Per-seed)", "ens_msif_eq", True),
        ("MViTv2 + SiFormer", "Val-Tuned w (Per-seed)", "ens_msif_opt", True),
        ("MViTv2 + SPOTER + SiFormer", "Bobot Sama (Per-seed)", "ens_all_eq", True),
        ("MViTv2 + SPOTER + SiFormer", "Val-Tuned w (Per-seed)", "ens_all_opt", True),
        ("SPOTER (seed-ensemble)", "Seed-Ensemble Probs", "spoter_seedens", False),
        ("SiFormer (seed-ensemble)", "Seed-Ensemble Probs", "siformer_seedens", False),
        ("MViTv2 + SPOTER (seed-ensemble)", "Bobot Sama (Seed-Ensemble)", "ens_ms_seedens_eq", False),
        ("MViTv2 + SPOTER (seed-ensemble)", "Val-Tuned w (Seed-Ensemble)", "ens_ms_seedens_opt", False),
        ("MViTv2 + SiFormer (seed-ensemble)", "Bobot Sama (Seed-Ensemble)", "ens_msif_seedens_eq", False),
        ("MViTv2 + SiFormer (seed-ensemble)", "Val-Tuned w (Seed-Ensemble)", "ens_msif_seedens_opt", False),
        ("MViTv2 + SPOTER + SiFormer (seed-ensemble)", "Bobot Sama (Seed-Ensemble)", "ens_all_seedens_eq", False),
        ("MViTv2 + SPOTER + SiFormer (seed-ensemble)", "Val-Tuned w (Seed-Ensemble)", "ens_all_seedens_opt", False),
    ]
    
    rows_v3 = []
    for model_label, var_label, metric_key, is_per_seed in row_configs:
        row = {
            "model_kombinasi": model_label,
            "varian": var_label,
        }
        
        for sp in splits:
            vals = split_metrics[sp][metric_key]
            if is_per_seed:
                row[sp] = format_mean_range(vals, include_range_span=True)
            else:
                row[sp] = f"{vals[0]:.2f}"
                
        # Rerata Fold 2-5
        if is_per_seed:
            f25_per_seed = [
                float(np.mean([split_metrics[sp][metric_key][s] for sp in ["B2", "B3", "B4", "B5"]]))
                for s in range(3)
            ]
            row["rerata_fold2_5"] = format_mean_range(f25_per_seed, include_range_span=True)
            
            f25_nob4_per_seed = [
                float(np.mean([split_metrics[sp][metric_key][s] for sp in ["B2", "B3", "B5"]]))
                for s in range(3)
            ]
            row["rerata_fold2_5_tanpa_b4"] = format_mean_range(f25_nob4_per_seed, include_range_span=True)
            
            f15_per_seed = [
                float(np.mean([split_metrics[sp][metric_key][s] for sp in ["B1", "B2", "B3", "B4", "B5"]]))
                for s in range(3)
            ]
            row["rerata_fold1_5"] = format_mean_range(f15_per_seed, include_range_span=True)
            
            # Format w_terpilih
            w_strs = []
            for sp in splits:
                w_vals = split_w[sp][metric_key]
                if w_vals == ["-"] or w_vals == ["-", "-", "-"]:
                    w_strs.append(f"{sp}:-")
                elif len(set(w_vals)) == 1:
                    w_strs.append(f"{sp}:{w_vals[0]}")
                else:
                    w_strs.append(f"{sp}:[{','.join(str(w) for w in w_vals)}]")
            row["w_terpilih"] = "; ".join(w_strs)
        else:
            f25_val = float(np.mean([split_metrics[sp][metric_key][0] for sp in ["B2", "B3", "B4", "B5"]]))
            row["rerata_fold2_5"] = f"{f25_val:.2f}"
            
            f25_nob4_val = float(np.mean([split_metrics[sp][metric_key][0] for sp in ["B2", "B3", "B5"]]))
            row["rerata_fold2_5_tanpa_b4"] = f"{f25_nob4_val:.2f}"
            
            f15_val = float(np.mean([split_metrics[sp][metric_key][0] for sp in ["B1", "B2", "B3", "B4", "B5"]]))
            row["rerata_fold1_5"] = f"{f15_val:.2f}"
            
            w_strs = []
            for sp in splits:
                w_val = split_w[sp][metric_key][0]
                w_strs.append(f"{sp}:{w_val}")
            row["w_terpilih"] = "; ".join(w_strs)
            
        rows_v3.append(row)
        
    df_v3 = pd.DataFrame(rows_v3)
    out_v3_path = REPO_ROOT / "results" / "tables" / "ensemble_v3.csv"
    df_v3.to_csv(out_v3_path, index=False)
    print(f"\nTabel Ensemble v3 tersimpan di: {out_v3_path}")
    
    # Susun Tabel B4_ensemble_left_hand_v3.csv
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
    
    def compute_group_metrics(preds_list: List[np.ndarray]) -> Dict[str, str]:
        res = {}
        for grp in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
            mask = (kelompok_arr == grp)
            n_grp = int(np.sum(mask))
            grp_accs = [float(np.mean(p[mask] == y_b4[mask]) * 100.0) for p in preds_list]
            res[f"{grp.lower().replace(' ', '_')}_acc"] = format_mean_range(grp_accs, include_range_span=(len(preds_list) > 1))
            res[f"{grp.lower().replace(' ', '_')}_n"] = n_grp
            
        micro_accs = [calculate_micro_top1(y_b4, p) for p in preds_list]
        macro_accs = [calculate_macro_top1(y_b4, p) for p in preds_list]
        res["keseluruhan_top1"] = format_mean_range(micro_accs, include_range_span=(len(preds_list) > 1))
        res["keseluruhan_macro"] = format_mean_range(macro_accs, include_range_span=(len(preds_list) > 1))
        return res
        
    p_mv = b4_details["p_mv_test"]
    p_sp = b4_details["p_sp_test_seeds"]
    p_sf = b4_details["p_sf_test_seeds"]
    p_sp_ens = b4_details["p_sp_test_ens"]
    p_sf_ens = b4_details["p_sf_test_ens"]
    
    b4_rows = []
    
    # 1. Single Models
    b4_rows.append({"model_kombinasi": "SPOTER (3-seed acc mean)", "varian": "Tunggal",
                    **compute_group_metrics([np.argmax(p_sp[s], axis=1) for s in range(3)])})
    b4_rows.append({"model_kombinasi": "SiFormer (3-seed acc mean)", "varian": "Tunggal",
                    **compute_group_metrics([np.argmax(p_sf[s], axis=1) for s in range(3)])})
    b4_rows.append({"model_kombinasi": "MViTv2-S (1 seed)", "varian": "Tunggal",
                    **compute_group_metrics([np.argmax(p_mv, axis=1)])})
                    
    # 2. Ensemble Per-Seed Bobot Sama
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER", "varian": "Bobot Sama (Per-seed)",
                    **compute_group_metrics([np.argmax(0.5*p_mv + 0.5*p_sp[s], axis=1) for s in range(3)])})
    # 3. Ensemble Per-Seed Val-Tuned w
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER", "varian": "Val-Tuned w (Per-seed)",
                    **compute_group_metrics(b4_details["preds_ms_opt"])})
                    
    b4_rows.append({"model_kombinasi": "MViTv2 + SiFormer", "varian": "Bobot Sama (Per-seed)",
                    **compute_group_metrics([np.argmax(0.5*p_mv + 0.5*p_sf[s], axis=1) for s in range(3)])})
    b4_rows.append({"model_kombinasi": "MViTv2 + SiFormer", "varian": "Val-Tuned w (Per-seed)",
                    **compute_group_metrics(b4_details["preds_msif_opt"])})
                    
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER + SiFormer", "varian": "Bobot Sama (Per-seed)",
                    **compute_group_metrics([np.argmax((1.0/3.0)*p_mv + (1.0/3.0)*p_sp[s] + (1.0/3.0)*p_sf[s], axis=1) for s in range(3)])})
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER + SiFormer", "varian": "Val-Tuned w (Per-seed)",
                    **compute_group_metrics(b4_details["preds_all_opt"])})
                    
    # 4. Seed-Ensemble Probs
    b4_rows.append({"model_kombinasi": "SPOTER (seed-ensemble)", "varian": "Seed-Ensemble Probs",
                    **compute_group_metrics([np.argmax(p_sp_ens, axis=1)])})
    b4_rows.append({"model_kombinasi": "SiFormer (seed-ensemble)", "varian": "Seed-Ensemble Probs",
                    **compute_group_metrics([np.argmax(p_sf_ens, axis=1)])})
                    
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER (seed-ensemble)", "varian": "Bobot Sama (Seed-Ensemble)",
                    **compute_group_metrics([np.argmax(0.5*p_mv + 0.5*p_sp_ens, axis=1)])})
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER (seed-ensemble)", "varian": "Val-Tuned w (Seed-Ensemble)",
                    **compute_group_metrics([np.argmax(b4_details["p_ms_se_opt"], axis=1)])})
                    
    b4_rows.append({"model_kombinasi": "MViTv2 + SiFormer (seed-ensemble)", "varian": "Bobot Sama (Seed-Ensemble)",
                    **compute_group_metrics([np.argmax(0.5*p_mv + 0.5*p_sf_ens, axis=1)])})
    b4_rows.append({"model_kombinasi": "MViTv2 + SiFormer (seed-ensemble)", "varian": "Val-Tuned w (Seed-Ensemble)",
                    **compute_group_metrics([np.argmax(b4_details["p_msif_se_opt"], axis=1)])})
                    
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER + SiFormer (seed-ensemble)", "varian": "Bobot Sama (Seed-Ensemble)",
                    **compute_group_metrics([np.argmax((1.0/3.0)*p_mv + (1.0/3.0)*p_sp_ens + (1.0/3.0)*p_sf_ens, axis=1)])})
    b4_rows.append({"model_kombinasi": "MViTv2 + SPOTER + SiFormer (seed-ensemble)", "varian": "Val-Tuned w (Seed-Ensemble)",
                    **compute_group_metrics([np.argmax(b4_details["p_all_se_opt"], axis=1)])})
                    
    df_b4_v3 = pd.DataFrame(b4_rows)
    out_b4_v3_path = REPO_ROOT / "results" / "tables" / "B4_ensemble_left_hand_v3.csv"
    df_b4_v3.to_csv(out_b4_v3_path, index=False)
    print(f"Tabel B4 Kelompok Tangan Kiri v3 tersimpan di: {out_b4_v3_path}")


if __name__ == "__main__":
    run_evaluation_v3()
