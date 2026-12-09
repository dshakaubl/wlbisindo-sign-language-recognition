"""
Skrip Pembangkit Tabel Akhir SSF (Tabel 6 & Analisis Kelompok B4).

Menghasilkan langsung dari file hasil:
1. results/tables/table6_ssf_trainval.csv:
   Per model (SPOTER 3 seed; SiFormer 3 seed x 10 pass):
   Kolom: model, kondisi, A, B1, B2, B3, B4, B5, mean B2–B5 ± SD, mean B2–B5 tanpa B4
   Untuk 3 kondisi:
   - Tanpa SSF (produksi lama)
   - SSF hanya uji
   - SSF latih+uji
   Metrik: macro top-1 atas kelas yang ada di subset test.

2. results/tables/B4_groups_ssf_train.csv:
   Akurasi B4 SSF latih+uji per kelompok (Terdeteksi 169 / Tidak terdeteksi 111 / Dua tangan 40),
   definisi kelompok sama persis dengan Tabel IV.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TWO_HANDED_LABELS = {8, 17, 25, 27}  # Motor, Bagaimana, Teman, Rumah


def calculate_macro_top1(df: pd.DataFrame) -> float:
    """Macro top-1 recall rata-rata pada kelas yang ada di ground truth df['label']."""
    unique_classes = sorted(df["label"].unique())
    recalls = []
    for c in unique_classes:
        c_sub = df[df["label"] == c]
        hit = (c_sub["pred_top1"] == c_sub["label"]).sum()
        total = len(c_sub)
        recalls.append(hit / total if total > 0 else 0.0)
    return float(np.mean(recalls) * 100.0) if recalls else 0.0


def calculate_micro_top1(df: pd.DataFrame) -> float:
    """Micro top-1 accuracy."""
    return float((df["pred_top1"] == df["label"]).mean() * 100.0)


def get_spoter_no_ssf_macro(split: str, seed: int) -> float:
    parent = "A" if split == "A" else "B"
    pred_path = REPO_ROOT / f"results/production/{parent}/results/{split}_spoter_s{seed}/predictions.csv"
    if not pred_path.exists():
        # Coba alternatif path
        pred_path = REPO_ROOT / f"results/production/{parent}/{split}_spoter_s{seed}/predictions.csv"
    df = pd.read_csv(pred_path)
    return calculate_macro_top1(df)


def get_siformer_no_ssf_macro(split: str, seed: int) -> float:
    # 10 pass per seed
    pass_macros = []
    for k in range(10):
        p_csv = REPO_ROOT / f"results/eval_multipass/{split}_siformer_s{seed}/pass_{k}.csv"
        df = pd.read_csv(p_csv)
        pass_macros.append(calculate_macro_top1(df))
    return float(np.mean(pass_macros))


def get_spoter_test_ssf_macro(split: str, seed: int) -> float:
    # Dari results/probs_filtered/
    npz_path = REPO_ROOT / f"results/probs_filtered/{split}_spoter_s{seed}/test.npz"
    if npz_path.exists():
        d = np.load(npz_path, allow_pickle=True)
        pred = np.argmax(d["probs"], axis=1)
        df = pd.DataFrame({"label": d["label"], "pred_top1": pred})
        return calculate_macro_top1(df)
    raise FileNotFoundError(f"File {npz_path} tidak ditemukan!")


def get_siformer_test_ssf_macro(split: str, seed: int) -> float:
    # Dari results/probs_filtered/ (probabilitas rata-rata 10 lintasan)
    npz_path = REPO_ROOT / f"results/probs_filtered/{split}_siformer_s{seed}/test.npz"
    if npz_path.exists():
        d = np.load(npz_path, allow_pickle=True)
        pred = np.argmax(d["probs"], axis=1)
        df = pd.DataFrame({"label": d["label"], "pred_top1": pred})
        return calculate_macro_top1(df)
    raise FileNotFoundError(f"File {npz_path} tidak ditemukan!")


def get_spoter_trainval_ssf_macro(split: str, seed: int) -> float:
    pred_path = REPO_ROOT / f"results/production_ssf/results/{split}_spoter_s{seed}_ssf/predictions.csv"
    df = pd.read_csv(pred_path)
    return calculate_macro_top1(df)


def get_siformer_trainval_ssf_macro(split: str, seed: int) -> float:
    pass_macros = []
    for k in range(10):
        p_csv = REPO_ROOT / f"results/eval_multipass_ssf/{split}_siformer_s{seed}_ssf/pass_{k}.csv"
        df = pd.read_csv(p_csv)
        pass_macros.append(calculate_macro_top1(df))
    return float(np.mean(pass_macros))


def compute_table6():
    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    models = ["SPOTER", "SiFormer"]
    kondisi_list = [
        ("Tanpa SSF (produksi lama)", get_spoter_no_ssf_macro, get_siformer_no_ssf_macro),
        ("SSF hanya uji", get_spoter_test_ssf_macro, get_siformer_test_ssf_macro),
        ("SSF latih+uji", get_spoter_trainval_ssf_macro, get_siformer_trainval_ssf_macro),
    ]

    rows = []

    for model in models:
        for kondisi_name, sp_func, sf_func in kondisi_list:
            func = sp_func if model == "SPOTER" else sf_func
            row = {
                "model": model,
                "kondisi": kondisi_name,
            }

            split_means = {}
            for sp in splits:
                seed_vals = [func(sp, s) for s in range(3)]
                m_val = float(np.mean(seed_vals))
                split_means[sp] = m_val
                row[sp] = round(m_val, 2)

            # Hitung B2–B5 (4 fold)
            b2_b5_vals = [split_means[sp] for sp in ["B2", "B3", "B4", "B5"]]
            mean_b2_b5 = float(np.mean(b2_b5_vals))
            sd_b2_b5 = float(np.std(b2_b5_vals, ddof=1))
            row["mean B2–B5 ± SD"] = f"{mean_b2_b5:.2f} ± {sd_b2_b5:.2f}"

            # Hitung B2–B5 tanpa B4 (3 fold: B2, B3, B5)
            b2_b5_no_b4 = [split_means[sp] for sp in ["B2", "B3", "B5"]]
            mean_no_b4 = float(np.mean(b2_b5_no_b4))
            row["mean B2–B5 tanpa B4"] = f"{mean_no_b4:.2f}"

            rows.append(row)

    df_table6 = pd.DataFrame(rows)
    out_path = REPO_ROOT / "results/tables/table6_ssf_trainval.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_table6.to_csv(out_path, index=False)
    print(f"\n[OK] table6_ssf_trainval.csv berhasil disimpan di: {out_path.relative_to(REPO_ROOT)}")
    return df_table6


def compute_b4_groups_table():
    meta_df = pd.read_csv(REPO_ROOT / "data/keypoints/meta.csv")
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))

    def classify(vid: str, lbl: int) -> str:
        if int(lbl) in TWO_HANDED_LABELS:
            return "Dua tangan"
        pct = float(s3_meta.get(vid, 0.0))
        return "Terdeteksi" if pct > 40.0 else "Tidak terdeteksi"

    groups_order = ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]
    rows = []

    # 1. SPOTER B4 SSF
    spoter_seed_dfs = []
    for s in range(3):
        p_csv = REPO_ROOT / f"results/production_ssf/results/B4_spoter_s{s}_ssf/predictions.csv"
        df = pd.read_csv(p_csv)
        df["kelompok"] = [classify(v, l) for v, l in zip(df["video_id"], df["label"])]
        df["correct"] = (df["pred_top1"] == df["label"]).astype(int)
        spoter_seed_dfs.append(df)

    sp_stats = {grp: [] for grp in groups_order}
    for s, df in enumerate(spoter_seed_dfs):
        for grp in groups_order:
            sub = df[df["kelompok"] == grp]
            n = len(sub)
            n_corr = int(sub["correct"].sum())
            acc = round((n_corr / n) * 100.0, 2) if n > 0 else 0.0
            rows.append({
                "model": "SPOTER",
                "seed": f"s{s}",
                "kelompok": grp,
                "jumlah_video": n,
                "jumlah_benar": float(n_corr),
                "akurasi_top1": acc,
            })
            sp_stats[grp].append((n, n_corr, acc))

    for grp in groups_order:
        n = sp_stats[grp][0][0]
        avg_corr = round(float(np.mean([item[1] for item in sp_stats[grp]])), 2)
        avg_acc = round(float(np.mean([item[2] for item in sp_stats[grp]])), 2)
        rows.append({
            "model": "SPOTER",
            "seed": "rerata",
            "kelompok": grp,
            "jumlah_video": n,
            "jumlah_benar": avg_corr,
            "akurasi_top1": avg_acc,
        })

    # 2. SiFormer B4 SSF (10-pass per seed)
    sf_stats = {grp: [] for grp in groups_order}
    for s in range(3):
        # Ambil rerata dari 10 pass untuk seed s
        pass_group_stats = {grp: [] for grp in groups_order}
        for k in range(10):
            p_csv = REPO_ROOT / f"results/eval_multipass_ssf/B4_siformer_s{s}_ssf/pass_{k}.csv"
            df = pd.read_csv(p_csv)
            df["kelompok"] = [classify(v, l) for v, l in zip(df["video_id"], df["label"])]
            df["correct"] = (df["pred_top1"] == df["label"]).astype(int)
            for grp in groups_order:
                sub = df[df["kelompok"] == grp]
                n = len(sub)
                n_corr = int(sub["correct"].sum())
                acc = (n_corr / n) * 100.0 if n > 0 else 0.0
                pass_group_stats[grp].append((n, n_corr, acc))

        for grp in groups_order:
            n = pass_group_stats[grp][0][0]
            m_corr = round(float(np.mean([x[1] for x in pass_group_stats[grp]])), 2)
            m_acc = round(float(np.mean([x[2] for x in pass_group_stats[grp]])), 2)
            rows.append({
                "model": "SiFormer",
                "seed": f"s{s}",
                "kelompok": grp,
                "jumlah_video": n,
                "jumlah_benar": m_corr,
                "akurasi_top1": m_acc,
            })
            sf_stats[grp].append((n, m_corr, m_acc))

    for grp in groups_order:
        n = sf_stats[grp][0][0]
        avg_corr = round(float(np.mean([item[1] for item in sf_stats[grp]])), 2)
        avg_acc = round(float(np.mean([item[2] for item in sf_stats[grp]])), 2)
        rows.append({
            "model": "SiFormer",
            "seed": "rerata",
            "kelompok": grp,
            "jumlah_video": n,
            "jumlah_benar": avg_corr,
            "akurasi_top1": avg_acc,
        })

    df_b4_groups = pd.DataFrame(rows)
    out_path = REPO_ROOT / "results/tables/B4_groups_ssf_train.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_b4_groups.to_csv(out_path, index=False)
    print(f"\n[OK] B4_groups_ssf_train.csv berhasil disimpan di: {out_path.relative_to(REPO_ROOT)}")
    return df_b4_groups


def main():
    print("=" * 80)
    print("GENERATOR TABEL AKHIR SSF (TABEL 6 & B4 GROUPS)")
    print("=" * 80)

    # 1. Tabel 6
    df_table6 = compute_table6()

    # 2. Tabel B4 Groups
    df_b4_groups = compute_b4_groups_table()

    print("\nSemua tabel selesai dibuat.")


if __name__ == "__main__":
    main()
