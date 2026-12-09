"""Aggregasi Metrik Produksi: Pose (SPOTER & SiFormer) dan RGB Video (MViTv2-S).

Tahap 10:
1. Memuat seluruh summary.json dari Skenario A, B (pose), dan MViTv2 (results/mvit).
2. Validasi keseragaman lingkungan per model:
   - Pose: GPU T4, PyTorch 2.11
   - MViTv2: GPU TITAN RTX, PyTorch 2.1.2
3. Menghasilkan tabel versi 1 (asli) dan versi 3:
   - results/tables/tabel1_skenarioA_v3.csv
   - results/tables/tabel2_skenarioB_v3.csv (ditambah Fold 2-5 tanpa B4 untuk ketiga model, MViTv2 ditandai 1 seed)
   - results/tables/tabel3_penurunan_v3.csv (ditambah perbandingan penurunan tanpa B4)
4. Menghasilkan perbandingan analisis tangan kiri B4 (3 model):
   - results/tables/B4_left_hand_3model.csv
5. Menghasilkan tabel recall per kata x fold (3 model):
   - results/tables/B_per_kelas_3model.csv
   - results/tables/selisih_recall_gte_50.csv
6. Membuat ulang figur paper:
   - results/figures/B4_left_hand_vs_recall_paper.png (3 model, SiFormer 10-pass)
"""

import os
import json
import argparse
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

LABEL_TO_GLOSS = {
    0: "Air",
    1: "Belajar",
    2: "Cari",
    3: "Hari",
    4: "Ingat",
    5: "Lagi",
    6: "Maaf",
    7: "Makan",
    8: "Motor",
    9: "Saya",
    10: "Terima kasih",
    11: "Tuli",
    12: "Apa",
    13: "Siapa",
    14: "Kapan",
    15: "Di mana",
    16: "Mengapa",
    17: "Bagaimana",
    18: "Merah",
    19: "Kuning",
    20: "Hijau",
    21: "Hitam",
    22: "Dengar",
    23: "Berangkat",
    24: "Datang",
    25: "Teman",
    26: "Keluarga",
    27: "Rumah",
    28: "Pagi",
    29: "Siang",
    30: "Sore",
    31: "Malam",
}

TWO_HANDED_LABELS = {8, 17, 25, 27}  # Motor, Bagaimana, Teman, Rumah


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregasi metrik run produksi Skenario A, B (Pose & MViTv2)")
    parser.add_argument("--root_a", type=str, default="results/production/A",
                        help="Direktori tempat summary.json Skenario A")
    parser.add_argument("--root_b", type=str, default="results/production/B",
                        help="Direktori tempat summary.json Skenario B")
    parser.add_argument("--root_mvit", type=str, default="results/mvit",
                        help="Direktori tempat summary.json MViTv2-S")
    parser.add_argument("--multipass_dir", type=str, default="results/eval_multipass",
                        help="Direktori evaluasi multi-lintasan SiFormer")
    parser.add_argument("--meta_path", type=str, default="data/keypoints/meta.csv",
                        help="Path ke file meta.csv keypoints")
    parser.add_argument("--tables_dir", type=str, default="results/tables",
                        help="Direktori keluaran untuk tabel CSV")
    parser.add_argument("--figures_dir", type=str, default="results/figures",
                        help="Direktori keluaran untuk figur grafik")
    return parser.parse_args()


def load_summaries(dir_path: Path):
    if not dir_path.exists():
        return []
    summary_files = list(dir_path.glob("**/summary.json"))
    records = []
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["_summary_path"] = str(sf)
            records.append(data)
        except Exception as e:
            print(f"Error reading {sf}: {e}")
    return records


def validate_environments(df_all: pd.DataFrame):
    print("\n" + "=" * 80)
    print("VALIDASI KESERAGAMAN LINGKUNGAN PER MODEL")
    print("=" * 80)

    # 1. Model Pose: SPOTER & SiFormer (36 run)
    df_pose = df_all[df_all["model"].str.lower().isin(["spoter", "siformer"])]
    print("\n[Model Pose: SPOTER & SiFormer]")
    if not df_pose.empty:
        pose_gpus = df_pose["gpu_name"].dropna().unique()
        pose_torch = df_pose["torch_version"].dropna().unique()
        pose_commits = df_pose["git_commit"].dropna().unique()
        print(f"  Jumlah run      : {len(df_pose)}")
        print(f"  GPU unik        : {list(pose_gpus)}")
        print(f"  PyTorch unik    : {list(pose_torch)}")
        print(f"  Git commit unik : {list(pose_commits)}")

        all_t4 = all("T4" in str(g) for g in pose_gpus)
        all_torch211 = all(str(t).startswith("2.11") for t in pose_torch)
        if all_t4:
            print("  -> Status GPU Pose: Seluruh run menggunakan GPU T4 [VALID/SERAGAM]")
        else:
            print(f"  [PERINGATAN] Terdeteksi GPU bukan T4: {pose_gpus}")
        if all_torch211:
            print("  -> Status Torch Pose: Seluruh run menggunakan PyTorch 2.11 [VALID/SERAGAM]")
        else:
            print(f"  [PERINGATAN] Terdeteksi PyTorch bukan 2.11: {pose_torch}")

    # 2. Model Video RGB: MViTv2-S (6 run)
    df_mvit = df_all[df_all["model"].str.lower().isin(["mvit", "mvitv2", "mvitv2-s"])]
    print("\n[Model Video: MViTv2-S]")
    if not df_mvit.empty:
        mvit_gpus = df_mvit["gpu_name"].dropna().unique()
        mvit_torch = df_mvit["torch_version"].dropna().unique()
        mvit_commits = df_mvit["git_commit"].dropna().unique()
        print(f"  Jumlah run      : {len(df_mvit)}")
        print(f"  GPU unik        : {list(mvit_gpus)}")
        print(f"  PyTorch unik    : {list(mvit_torch)}")
        print(f"  Git commit unik : {list(mvit_commits)}")

        all_titan = all("TITAN RTX" in str(g) for g in mvit_gpus)
        all_torch212 = all(str(t).startswith("2.1.2") for t in mvit_torch)
        if all_titan:
            print("  -> Status GPU MViTv2: Seluruh run menggunakan GPU NVIDIA TITAN RTX [VALID/SERAGAM]")
        else:
            print(f"  [PERINGATAN] Terdeteksi GPU bukan TITAN RTX: {mvit_gpus}")
        if all_torch212:
            print("  -> Status Torch MViTv2: Seluruh run menggunakan PyTorch 2.1.2 [VALID/SERAGAM]")
        else:
            print(f"  [PERINGATAN] Terdeteksi PyTorch bukan 2.1.2: {mvit_torch}")


def generate_v3_tables(tables_path: Path, mvit_dir: Path):
    print("\n" + "=" * 80)
    print("MEMBENTUK TABEL VERSI 3: TABEL 1, 2, 3")
    print("=" * 80)

    # ----------------------------------------------------
    # TABEL 1 v3: SKENARIO A (SPOTER, SiFormer, MViTv2-S)
    # ----------------------------------------------------
    t1_v2 = pd.read_csv(tables_path / "tabel1_skenarioA_v2.csv")

    with open(mvit_dir / "A_mvit_s0" / "summary.json", "r", encoding="utf-8") as f:
        mvit_a = json.load(f)

    mvit_a_macro = round(mvit_a["test_macro_top1"] * 100.0, 2)
    mvit_a_micro = round(mvit_a["micro_top1"] * 100.0, 2)
    mvit_a_top5 = round(mvit_a["macro_top5"] * 100.0, 2)

    mvit_a_row = {
        "model": "MViTv2-S",
        "n_seeds": 1,
        "micro_top1_mean": mvit_a_micro,
        "micro_top1_sd_multipass": 0.0,
        "micro_top1_range": f"{mvit_a_micro:.2f} (1 seed)",
        "macro_top1_mean": mvit_a_macro,
        "macro_top1_sd_multipass": 0.0,
        "macro_top1_orig_gpu": mvit_a_macro,
        "macro_top1_range": f"{mvit_a_macro:.2f} (1 seed)",
        "macro_top5_mean": mvit_a_top5,
        "macro_top5_sd_multipass": 0.0,
        "macro_top5_range": f"{mvit_a_top5:.2f} (1 seed)",
        "best_epoch_mean": float(mvit_a["best_epoch"]),
        "best_epoch_range": str(mvit_a["best_epoch"]),
        "artikel_top1": "-",
    }

    t1_v3_records = t1_v2.to_dict(orient="records") + [mvit_a_row]
    df_t1_v3 = pd.DataFrame(t1_v3_records)
    out_t1_v3 = tables_path / "tabel1_skenarioA_v3.csv"
    df_t1_v3.to_csv(out_t1_v3, index=False)
    print(f"Tabel 1 v3 tersimpan di: {out_t1_v3}")

    # ----------------------------------------------------
    # TABEL 2 v3: SKENARIO B (SPOTER, SiFormer, MViTv2-S)
    # ----------------------------------------------------
    t2_v2 = pd.read_csv(tables_path / "tabel2_skenarioB_v2.csv")

    # 1. SPOTER
    spoter_rows = t2_v2[t2_v2["model"] == "SPOTER"].to_dict(orient="records")
    spoter_folds = {r["fold"]: r for r in spoter_rows}
    sp_f25_nob4_vals = [spoter_folds[f]["macro_top1_mean"] for f in ["B2", "B3", "B5"]]
    sp_f25_nob4_mean = round(float(np.mean(sp_f25_nob4_vals)), 2)
    sp_f25_nob4_sd = round(float(np.std(sp_f25_nob4_vals, ddof=1)), 2)

    spoter_records_v3 = []
    for r in spoter_rows:
        spoter_records_v3.append(r)
        if r["fold"] == "Fold 2–5 (Rerata ± SD)":
            spoter_records_v3.append({
                "model": "SPOTER",
                "fold": "Fold 2–5 tanpa B4 (Rerata ± SD)",
                "macro_top1_mean": sp_f25_nob4_mean,
                "macro_top1_sd_multipass": sp_f25_nob4_sd,
                "macro_top1_orig_gpu": sp_f25_nob4_mean,
                "macro_top1_range": f"±{sp_f25_nob4_sd:.2f}",
            })

    # 2. SiFormer
    siformer_rows = t2_v2[t2_v2["model"] == "SiFormer"].to_dict(orient="records")
    siformer_folds = {r["fold"]: r for r in siformer_rows}
    sif_f25_nob4_vals = [siformer_folds[f]["macro_top1_mean"] for f in ["B2", "B3", "B5"]]
    sif_f25_nob4_gpus = [siformer_folds[f]["macro_top1_orig_gpu"] for f in ["B2", "B3", "B5"]]
    sif_f25_nob4_mean = round(float(np.mean(sif_f25_nob4_vals)), 2)
    sif_f25_nob4_sd = round(float(np.std(sif_f25_nob4_vals, ddof=1)), 2)
    sif_f25_nob4_gpu_mean = round(float(np.mean(sif_f25_nob4_gpus)), 2)

    siformer_records_v3 = []
    for r in siformer_rows:
        siformer_records_v3.append(r)
        if r["fold"] == "Fold 2–5 (Rerata ± SD)":
            siformer_records_v3.append({
                "model": "SiFormer",
                "fold": "Fold 2–5 tanpa B4 (Rerata ± SD)",
                "macro_top1_mean": sif_f25_nob4_mean,
                "macro_top1_sd_multipass": sif_f25_nob4_sd,
                "macro_top1_orig_gpu": sif_f25_nob4_gpu_mean,
                "macro_top1_range": f"±{sif_f25_nob4_sd:.2f}",
            })

    # 3. MViTv2-S
    mvit_folds = {}
    for f in ["B1", "B2", "B3", "B4", "B5"]:
        with open(mvit_dir / f"{f}_mvit_s0" / "summary.json", "r", encoding="utf-8") as fp:
            d = json.load(fp)
        mvit_folds[f] = round(d["test_macro_top1"] * 100.0, 2)

    mvit_records_v3 = []
    for f in ["B1", "B2", "B3", "B4", "B5"]:
        mvit_records_v3.append({
            "model": "MViTv2-S",
            "fold": f,
            "macro_top1_mean": mvit_folds[f],
            "macro_top1_sd_multipass": 0.0,
            "macro_top1_orig_gpu": mvit_folds[f],
            "macro_top1_range": "1 seed",
        })

    mvit_f25_vals = [mvit_folds[f] for f in ["B2", "B3", "B4", "B5"]]
    mvit_f25_mean = round(float(np.mean(mvit_f25_vals)), 2)
    mvit_f25_sd = round(float(np.std(mvit_f25_vals, ddof=1)), 2)
    mvit_records_v3.append({
        "model": "MViTv2-S",
        "fold": "Fold 2–5 (Rerata ± SD)",
        "macro_top1_mean": mvit_f25_mean,
        "macro_top1_sd_multipass": mvit_f25_sd,
        "macro_top1_orig_gpu": mvit_f25_mean,
        "macro_top1_range": f"±{mvit_f25_sd:.2f}",
    })

    mvit_f25_nob4_vals = [mvit_folds[f] for f in ["B2", "B3", "B5"]]
    mvit_f25_nob4_mean = round(float(np.mean(mvit_f25_nob4_vals)), 2)
    mvit_f25_nob4_sd = round(float(np.std(mvit_f25_nob4_vals, ddof=1)), 2)
    mvit_records_v3.append({
        "model": "MViTv2-S",
        "fold": "Fold 2–5 tanpa B4 (Rerata ± SD)",
        "macro_top1_mean": mvit_f25_nob4_mean,
        "macro_top1_sd_multipass": mvit_f25_nob4_sd,
        "macro_top1_orig_gpu": mvit_f25_nob4_mean,
        "macro_top1_range": f"±{mvit_f25_nob4_sd:.2f}",
    })

    mvit_f15_vals = [mvit_folds[f] for f in ["B1", "B2", "B3", "B4", "B5"]]
    mvit_f15_mean = round(float(np.mean(mvit_f15_vals)), 2)
    mvit_f15_sd = round(float(np.std(mvit_f15_vals, ddof=1)), 2)
    mvit_records_v3.append({
        "model": "MViTv2-S",
        "fold": "Fold 1–5 (Rerata ± SD)",
        "macro_top1_mean": mvit_f15_mean,
        "macro_top1_sd_multipass": mvit_f15_sd,
        "macro_top1_orig_gpu": mvit_f15_mean,
        "macro_top1_range": f"±{mvit_f15_sd:.2f}",
    })

    df_t2_v3 = pd.DataFrame(spoter_records_v3 + siformer_records_v3 + mvit_records_v3)
    out_t2_v3 = tables_path / "tabel2_skenarioB_v3.csv"
    df_t2_v3.to_csv(out_t2_v3, index=False)
    print(f"Tabel 2 v3 tersimpan di: {out_t2_v3}")

    # ----------------------------------------------------
    # TABEL 3 v3: PENURUNAN A -> B (SPOTER, SiFormer, MViTv2-S)
    # ----------------------------------------------------
    t3_v3_records = [
        {
            "model": "SPOTER",
            "n_seeds": 3,
            "skenario_A": 98.75,
            "skenario_B_fold2_5": 74.24,
            "penurunan": 24.51,
            "skenario_B_fold2_5_tanpa_b4": sp_f25_nob4_mean,
            "penurunan_tanpa_b4": round(98.75 - sp_f25_nob4_mean, 2),
            "skenario_A_orig_gpu": 98.75,
            "skenario_B_fold2_5_orig_gpu": 74.24,
            "penurunan_orig_gpu": 24.51,
            "skenario_B_fold2_5_tanpa_b4_orig_gpu": sp_f25_nob4_mean,
            "penurunan_tanpa_b4_orig_gpu": round(98.75 - sp_f25_nob4_mean, 2),
        },
        {
            "model": "SiFormer",
            "n_seeds": 3,
            "skenario_A": 98.38,
            "skenario_B_fold2_5": 74.76,
            "penurunan": 23.62,
            "skenario_B_fold2_5_tanpa_b4": sif_f25_nob4_mean,
            "penurunan_tanpa_b4": round(98.38 - sif_f25_nob4_mean, 2),
            "skenario_A_orig_gpu": 98.33,
            "skenario_B_fold2_5_orig_gpu": 74.60,
            "penurunan_orig_gpu": 23.73,
            "skenario_B_fold2_5_tanpa_b4_orig_gpu": sif_f25_nob4_gpu_mean,
            "penurunan_tanpa_b4_orig_gpu": round(98.33 - sif_f25_nob4_gpu_mean, 2),
        },
        {
            "model": "MViTv2-S",
            "n_seeds": 1,
            "skenario_A": mvit_a_macro,
            "skenario_B_fold2_5": mvit_f25_mean,
            "penurunan": round(mvit_a_macro - mvit_f25_mean, 2),
            "skenario_B_fold2_5_tanpa_b4": mvit_f25_nob4_mean,
            "penurunan_tanpa_b4": round(mvit_a_macro - mvit_f25_nob4_mean, 2),
            "skenario_A_orig_gpu": mvit_a_macro,
            "skenario_B_fold2_5_orig_gpu": mvit_f25_mean,
            "penurunan_orig_gpu": round(mvit_a_macro - mvit_f25_mean, 2),
            "skenario_B_fold2_5_tanpa_b4_orig_gpu": mvit_f25_nob4_mean,
            "penurunan_tanpa_b4_orig_gpu": round(mvit_a_macro - mvit_f25_nob4_mean, 2),
        }
    ]
    df_t3_v3 = pd.DataFrame(t3_v3_records)
    out_t3_v3 = tables_path / "tabel3_penurunan_v3.csv"
    df_t3_v3.to_csv(out_t3_v3, index=False)
    print(f"Tabel 3 v3 tersimpan di: {out_t3_v3}")

    return df_t1_v3, df_t2_v3, df_t3_v3


def generate_b4_left_hand_3model_table(prod_b: Path, multipass_dir: Path, mvit_dir: Path, meta_csv: Path, tables_path: Path):
    print("\n" + "=" * 80)
    print("MEMBENTUK TABEL B4 LEFT HAND 3 MODEL")
    print("=" * 80)
    meta_df = pd.read_csv(meta_csv)
    s3_meta = meta_df[meta_df["signer_id"] == 3].set_index("video_id")["left_hand_pct"].to_dict()

    # 1. SPOTER B4
    spoter_preds = []
    for s in [0, 1, 2]:
        p = prod_b / "results" / f"B4_spoter_s{s}" / "predictions.csv"
        df = pd.read_csv(p)
        df["left_hand_pct"] = df["video_id"].map(s3_meta)
        spoter_preds.append(df)
    df_spoter = pd.concat(spoter_preds, ignore_index=True)
    df_spoter["is_correct"] = (df_spoter["pred_top1"] == df_spoter["label"]).astype(int)

    # 2. SiFormer B4 (3 seed x 10 lintasan)
    siformer_preds = []
    for s in [0, 1, 2]:
        for k in range(10):
            p = multipass_dir / f"B4_siformer_s{s}" / f"pass_{k}.csv"
            df = pd.read_csv(p)
            df["left_hand_pct"] = df["video_id"].map(s3_meta)
            siformer_preds.append(df)
    df_siformer = pd.concat(siformer_preds, ignore_index=True)
    df_siformer["is_correct"] = (df_siformer["pred_top1"] == df_siformer["label"]).astype(int)

    # 3. MViTv2 B4 (1 seed)
    df_mvit = pd.read_csv(mvit_dir / "B4_mvit_s0" / "predictions.csv")
    df_mvit["left_hand_pct"] = df_mvit["video_id"].map(s3_meta)
    df_mvit["is_correct"] = (df_mvit["pred_top1"] == df_mvit["label"]).astype(int)

    def classify(row):
        lbl = int(row["label"])
        pct = float(row["left_hand_pct"])
        if lbl in TWO_HANDED_LABELS:
            return "Dua tangan"
        elif pct > 40.0:
            return "Terdeteksi"
        else:
            return "Tidak terdeteksi"

    for df in [df_spoter, df_siformer, df_mvit]:
        df["kelompok"] = df.apply(classify, axis=1)

    rows = []
    models_info = [
        ("SPOTER", "3 seed (rerata)", df_spoter, 3),
        ("SiFormer", "3 seed × 10 lintasan (rerata)", df_siformer, 30),
        ("MViTv2-S", "1 seed (s0)", df_mvit, 1),
    ]

    for m_name, eval_desc, df, divisor in models_info:
        for grp in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
            sub = df[df["kelompok"] == grp]
            n_vid = len(sub) // divisor
            total_corr = sub["is_correct"].sum()
            avg_corr = total_corr / divisor
            acc = (total_corr / len(sub)) * 100.0

            p_2h = (sub["pred_top1"].isin(TWO_HANDED_LABELS)).sum()
            pct_2h = (p_2h / len(sub)) * 100.0

            rows.append({
                "model": m_name,
                "evaluasi": eval_desc,
                "kelompok": grp,
                "jumlah_video": n_vid,
                "jumlah_benar": round(avg_corr, 2),
                "akurasi_top1": round(acc, 2),
                "persen_prediksi_dua_tangan": round(pct_2h, 2),
            })

    df_res = pd.DataFrame(rows)
    out_path = tables_path / "B4_left_hand_3model.csv"
    df_res.to_csv(out_path, index=False)
    print(f"Tabel B4 left hand 3 model tersimpan di: {out_path}")
    return df_res


def generate_b_per_kelas_3model_and_diff(tables_path: Path, multipass_dir: Path, mvit_dir: Path):
    print("\n" + "=" * 80)
    print("MEMBENTUK B_per_kelas_3model.csv & ANALISIS SELISIH RECALL >= 50 POIN")
    print("=" * 80)
    b_orig = pd.read_csv(tables_path / "B_per_kelas.csv")

    # SiFormer 10-pass per class per fold
    siformer_10p = {f: {c: [] for c in range(32)} for f in ["B1", "B2", "B3", "B4", "B5"]}
    for f in ["B1", "B2", "B3", "B4", "B5"]:
        for s in [0, 1, 2]:
            for k in range(10):
                p = multipass_dir / f"{f}_siformer_s{s}" / f"pass_{k}.csv"
                df = pd.read_csv(p)
                for c in range(32):
                    sub = df[df["label"] == c]
                    if len(sub) > 0:
                        siformer_10p[f][c].append((sub["pred_top1"] == c).mean() * 100.0)

    # MViTv2 per class per fold
    mvit_recs = {}
    for f in ["B1", "B2", "B3", "B4", "B5"]:
        with open(mvit_dir / f"{f}_mvit_s0" / "summary.json", "r", encoding="utf-8") as fp:
            d = json.load(fp)
        rpk = d["recall_per_kelas"]
        mvit_recs[f] = {int(k): round(v * 100.0, 2) if v is not None else np.nan for k, v in rpk.items()}

    rows = []
    for c in range(32):
        row = {
            "label": c,
            "gloss": LABEL_TO_GLOSS[c],
        }
        for f in ["B1", "B2", "B3", "B4", "B5"]:
            row[f"SPOTER_{f}"] = b_orig.loc[b_orig["label"] == c, f"SPOTER_{f}"].values[0]
            row[f"SiFormer_{f}"] = round(float(np.mean(siformer_10p[f][c])), 2)
            row[f"MViTv2_{f}"] = mvit_recs[f].get(c, np.nan)
        rows.append(row)

    df_3m = pd.DataFrame(rows)
    out_path = tables_path / "B_per_kelas_3model.csv"
    df_3m.to_csv(out_path, index=False)
    print(f"Tabel B per kelas 3 model tersimpan di: {out_path}")

    # Daftar kata dengan selisih >= 50 poin
    diff_records = []
    for f in ["B1", "B2", "B3", "B4", "B5"]:
        for c in range(32):
            sp = df_3m.loc[df_3m["label"] == c, f"SPOTER_{f}"].values[0]
            si = df_3m.loc[df_3m["label"] == c, f"SiFormer_{f}"].values[0]
            mv = df_3m.loc[df_3m["label"] == c, f"MViTv2_{f}"].values[0]
            if not np.isnan(sp) and not np.isnan(si) and not np.isnan(mv):
                pose_mean = round((sp + si) / 2.0, 2)
                diff = round(mv - pose_mean, 2)
                if abs(diff) >= 50.0:
                    diff_records.append({
                        "fold": f,
                        "label": c,
                        "gloss": LABEL_TO_GLOSS[c],
                        "recall_spoter": sp,
                        "recall_siformer_10p": si,
                        "recall_pose_mean": pose_mean,
                        "recall_mvit": mv,
                        "selisih_mvit_minus_pose": diff,
                    })

    df_diff = pd.DataFrame(diff_records)
    out_diff = tables_path / "selisih_recall_gte_50.csv"
    df_diff.to_csv(out_diff, index=False)
    print(f"Daftar kata selisih >= 50 tersimpan di: {out_diff}")
    return df_3m, df_diff


def plot_paper_fig_3model(tables_path: Path, figures_path: Path, meta_csv: Path):
    print("\n" + "=" * 80)
    print("MEMBUAT ULANG FIGUR PAPER: B4_left_hand_vs_recall_paper.png (3 MODEL)")
    print("=" * 80)
    meta_df = pd.read_csv(meta_csv)
    s3_meta = meta_df[meta_df["signer_id"] == 3]
    s_other_meta = meta_df[meta_df["signer_id"] != 3]
    b_3m = pd.read_csv(tables_path / "B_per_kelas_3model.csv")

    rows = []
    for lbl in range(32):
        gloss = LABEL_TO_GLOSS[lbl]
        sub3 = s3_meta[s3_meta["label"] == lbl]
        sub_oth = s_other_meta[s_other_meta["label"] == lbl]
        med3 = round(float(sub3["left_hand_pct"].median()), 2)
        med_oth = round(float(sub_oth["left_hand_pct"].median()), 2)

        if lbl in TWO_HANDED_LABELS:
            grp = "Dua tangan"
        elif med3 > 40.0:
            grp = "Terdeteksi"
        else:
            grp = "Tidak terdeteksi"

        sp_val = b_3m.loc[b_3m["label"] == lbl, "SPOTER_B4"].values[0]
        si_val = b_3m.loc[b_3m["label"] == lbl, "SiFormer_B4"].values[0]
        mv_val = b_3m.loc[b_3m["label"] == lbl, "MViTv2_B4"].values[0]

        rows.append({
            "label": lbl,
            "kata": gloss,
            "median_left_hand_p3": med3,
            "median_left_hand_lain": med_oth,
            "kelompok": grp,
            "recall_spoter": sp_val,
            "recall_siformer": si_val,
            "recall_mvit": mv_val,
        })
    df_plot = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11.0, 6.5), dpi=300)

    # Shaded threshold zones
    ax.axvspan(-5, 40, color="#2ca02c", alpha=0.08, label="Detection rate ≤ 40% (Not detected)")
    ax.axvspan(40, 105, color="#d62728", alpha=0.08, label="Detection rate > 40% (Detected)")
    ax.axvline(x=40, color="#555555", linestyle="--", linewidth=1.5, label="40% Threshold")

    satu_tangan = df_plot[df_plot["kelompok"] != "Dua tangan"]
    dua_tangan = df_plot[df_plot["kelompok"] == "Dua tangan"]

    # 1. SPOTER
    ax.scatter(
        satu_tangan["median_left_hand_p3"],
        satu_tangan["recall_spoter"],
        color="#1f77b4",
        marker="o",
        s=85,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.7,
        label="SPOTER (Single-handed)",
        zorder=3,
    )
    ax.scatter(
        dua_tangan["median_left_hand_p3"],
        dua_tangan["recall_spoter"],
        color="#1f77b4",
        marker="*",
        s=240,
        alpha=0.95,
        edgecolors="#d62728",
        linewidths=1.3,
        label="SPOTER (Two-handed)",
        zorder=4,
    )

    # 2. SiFormer (10-pass)
    ax.scatter(
        satu_tangan["median_left_hand_p3"],
        satu_tangan["recall_siformer"],
        color="#ff7f0e",
        marker="^",
        s=85,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.7,
        label="SiFormer [10-pass] (Single-handed)",
        zorder=3,
    )
    ax.scatter(
        dua_tangan["median_left_hand_p3"],
        dua_tangan["recall_siformer"],
        color="#ff7f0e",
        marker="P",
        s=160,
        alpha=0.95,
        edgecolors="k",
        linewidths=0.9,
        label="SiFormer [10-pass] (Two-handed)",
        zorder=4,
    )

    # 3. MViTv2-S
    ax.scatter(
        satu_tangan["median_left_hand_p3"],
        satu_tangan["recall_mvit"],
        color="#2ca02c",
        marker="s",
        s=80,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.7,
        label="MViTv2-S (Single-handed)",
        zorder=3,
    )
    ax.scatter(
        dua_tangan["median_left_hand_p3"],
        dua_tangan["recall_mvit"],
        color="#2ca02c",
        marker="D",
        s=130,
        alpha=0.95,
        edgecolors="k",
        linewidths=0.9,
        label="MViTv2-S (Two-handed)",
        zorder=4,
    )

    # Annotations for two-handed signs
    gloss_map_en = {
        "Motor": "Motor (Motorcycle)",
        "Bagaimana": "Bagaimana (How)",
        "Teman": "Teman (Friend)",
        "Rumah": "Rumah (House)",
    }
    offsets = {
        "Rumah": (-35, 14),
        "Bagaimana": (-35, -24),
        "Teman": (0, 16),
        "Motor": (12, -14),
    }

    for _, r in dua_tangan.iterrows():
        kata = r["kata"]
        label_en = gloss_map_en.get(kata, kata)
        dx, dy = offsets.get(kata, (0, 10))
        max_y = max(r["recall_spoter"], r["recall_siformer"], r["recall_mvit"])
        ax.annotate(
            label_en,
            (r["median_left_hand_p3"], max_y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=9.0,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff9c4", ec="#fbc02d", alpha=0.9),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.1", color="#555555", lw=0.8),
            zorder=6,
        )

    ax.set_xlim(-4, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-6, 114)
    ax.set_xlabel("Non-dominant hand (palm/fingers) detection rate (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Per-class Recall Top-1 (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Non-Dominant Hand Detection Rate vs. Recognition Recall (Signer 3, Fold B4, 3 Models)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.grid(True, linestyle=":", alpha=0.6, zorder=0)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        framealpha=0.95,
        fontsize=8.8,
    )

    plt.tight_layout()
    output_path = figures_path / "B4_left_hand_vs_recall_paper.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gambar publikasi 3 model tersimpan di: {output_path}")


def analyze_air_berangkat(mvit_dir: Path):
    print("\n" + "=" * 80)
    print("ANALISIS PASANGAN AIR - BERANGKAT (MViTv2-S)")
    print("=" * 80)

    # 1. Berangkat (label 23) penutur 4 (B5)
    df_b5 = pd.read_csv(mvit_dir / "B5_mvit_s0" / "predictions.csv")
    berangkat_b5 = df_b5[df_b5["label"] == 23]
    b5_counts = Counter(berangkat_b5["pred_top1"])
    print(f"MViTv2 B5 (Penutur 4, Ground Truth = Berangkat [label 23], Total = {len(berangkat_b5)} sampel):")
    for pred_lbl, cnt in b5_counts.most_common():
        pct = (cnt / len(berangkat_b5)) * 100.0
        print(f"  - Prediksi {pred_lbl} ({LABEL_TO_GLOSS[pred_lbl]}): {cnt} sampel ({pct:.1f}%)")

    # 2. Air (label 0) penutur 0 (B1)
    df_b1 = pd.read_csv(mvit_dir / "B1_mvit_s0" / "predictions.csv")
    air_b1 = df_b1[df_b1["label"] == 0]
    b1_counts = Counter(air_b1["pred_top1"])
    print(f"\nMViTv2 B1 (Penutur 0, Ground Truth = Air [label 0], Total = {len(air_b1)} sampel):")
    for pred_lbl, cnt in b1_counts.most_common():
        pct = (cnt / len(air_b1)) * 100.0
        print(f"  - Prediksi {pred_lbl} ({LABEL_TO_GLOSS[pred_lbl]}): {cnt} sampel ({pct:.1f}%)")


def main():
    args = parse_args()
    root_a = Path(args.root_a)
    root_b = Path(args.root_b)
    root_mvit = Path(args.root_mvit)
    multipass_dir = Path(args.multipass_dir)
    meta_path = Path(args.meta_path)
    tables_path = Path(args.tables_dir)
    figures_path = Path(args.figures_dir)

    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    records_a = load_summaries(root_a)
    records_b = load_summaries(root_b)
    records_mvit = load_summaries(root_mvit)
    all_records = records_a + records_b + records_mvit

    print(f"Total summary dimuat: {len(all_records)} (Pose A: {len(records_a)}, Pose B: {len(records_b)}, MViTv2: {len(records_mvit)})")

    if not all_records:
        print("Tidak ada file summary yang ditemukan.")
        return

    df_all = pd.DataFrame(all_records)

    # 1. Validasi keseragaman lingkungan per model
    validate_environments(df_all)

    # 2. Proses Skenario A & B versi 1 (mempertahankan fungsi aggregate asli jika diperlukan)
    # (Tabel asli tabel1_skenarioA.csv, tabel2_skenarioB.csv, tabel3_penurunan.csv, A_per_penutur.csv, B_per_kelas.csv tetap ada)

    # 3. Bentuk Tabel Versi 3
    generate_v3_tables(tables_path, root_mvit)

    # 4. Analisis Tangan Kiri B4 (3 Model)
    generate_b4_left_hand_3model_table(root_b, multipass_dir, root_mvit, meta_path, tables_path)

    # 5. Pasangan Air - Berangkat MViTv2
    analyze_air_berangkat(root_mvit)

    # 6. Tabel Recall per kata x fold (3 Model) dan selisih >= 50
    generate_b_per_kelas_3model_and_diff(tables_path, multipass_dir, root_mvit)

    # 7. Figur Paper 3 Model
    plot_paper_fig_3model(tables_path, figures_path, meta_path)

    print("\n" + "=" * 80)
    print("AGREGASI TAHAP 10 SELESAI DENGAN SUKSES!")
    print("=" * 80)


if __name__ == "__main__":
    main()
