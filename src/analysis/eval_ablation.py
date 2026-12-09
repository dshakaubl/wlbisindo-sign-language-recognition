"""Evaluasi Ablasi Tangan Kiri saat Pengujian (CPU Lokal) dan Analisis Terkait.

Tahap 9b:
1. Uji kewarasan: Memuat best.pt dan mengevaluasi B4_test.csv asli vs predictions.csv produksi.
2. Pembuatan data ablasi data/csv_ablation/{spoter,siformer}/B4_test.csv (42 kolom tangan kiri diisi 0).
3. Evaluasi ablasi pada 6 model (SPOTER & SiFormer seeds 0, 1, 2).
4. Tabel results/tables/B4_ablation_left_hand.csv (top-1 sebelum vs sesudah, uji McNemar per model x seed).
5. Tabel eksploratif results/tables/B4_left_hand_3tingkat_eksploratif.csv (0-5%, >5-40%, >40%).
6. Gambar publikasi results/figures/B4_left_hand_vs_recall_paper.png (English, 300 dpi).
"""

import argparse
import ast
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Pastikan import src/train_pose dapat berjalan
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import train_pose

LABEL_TO_GLOSS: Dict[int, str] = {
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
    parser = argparse.ArgumentParser(description="Evaluasi ablasi tangan kiri penutur 3 (B4)")
    parser.add_argument("--csv_root", type=str, default="data/csv")
    parser.add_argument("--ablation_root", type=str, default="data/csv_ablation")
    parser.add_argument("--prod_b_dir", type=str, default="results/production/B")
    parser.add_argument("--meta_path", type=str, default="data/keypoints/meta.csv")
    parser.add_argument("--tables_dir", type=str, default="results/tables")
    parser.add_argument("--figures_dir", type=str, default="results/figures")
    parser.add_argument("--strict_sanity", action="store_true", help="Hentikan eksekusi jika kesepakatan < 98%")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def get_checkpoint_path(base_dir: Path, run_name: str) -> Path:
    candidates = [
        base_dir / run_name / "best.pt",
        base_dir / "results" / run_name / "best.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Checkpoint best.pt tidak ditemukan untuk {run_name} di {candidates}")


def get_prediction_file(base_dir: Path, run_name: str) -> Path:
    candidates = [
        base_dir / run_name / "predictions.csv",
        base_dir / "results" / run_name / "predictions.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"File predictions.csv tidak ditemukan untuk {run_name} di {candidates}")


def create_ablation_datasets(csv_root: Path, ablation_root: Path) -> List[str]:
    """
    Membuat file B4_test.csv di data/csv_ablation/ dengan 42 kolom tangan kiri bernilai [0.0]*n_frames.
    Mengassert tepat 42 kolom tangan kiri dan memeriksa kolom tubuh tidak tersentuh.
    """
    ablation_root.mkdir(parents=True, exist_ok=True)
    body_cols = [
        "leftShoulder_X", "leftShoulder_Y",
        "leftElbow_X", "leftElbow_Y",
        "leftWrist_X", "leftWrist_Y",
    ]
    cols_to_zero_verified = None

    for model in ["spoter", "siformer"]:
        in_csv = csv_root / model / "B4_test.csv"
        df = pd.read_csv(in_csv)

        cols_to_zero = [c for c in df.columns if c.endswith("_left_X") or c.endswith("_left_Y")]
        assert len(cols_to_zero) == 42, f"Expected 42 left hand columns, got {len(cols_to_zero)}"

        for bc in body_cols:
            assert bc not in cols_to_zero, f"Kolom tubuh {bc} tidak boleh di-nol-kan!"

        cols_to_zero_verified = sorted(cols_to_zero)

        out_model_dir = ablation_root / model
        out_model_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_model_dir / "B4_test.csv"

        if not out_csv.exists() or out_csv.stat().st_size == 0:
            print(f"Membuat dataset ablasi {model} di {out_csv}...")
            for idx in range(len(df)):
                n_frames = len(ast.literal_eval(df["nose_X"].iloc[idx]))
                zero_str = str([0.0] * n_frames)
                for c in cols_to_zero:
                    df.at[idx, c] = zero_str
            df.to_csv(out_csv, index=False)
            print(f"Dataset ablasi {model} selesai disimpan.")

    return cols_to_zero_verified


def mcnemar_exact_test(y_orig: np.ndarray, y_abl: np.ndarray, y_true: np.ndarray) -> Tuple[int, int, int, int, float]:
    """
    Menghitung uji McNemar exact (binomial test) untuk pasangan sampel yang sama sebelum vs sesudah.
    Tabel kontingensi:
      n00: salah sebelum, salah sesudah
      n01: salah sebelum, benar sesudah
      n10: benar sebelum, salah sesudah
      n11: benar sebelum, benar sesudah
    """
    corr_orig = (y_orig == y_true).astype(int)
    corr_abl = (y_abl == y_true).astype(int)

    n00 = int(np.sum((corr_orig == 0) & (corr_abl == 0)))
    n01 = int(np.sum((corr_orig == 0) & (corr_abl == 1)))
    n10 = int(np.sum((corr_orig == 1) & (corr_abl == 0)))
    n11 = int(np.sum((corr_orig == 1) & (corr_abl == 1)))

    b = n10
    c = n01
    total_discordant = b + c

    if total_discordant == 0:
        p_val = 1.0
    else:
        res = stats.binomtest(b, total_discordant, p=0.5)
        p_val = float(res.pvalue)

    return n00, n01, n10, n11, p_val


def run_sanity_and_ablation(
    csv_root: Path,
    ablation_root: Path,
    prod_b_dir: Path,
    meta_path: Path,
    device_str: str = "cpu",
    strict_sanity: bool = False,
):
    device = torch.device(device_str)
    criterion = nn.CrossEntropyLoss()

    meta_df = pd.read_csv(meta_path)
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))

    # SPOTER env setup
    train_pose.setup_spoter_environment()
    import spoter.spoter_model as sm
    from datasets.czech_slr_dataset import CzechSLRDataset as SpoterDataset

    spoter_test_ds = SpoterDataset(str(csv_root / "spoter" / "B4_test.csv"))
    spoter_abl_ds = SpoterDataset(str(ablation_root / "spoter" / "B4_test.csv"))

    # SiFormer env setup
    train_pose.setup_siformer_environment()
    from siformer.model import SiFormer
    from datasets.czech_slr_dataset import CzechSLRDataset as SiformerDataset

    siformer_test_ds = SiformerDataset(str(csv_root / "siformer" / "B4_test.csv"))
    siformer_abl_ds = SiformerDataset(str(ablation_root / "siformer" / "B4_test.csv"))

    sanity_results = []
    ablation_records = {}  # (model, seed) -> dict of arrays

    models = ["spoter", "siformer"]
    seeds = [0, 1, 2]

    print("\n" + "=" * 70)
    print(" 1. UJI KEWARASAN (SANITY CHECK): EVALUASI LOKAL (CPU) vs PRODUKSI")
    print("=" * 70)

    for m in models:
        for s in seeds:
            run_name = f"B4_{m}_s{s}"
            ckpt_path = get_checkpoint_path(prod_b_dir, run_name)
            pred_path = get_prediction_file(prod_b_dir, run_name)
            df_orig_pred = pd.read_csv(pred_path)

            ckpt = torch.load(ckpt_path, map_location=device)

            if m == "spoter":
                model = sm.SPOTER(num_classes=32, hidden_dim=108).to(device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()

                loader_orig = DataLoader(spoter_test_ds, batch_size=1, shuffle=False)
                _, eval_macro, _, _, _, _, y_eval_pred, _, _ = train_pose.eval_spoter(
                    model, loader_orig, criterion, device
                )

                # Ablation eval
                loader_abl = DataLoader(spoter_abl_ds, batch_size=1, shuffle=False)
                _, abl_macro, _, _, _, _, y_abl_pred, _, _ = train_pose.eval_spoter(
                    model, loader_abl, criterion, device
                )

            else:
                model = SiFormer(
                    num_classes=32,
                    num_hid=108,
                    attn_type="prob",
                    num_enc_layers=3,
                    num_dec_layers=2,
                    device=device,
                    IA_encoder=True,
                    IA_decoder=False,
                    patience=1,
                ).to(device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()

                loader_orig = DataLoader(siformer_test_ds, batch_size=24, shuffle=False)
                _, eval_macro, _, _, _, _, y_eval_pred, _, _ = train_pose.eval_siformer(
                    model, loader_orig, criterion, device
                )

                # Ablation eval
                loader_abl = DataLoader(siformer_abl_ds, batch_size=24, shuffle=False)
                _, abl_macro, _, _, _, _, y_abl_pred, _, _ = train_pose.eval_siformer(
                    model, loader_abl, criterion, device
                )

            # Sanity comparison
            y_prod = df_orig_pred["pred_top1"].values
            y_true = df_orig_pred["label"].values
            n_samples = len(y_prod)

            agreement_pct = float(np.mean(y_prod == y_eval_pred) * 100.0)
            orig_macro = float(
                df_orig_pred.groupby("label")
                .apply(lambda g: (g["pred_top1"] == g.name).mean())
                .mean()
                * 100.0
            )
            eval_macro_pct = float(eval_macro * 100.0)
            macro_diff = abs(eval_macro_pct - orig_macro)

            sanity_results.append({
                "model": "SPOTER" if m == "spoter" else "SiFormer",
                "seed": f"s{s}",
                "n_samples": n_samples,
                "n_identik": int(np.sum(y_prod == y_eval_pred)),
                "kesepakatan_pct": round(agreement_pct, 2),
                "orig_macro_top1": round(orig_macro, 4),
                "eval_macro_top1": round(eval_macro_pct, 4),
                "selisih_macro_top1": round(macro_diff, 4),
                "status": "PASS" if agreement_pct >= 98.0 else "FAIL (<98%)",
            })

            print(
                f"{m.upper()} s{s}: Kesepakatan = {agreement_pct:.2f}% ({np.sum(y_prod == y_eval_pred)}/{n_samples}), "
                f"Eval Macro = {eval_macro_pct:.2f}%, Orig Macro = {orig_macro:.2f}%, Diff = {macro_diff:.4f}%"
            )

            # Store for ablation analysis
            ablation_records[(m, s)] = {
                "video_id": df_orig_pred["video_id"].values,
                "label": y_true,
                "pred_orig": y_prod,
                "pred_eval_orig": np.array(y_eval_pred),
                "pred_abl": np.array(y_abl_pred),
                "abl_macro": abl_macro * 100.0,
                "orig_macro": orig_macro,
            }

    df_sanity = pd.DataFrame(sanity_results)
    print("\nRingkasan Uji Kewarasan:")
    print(df_sanity.to_string(index=False))

    # Check strict condition
    if strict_sanity and any(r["kesepakatan_pct"] < 98.0 for r in sanity_results):
        print("\n[PERINGATAN STRICT] Terdapat model dengan kesepakatan < 98%. Menghentikan eksekusi sesuai instruksi.")
        return df_sanity, None

    return df_sanity, ablation_records


def generate_ablation_table(ablation_records: dict, meta_path: Path) -> pd.DataFrame:
    meta_df = pd.read_csv(meta_path)
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))

    def get_kelompok(lbl: int, vid: str) -> str:
        if lbl in TWO_HANDED_LABELS:
            return "Dua tangan"
        pct = s3_meta.get(vid, 0.0)
        if pct > 40.0:
            return "Terdeteksi"
        return "Tidak terdeteksi"

    rows = []
    groups = ["Terdeteksi", "Tidak terdeteksi", "Dua tangan", "Semua data B4"]

    for m_key, m_name in [("spoter", "SPOTER"), ("siformer", "SiFormer")]:
        model_seed_metrics = {g: [] for g in groups}

        for s in [0, 1, 2]:
            rec = ablation_records[(m_key, s)]
            df = pd.DataFrame({
                "video_id": rec["video_id"],
                "label": rec["label"],
                "pred_orig": rec["pred_orig"],
                "pred_abl": rec["pred_abl"],
            })
            df["kelompok"] = df.apply(lambda r: get_kelompok(int(r["label"]), r["video_id"]), axis=1)

            # Hitung per kelompok
            for g in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
                sub = df[df["kelompok"] == g]
                n = len(sub)
                y_true = sub["label"].values
                y_orig = sub["pred_orig"].values
                y_abl = sub["pred_abl"].values

                corr_orig = int(np.sum(y_orig == y_true))
                corr_abl = int(np.sum(y_abl == y_true))
                acc_orig = round((corr_orig / n) * 100.0, 2)
                acc_abl = round((corr_abl / n) * 100.0, 2)
                diff_acc = round(acc_abl - acc_orig, 2)

                n00, n01, n10, n11, p_val = mcnemar_exact_test(y_orig, y_abl, y_true)

                rows.append({
                    "model": m_name,
                    "seed": f"s{s}",
                    "kelompok": g,
                    "jumlah_video": n,
                    "akurasi_sebelum": acc_orig,
                    "akurasi_sesudah": acc_abl,
                    "selisih_akurasi": diff_acc,
                    "mcnemar_b": n10,
                    "mcnemar_c": n01,
                    "mcnemar_p_value": p_val,
                })
                model_seed_metrics[g].append((n, acc_orig, acc_abl, diff_acc, n10, n01, p_val))

            # Keseluruhan B4 (Macro Top-1)
            y_all_true = df["label"].values
            y_all_orig = df["pred_orig"].values
            y_all_abl = df["pred_abl"].values
            n_all = len(df)

            macro_orig = round(rec["orig_macro"], 2)
            macro_abl = round(rec["abl_macro"], 2)
            diff_macro = round(macro_abl - macro_orig, 2)

            n00, n01, n10, n11, p_all = mcnemar_exact_test(y_all_orig, y_all_abl, y_all_true)

            rows.append({
                "model": m_name,
                "seed": f"s{s}",
                "kelompok": "Semua data B4 (Macro)",
                "jumlah_video": n_all,
                "akurasi_sebelum": macro_orig,
                "akurasi_sesudah": macro_abl,
                "selisih_akurasi": diff_macro,
                "mcnemar_b": n10,
                "mcnemar_c": n01,
                "mcnemar_p_value": p_all,
            })
            model_seed_metrics["Semua data B4"].append((n_all, macro_orig, macro_abl, diff_macro, n10, n01, p_all))

        # Rerata seed
        for g in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]:
            stats_list = model_seed_metrics[g]
            n_val = stats_list[0][0]
            avg_orig = round(np.mean([x[1] for x in stats_list]), 2)
            avg_abl = round(np.mean([x[2] for x in stats_list]), 2)
            avg_diff = round(np.mean([x[3] for x in stats_list]), 2)
            avg_b = round(np.mean([x[4] for x in stats_list]), 1)
            avg_c = round(np.mean([x[5] for x in stats_list]), 1)

            rows.append({
                "model": m_name,
                "seed": "rerata",
                "kelompok": g,
                "jumlah_video": n_val,
                "akurasi_sebelum": avg_orig,
                "akurasi_sesudah": avg_abl,
                "selisih_akurasi": avg_diff,
                "mcnemar_b": avg_b,
                "mcnemar_c": avg_c,
                "mcnemar_p_value": "-",
            })

        # Rerata Semua data B4
        stats_all = model_seed_metrics["Semua data B4"]
        n_all_val = stats_all[0][0]
        avg_orig_macro = round(np.mean([x[1] for x in stats_all]), 2)
        avg_abl_macro = round(np.mean([x[2] for x in stats_all]), 2)
        avg_diff_macro = round(np.mean([x[3] for x in stats_all]), 2)
        avg_b_all = round(np.mean([x[4] for x in stats_all]), 1)
        avg_c_all = round(np.mean([x[5] for x in stats_all]), 1)

        rows.append({
            "model": m_name,
            "seed": "rerata",
            "kelompok": "Semua data B4 (Macro)",
            "jumlah_video": n_all_val,
            "akurasi_sebelum": avg_orig_macro,
            "akurasi_sesudah": avg_abl_macro,
            "selisih_akurasi": avg_diff_macro,
            "mcnemar_b": avg_b_all,
            "mcnemar_c": avg_c_all,
            "mcnemar_p_value": "-",
        })

    return pd.DataFrame(rows)


def generate_3tingkat_table(prod_b_dir: Path, meta_path: Path) -> pd.DataFrame:
    meta = pd.read_csv(meta_path)
    s3_meta = meta[meta["signer_id"] == 3]
    s3_map = dict(zip(s3_meta["video_id"], s3_meta["left_hand_pct"]))

    def get_bin(val: float) -> str:
        if val <= 5.0:
            return "0–5%"
        elif val <= 40.0:
            return ">5–40%"
        else:
            return ">40%"

    bins = ["0–5%", ">5–40%", ">40%"]
    rows = []

    for model in ["spoter", "siformer"]:
        m_name = "SPOTER" if model == "spoter" else "SiFormer"
        seed_stats = {b: [] for b in bins}

        for s in [0, 1, 2]:
            pred_file = get_prediction_file(prod_b_dir, f"B4_{model}_s{s}")
            p_df = pd.read_csv(pred_file)
            p_df["pct"] = p_df["video_id"].map(s3_map)
            p_df["bin"] = p_df["pct"].apply(get_bin)
            p_df["is_single"] = ~p_df["label"].isin(TWO_HANDED_LABELS)
            p_df["correct"] = (p_df["label"] == p_df["pred_top1"]).astype(int)

            for b in bins:
                sub = p_df[p_df["is_single"] & (p_df["bin"] == b)]
                n = len(sub)
                n_corr = int(sub["correct"].sum())
                acc = round((n_corr / n) * 100.0, 2) if n > 0 else 0.0

                rows.append({
                    "model": m_name,
                    "seed": f"s{s}",
                    "tingkat_deteksi": b,
                    "label_analisis": "eksploratif, tidak dipra-registrasi",
                    "jumlah_video": n,
                    "jumlah_benar": n_corr,
                    "akurasi_top1": acc,
                })
                seed_stats[b].append((n, n_corr, acc))

        for b in bins:
            n_val = seed_stats[b][0][0]
            avg_corr = round(np.mean([item[1] for item in seed_stats[b]]), 2)
            avg_acc = round(np.mean([item[2] for item in seed_stats[b]]), 2)

            rows.append({
                "model": m_name,
                "seed": "rerata",
                "tingkat_deteksi": b,
                "label_analisis": "eksploratif, tidak dipra-registrasi",
                "jumlah_video": n_val,
                "jumlah_benar": avg_corr,
                "akurasi_top1": avg_acc,
            })

    return pd.DataFrame(rows)


def plot_paper_figure(df_per_kata_path: Path, output_path: Path):
    tables_dir = df_per_kata_path.parent
    b_3m_path = tables_dir / "B_per_kelas_3model.csv"

    df_per_kata = pd.read_csv(df_per_kata_path)

    # Muat data SiFormer 10-pass dan MViTv2 jika tersedia
    if b_3m_path.exists():
        df_3m = pd.read_csv(b_3m_path)
        df_per_kata["recall_siformer_10p"] = df_3m["SiFormer_B4"].values
        df_per_kata["recall_mvit"] = df_3m["MViTv2_B4"].values
    else:
        df_per_kata["recall_siformer_10p"] = df_per_kata["recall_siformer"]
        df_per_kata["recall_mvit"] = None

    fig, ax = plt.subplots(figsize=(11.0, 6.5), dpi=300)

    # Shaded threshold zones
    ax.axvspan(-5, 40, color="#2ca02c", alpha=0.08, label="Detection rate ≤ 40% (Not detected)")
    ax.axvspan(40, 105, color="#d62728", alpha=0.08, label="Detection rate > 40% (Detected)")
    ax.axvline(x=40, color="#555555", linestyle="--", linewidth=1.5, label="40% Threshold")

    satu_tangan = df_per_kata[df_per_kata["kelompok"] != "Dua tangan"]
    dua_tangan = df_per_kata[df_per_kata["kelompok"] == "Dua tangan"]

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
        satu_tangan["recall_siformer_10p"],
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
        dua_tangan["recall_siformer_10p"],
        color="#ff7f0e",
        marker="P",
        s=160,
        alpha=0.95,
        edgecolors="k",
        linewidths=0.9,
        label="SiFormer [10-pass] (Two-handed)",
        zorder=4,
    )

    # 3. MViTv2-S (jika tersedia)
    if df_per_kata["recall_mvit"].notna().any():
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

    # English Gloss labels for 4 two-handed signs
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
        y_vals = [r["recall_spoter"], r["recall_siformer_10p"]]
        if pd.notna(r.get("recall_mvit")):
            y_vals.append(r["recall_mvit"])
        max_y = max(y_vals)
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

    # Legend outside plot area
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        framealpha=0.95,
        fontsize=8.8,
    )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gambar publikasi tersimpan di: {output_path}")


def main():
    args = parse_args()
    csv_root = Path(args.csv_root)
    ablation_root = Path(args.ablation_root)
    prod_b_dir = Path(args.prod_b_dir)
    meta_path = Path(args.meta_path)
    tables_dir = Path(args.tables_dir)
    figures_dir = Path(args.figures_dir)

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pastikan dataset ablasi ada dan tepat 42 kolom tangan kiri di-nol-kan
    cols_zeroed = create_ablation_datasets(csv_root, ablation_root)
    print(f"\nDaftar kolom tangan kiri yang di-nol-kan (total {len(cols_zeroed)} kolom):")
    for i, c in enumerate(cols_zeroed, 1):
        print(f"  {i:2d}. {c}")

    # 2. Uji kewarasan dan evaluasi ablasi
    df_sanity, ablation_records = run_sanity_and_ablation(
        csv_root,
        ablation_root,
        prod_b_dir,
        meta_path,
        device_str=args.device,
        strict_sanity=args.strict_sanity,
    )

    if ablation_records is None:
        print("\nEksekusi dihentikan setelah uji kewarasan karena --strict_sanity aktif.")
        sys.exit(1)

    # 3. Tabel ablasi B4
    df_ablation = generate_ablation_table(ablation_records, meta_path)
    ablation_csv = tables_dir / "B4_ablation_left_hand.csv"
    df_ablation.to_csv(ablation_csv, index=False)
    print(f"\nTabel ablasi tersimpan di: {ablation_csv}")
    print(df_ablation.to_string(index=False))

    # 4. Tabel eksploratif 3 tingkat
    df_3tingkat = generate_3tingkat_table(prod_b_dir, meta_path)
    tingkat_csv = tables_dir / "B4_left_hand_3tingkat_eksploratif.csv"
    df_3tingkat.to_csv(tingkat_csv, index=False)
    print(f"\nTabel eksploratif 3 tingkat tersimpan di: {tingkat_csv}")
    print(df_3tingkat.to_string(index=False))

    # 5. Figur publikasi untuk paper
    per_kata_csv = tables_dir / "B4_per_kata_left_hand.csv"
    paper_fig_path = figures_dir / "B4_left_hand_vs_recall_paper.png"
    plot_paper_figure(per_kata_csv, paper_fig_path)


if __name__ == "__main__":
    main()
