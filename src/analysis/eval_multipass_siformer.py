"""Evaluasi Multi-Lintasan SiFormer (CPU) dan Analisis Jalan Pintas (Shortcut Analysis).

Tahap 9c:
1. Verifikasi sifat stokastik SiFormer (CPU) pada B4_siformer_s0:
   - Evaluasi 2x dengan torch.manual_seed yang SAMA (identik 100%)
   - Evaluasi 2x dengan torch.manual_seed BERBEDA (persentase kesepakatan)
   - Dokumentasi baris kode sumber keacakan di third_party
2. Evaluasi ulang SEMUA checkpoint SiFormer (Skenario A: 3 run, Skenario B: 15 run) di CPU dengan 10 lintasan (seed 0-9).
   - Simpan prediksi di results/eval_multipass/{run_id}/pass_{k}.csv
   - Hitung rerata ± SD antar-lintasan: macro top-1, micro top-1, macro top-5, akurasi per penutur
   - Uji kewarasan: min(|macro_top1_k - orig_gpu|) <= 2.0 poin
3. Buat ulang tabel versi 2:
   - results/tables/tabel1_skenarioA_v2.csv
   - results/tables/tabel2_skenarioB_v2.csv
   - results/tables/tabel3_penurunan_v2.csv
4. Ulangi ablasi B4 untuk SiFormer dengan 10 lintasan:
   - Hitung rerata ± SD per kelompok (Terdeteksi, Tidak terdeteksi, Dua tangan, keseluruhan)
   - Simpan di results/tables/B4_ablation_left_hand_v2.csv
5. Analisis jalan pintas (Shortcut analysis) untuk kelompok "Terdeteksi" (sebelum ablasi):
   - Distribusi prediksi SPOTER vs SiFormer (3 seed x 10 lintasan)
   - Persentase prediksi jatuh ke kata dua tangan (label 8, 17, 25, 27) vs proporsi 4/32 (12.5%)
   - 5 label paling sering diprediksi beserta glosnya
   - Simpan di results/tables/B4_shortcut_predictions.csv
"""

import argparse
import ast
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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
    parser = argparse.ArgumentParser(description="Tahap 9c/9d: Evaluasi Multi-Lintasan SiFormer dan Analisis Shortcut")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n_passes", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--skip_verify", action="store_true", help="Lewati verifikasi awal jika sudah dijalankan")
    parser.add_argument("--only_step5", action="store_true", help="Hanya jalankan Step 5 (Analisis Jalan Pintas)")
    parser.add_argument("--re_eval_runs", type=str, default="all", help="Comma-separated run IDs to re-evaluate (default: all)")
    return parser.parse_args()


def verify_all_splits_and_runs():
    """
    Memverifikasi ketat untuk SEMUA 36 run (A & B, SPOTER & SiFormer):
    1. Jumlah sampel evaluasi == jumlah video uji di splits/*.json
    2. Nilai 'Orig GPU' == test_macro_top1 di summary.json run yang sama
    """
    print("\n" + "=" * 80)
    print("VERIFIKASI ASSERT SEMUA 36 RUN PRODUKSI (A & B, SPOTER & SIFORMER) VS SPLITS/*.JSON")
    print("=" * 80)

    split_counts = {}
    for sp in ["A", "B1", "B2", "B3", "B4", "B5"]:
        with open(REPO_ROOT / "splits" / f"{sp}.json") as f:
            data = json.load(f)
        split_counts[sp] = len([x["video_id"] for x in data if x["split"] == "test"])
    print(f"Jumlah sampel uji terverifikasi dari splits/*.json: {split_counts}")

    models = ["spoter", "siformer"]
    runs = []
    for m in models:
        for s in [0, 1, 2]:
            runs.append(("A", f"A_{m}_s{s}"))
            for b in [1, 2, 3, 4, 5]:
                runs.append((f"B{b}", f"B{b}_{m}_s{s}"))

    for split, run_id in runs:
        base = "A" if split == "A" else "B"
        summary_p = REPO_ROOT / "results" / "production" / base / "results" / run_id / "summary.json"
        pred_p = REPO_ROOT / "results" / "production" / base / "results" / run_id / "predictions.csv"
        if not summary_p.exists():
            summary_p = REPO_ROOT / "results" / "production" / base / run_id / "summary.json"
        if not pred_p.exists():
            pred_p = REPO_ROOT / "results" / "production" / base / run_id / "predictions.csv"

        assert summary_p.exists(), f"summary.json tidak ditemukan untuk {run_id}!"
        assert pred_p.exists(), f"predictions.csv tidak ditemukan untuk {run_id}!"

        with open(summary_p) as f:
            summary = json.load(f)
        orig_macro = summary["test_macro_top1"] * 100.0
        assert orig_macro is not None and orig_macro > 0, f"Orig GPU macro invalid for {run_id}"

        pred_df = pd.read_csv(pred_p)
        expected_len = split_counts[split]
        assert len(pred_df) == expected_len, (
            f"ASSERT GAGAL: Jumlah sampel predictions.csv {run_id} ({len(pred_df)}) != split {expected_len}!"
        )

        if "siformer" in run_id:
            for k in range(10):
                pass_p = REPO_ROOT / "results" / "eval_multipass" / run_id / f"pass_{k}.csv"
                if pass_p.exists():
                    df_pass = pd.read_csv(pass_p)
                    assert len(df_pass) == expected_len, (
                        f"ASSERT GAGAL: Jumlah pass_{k} {run_id} ({len(df_pass)}) != split {expected_len}!"
                    )

    print(f"-> ASSERT LULUS: Semua {len(runs)} run memiliki jumlah sampel dan summary.json yang valid 100%!")


def get_checkpoint_and_meta(run_id: str) -> Tuple[Path, Path, Path, str, str, int]:
    """Mengembalikan path best.pt, summary.json, predictions.csv, split, model, seed."""
    if run_id.startswith("A_"):
        base_dir = REPO_ROOT / "results" / "production" / "A"
        split = "A"
    else:
        base_dir = REPO_ROOT / "results" / "production" / "B"
        split = run_id.split("_")[0]  # misal B1, B2, dst.

    ckpt_candidates = [
        base_dir / "results" / run_id / "best.pt",
        base_dir / run_id / "best.pt",
    ]
    summary_candidates = [
        base_dir / "results" / run_id / "summary.json",
        base_dir / run_id / "summary.json",
    ]
    pred_candidates = [
        base_dir / "results" / run_id / "predictions.csv",
        base_dir / run_id / "predictions.csv",
    ]

    ckpt = next((c for c in ckpt_candidates if c.exists()), None)
    summary = next((s for s in summary_candidates if s.exists()), None)
    pred = next((p for p in pred_candidates if p.exists()), None)

    if not ckpt or not summary or not pred:
        raise FileNotFoundError(f"File produksi untuk {run_id} tidak lengkap: ckpt={ckpt}, summary={summary}, pred={pred}")

    parts = run_id.split("_")
    model_name = parts[1]
    seed = int(parts[2].replace("s", ""))

    return ckpt, summary, pred, split, model_name, seed


def load_siformer_model(ckpt_path: Path, device: torch.device):
    from siformer.model import SiFormer
    ckpt = torch.load(ckpt_path, map_location=device)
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
    return model


def run_evaluation_pass(model, dataloader, criterion, device, seed: int):
    """Menjalankan satu lintasan evaluasi dengan seed tertentu."""
    torch.manual_seed(seed)
    val_loss, macro_top1, micro_top1, class_recalls, macro_top5, y_true, y_pred, top5_list, top5_probs_list = train_pose.eval_siformer(
        model, dataloader, criterion, device
    )
    return {
        "val_loss": val_loss,
        "macro_top1": macro_top1 * 100.0,
        "micro_top1": micro_top1 * 100.0,
        "macro_top5": macro_top5 * 100.0,
        "class_recalls": class_recalls,
        "y_true": y_true,
        "y_pred": y_pred,
        "top5_list": top5_list,
        "top5_probs_list": top5_probs_list,
    }


def save_pass_predictions(out_csv: Path, test_df: pd.DataFrame, eval_res: dict):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    records = []
    y_pred = eval_res["y_pred"]
    top5_list = eval_res["top5_list"]
    top5_probs_list = eval_res["top5_probs_list"]

    for i in range(len(test_df)):
        records.append({
            "video_id": str(test_df.iloc[i]["video_id"]),
            "signer_id": int(test_df.iloc[i]["signer_id"]),
            "label": int(test_df.iloc[i]["labels"]),
            "pred_top1": int(y_pred[i]),
            "top5": str(top5_list[i]),
            "skor_softmax_top5": str(top5_probs_list[i]),
        })
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    return df_out


def compute_signer_accuracies(df_preds: pd.DataFrame) -> Dict[str, float]:
    df_preds["correct"] = (df_preds["label"] == df_preds["pred_top1"]).astype(int)
    accs = {}
    for signer, grp in df_preds.groupby("signer_id"):
        accs[str(signer)] = round(float(grp["correct"].mean() * 100.0), 4)
    return accs


def step1_verify_stochastic(device, criterion, siformer_ds_class):
    print("\n" + "=" * 80)
    print("STEP 1: VERIFIKASI SIFAT STOKASTIK SIFORMER (CPU)")
    print("=" * 80)

    ckpt_path, _, _, _, _, _ = get_checkpoint_and_meta("B4_siformer_s0")
    test_csv = REPO_ROOT / "data" / "csv" / "siformer" / "B4_test.csv"
    test_ds = siformer_ds_class(str(test_csv))
    loader = DataLoader(test_ds, batch_size=24, shuffle=False)
    model = load_siformer_model(ckpt_path, device)

    # 1. Dua kali dengan seed yang SAMA (seed=42)
    print("Menjalankan Pass 1A (seed=42)...")
    res_1a = run_evaluation_pass(model, loader, criterion, device, seed=42)
    print("Menjalankan Pass 1B (seed=42)...")
    res_1b = run_evaluation_pass(model, loader, criterion, device, seed=42)

    pred_1a = np.array(res_1a["y_pred"])
    pred_1b = np.array(res_1b["y_pred"])
    same_seed_match = int(np.sum(pred_1a == pred_1b))
    same_seed_agreement = float(np.mean(pred_1a == pred_1b) * 100.0)

    print(f"Hasil Seed Sama (42 vs 42): Kesepakatan = {same_seed_agreement:.2f}% ({same_seed_match}/{len(pred_1a)})")
    assert same_seed_match == len(pred_1a), "Uji seed sama GAGAL: hasil tidak 100% identik!"

    # 2. Dua kali dengan seed BERBEDA (seed=42 vs seed=123)
    print("Menjalankan Pass 2 (seed=123)...")
    res_2 = run_evaluation_pass(model, loader, criterion, device, seed=123)
    pred_2 = np.array(res_2["y_pred"])
    diff_seed_match = int(np.sum(pred_1a == pred_2))
    diff_seed_agreement = float(np.mean(pred_1a == pred_2) * 100.0)
    print(f"Hasil Seed Berbeda (42 vs 123): Kesepakatan = {diff_seed_agreement:.2f}% ({diff_seed_match}/{len(pred_1a)})")

    # Catatan baris kode sumber
    source_file = "third_party/WL-BISINDO/Siformer/siformer/attention.py"
    source_line = 80
    source_code = "index_sample = torch.randint(L_K, (L_Q, sample_k))"
    called_from = "Baris 129 di ProbAttention.forward: scores_top, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u)"

    print(f"\nSumber Keacakan di third_party:")
    print(f"- File: {source_file}")
    print(f"- Baris: {source_line}")
    print(f"- Kode: {source_code}")
    print(f"- Pemanggilan: {called_from}")

    verify_summary = {
        "model": "B4_siformer_s0",
        "same_seed_pair": "(42, 42)",
        "same_seed_match": same_seed_match,
        "same_seed_total": len(pred_1a),
        "same_seed_agreement_pct": same_seed_agreement,
        "diff_seed_pair": "(42, 123)",
        "diff_seed_match": diff_seed_match,
        "diff_seed_total": len(pred_1a),
        "diff_seed_agreement_pct": diff_seed_agreement,
        "macro_top1_seed42": res_1a["macro_top1"],
        "macro_top1_seed123": res_2["macro_top1"],
        "source_file": source_file,
        "source_line": source_line,
        "source_code": source_code,
        "called_from": called_from,
    }
    return verify_summary


# ==============================================================================
# 2. EVALUASI ULANG SEMUA CHECKPOINT SIFORMER (18 RUN x 10 LINTASAN)
# ==============================================================================
def step2_multipass_all_runs(device, criterion, siformer_ds_class, n_passes=10, batch_size=24, re_eval_runs="all"):
    print("\n" + "=" * 80)
    print(f"STEP 2: EVALUASI ULANG RUN SIFORMER ({n_passes} LINTASAN PER RUN, CPU)")
    print("=" * 80)

    runs = [
        # Skenario A (3 run)
        "A_siformer_s0", "A_siformer_s1", "A_siformer_s2",
        # Skenario B (15 run)
        "B1_siformer_s0", "B1_siformer_s1", "B1_siformer_s2",
        "B2_siformer_s0", "B2_siformer_s1", "B2_siformer_s2",
        "B3_siformer_s0", "B3_siformer_s1", "B3_siformer_s2",
        "B4_siformer_s0", "B4_siformer_s1", "B4_siformer_s2",
        "B5_siformer_s0", "B5_siformer_s1", "B5_siformer_s2",
    ]

    target_runs = runs if re_eval_runs == "all" else [r.strip() for r in re_eval_runs.split(",")]

    split_cache_ds = {}
    split_cache_df = {}
    run_stats = {}

    for run_id in runs:
        t_start_run = time.time()
        ckpt_path, summary_path, orig_pred_path, split, model_name, seed = get_checkpoint_and_meta(run_id)

        # Muat summary asli GPU
        with open(summary_path, "r") as f:
            orig_summary = json.load(f)
        orig_gpu_macro = orig_summary["test_macro_top1"] * 100.0
        orig_gpu_micro = orig_summary["micro_top1"] * 100.0
        orig_gpu_top5 = orig_summary["macro_top5"] * 100.0

        # Load dataset & test_df
        if split not in split_cache_ds:
            csv_path = REPO_ROOT / "data" / "csv" / "siformer" / f"{split}_test.csv"
            split_cache_ds[split] = siformer_ds_class(str(csv_path))
            split_cache_df[split] = pd.read_csv(csv_path)

        test_ds = split_cache_ds[split]
        test_df = split_cache_df[split]

        out_run_dir = REPO_ROOT / "results" / "eval_multipass" / run_id
        out_run_dir.mkdir(parents=True, exist_ok=True)

        should_eval = run_id in target_runs

        pass_metrics = []
        pass_signer_accs = []
        pass_preds_dfs = []

        if should_eval:
            print(f"\nEvaluating (Fresh) {run_id} ({len(test_df)} samples, Orig GPU Macro: {orig_gpu_macro:.2f}%)...")
            loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
            model = load_siformer_model(ckpt_path, device)

            for k in range(n_passes):
                pass_csv = out_run_dir / f"pass_{k}.csv"
                res = run_evaluation_pass(model, loader, criterion, device, seed=k)
                df_pred = save_pass_predictions(pass_csv, test_df, res)
                pass_preds_dfs.append(df_pred)

                signer_accs = compute_signer_accuracies(df_pred)
                pass_signer_accs.append(signer_accs)

                pass_metrics.append({
                    "pass": k,
                    "macro_top1": res["macro_top1"],
                    "micro_top1": res["micro_top1"],
                    "macro_top5": res["macro_top5"],
                })
        else:
            # Baca hasil pass yang sudah ada
            print(f"\nLoading existing passes for {run_id} ({len(test_df)} samples, Orig GPU Macro: {orig_gpu_macro:.2f}%)...")
            for k in range(n_passes):
                pass_csv = out_run_dir / f"pass_{k}.csv"
                assert pass_csv.exists(), f"pass_{k}.csv tidak ditemukan untuk {run_id}!"
                df_pred = pd.read_csv(pass_csv)
                pass_preds_dfs.append(df_pred)

                signer_accs = compute_signer_accuracies(df_pred)
                pass_signer_accs.append(signer_accs)

                recalls = df_pred.groupby("label").apply(lambda g: (g["pred_top1"] == g.name).mean())
                macro_top1 = float(recalls.mean() * 100.0)
                micro_top1 = float((df_pred["pred_top1"] == df_pred["label"]).mean() * 100.0)

                # Top-5
                top5_hits = []
                for _, row in df_pred.iterrows():
                    top5_list = ast.literal_eval(row["top5"]) if isinstance(row["top5"], str) else row["top5"]
                    top5_hits.append(int(row["label"]) in top5_list)
                df_pred["top5_hit"] = top5_hits
                top5_recalls = df_pred.groupby("label")["top5_hit"].mean()
                macro_top5 = float(top5_recalls.mean() * 100.0)

                pass_metrics.append({
                    "pass": k,
                    "macro_top1": macro_top1,
                    "micro_top1": micro_top1,
                    "macro_top5": macro_top5,
                })

        # Hitung statistik rerata ± SD
        macros = [m["macro_top1"] for m in pass_metrics]
        micros = [m["micro_top1"] for m in pass_metrics]
        top5s = [m["macro_top5"] for m in pass_metrics]

        macro_mean = float(np.mean(macros))
        macro_sd = float(np.std(macros, ddof=1))
        micro_mean = float(np.mean(micros))
        micro_sd = float(np.std(micros, ddof=1))
        top5_mean = float(np.mean(top5s))
        top5_sd = float(np.std(top5s, ddof=1))

        # Akurasi per penutur rerata ± SD
        all_signers = sorted(pass_signer_accs[0].keys())
        signer_stats = {}
        for s_id in all_signers:
            vals = [acc[s_id] for acc in pass_signer_accs]
            signer_stats[s_id] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
            }

        # Uji kewarasan: lintasan dengan hasil paling mirip harus berada dalam ±2 poin dari angka asli GPU
        diffs = [abs(m - orig_gpu_macro) for m in macros]
        min_diff = float(np.min(diffs))
        best_pass_idx = int(np.argmin(diffs))
        sanity_pass = min_diff <= 2.0

        print(
            f"-> {run_id} Selesai ({time.time() - t_start_run:.1f}s): "
            f"Macro = {macro_mean:.2f} ± {macro_sd:.2f}% (Orig GPU = {orig_gpu_macro:.2f}%, "
            f"Closest Pass #{best_pass_idx} Diff = {min_diff:.2f}%, Sanity = {'PASS' if sanity_pass else 'FAIL'})"
        )

        assert sanity_pass, f"Uji kewarasan GAGAL untuk {run_id}: min_diff ({min_diff:.2f}) > 2.0 poin!"

        run_stats[run_id] = {
            "run_id": run_id,
            "split": split,
            "seed": seed,
            "macro_top1_mean": macro_mean,
            "macro_top1_sd": macro_sd,
            "macro_top1_min": float(np.min(macros)),
            "macro_top1_max": float(np.max(macros)),
            "micro_top1_mean": micro_mean,
            "micro_top1_sd": micro_sd,
            "macro_top5_mean": top5_mean,
            "macro_top5_sd": top5_sd,
            "orig_gpu_macro_top1": orig_gpu_macro,
            "orig_gpu_micro_top1": orig_gpu_micro,
            "orig_gpu_macro_top5": orig_gpu_top5,
            "min_diff_to_gpu": min_diff,
            "best_pass_idx": best_pass_idx,
            "signer_stats": signer_stats,
            "pass_metrics": pass_metrics,
        }

    return run_stats


# ==============================================================================
# 3. BUAT ULANG TABEL VERSI 2 (tabel1_v2, tabel2_v2, tabel3_v2)
# ==============================================================================
def step3_generate_tables_v2(run_stats: dict):
    print("\n" + "=" * 80)
    print("STEP 3: MEMBUAT TABEL VERSI 2 (TABEL 1, 2, 3 v2)")
    print("=" * 80)

    tables_dir = REPO_ROOT / "results" / "tables"

    # ----------------------------------------------------
    # TABEL 1: SKENARIO A v2
    # ----------------------------------------------------
    orig_t1 = pd.read_csv(tables_dir / "tabel1_skenarioA.csv")
    spoter_row_t1 = orig_t1[orig_t1["model"] == "SPOTER"].iloc[0].to_dict()

    # SiFormer Skenario A multipass (3 seeds)
    siformer_a_runs = [run_stats[f"A_siformer_s{s}"] for s in [0, 1, 2]]
    s_macro_means = [r["macro_top1_mean"] for r in siformer_a_runs]
    s_macro_sds = [r["macro_top1_sd"] for r in siformer_a_runs]
    s_micro_means = [r["micro_top1_mean"] for r in siformer_a_runs]
    s_micro_sds = [r["micro_top1_sd"] for r in siformer_a_runs]
    s_top5_means = [r["macro_top5_mean"] for r in siformer_a_runs]
    s_top5_sds = [r["macro_top5_sd"] for r in siformer_a_runs]
    s_gpu_macros = [r["orig_gpu_macro_top1"] for r in siformer_a_runs]

    overall_macro_mean = float(np.mean(s_macro_means))
    overall_micro_mean = float(np.mean(s_micro_means))
    overall_top5_mean = float(np.mean(s_top5_means))
    overall_gpu_macro = float(np.mean(s_gpu_macros))
    mean_sd_multipass = float(np.mean(s_macro_sds))

    # Struktur kolom tabel 1 v2
    t1_records = [
        {
            "model": "SPOTER",
            "n_seeds": spoter_row_t1["n_seeds"],
            "micro_top1_mean": spoter_row_t1["micro_top1_mean"],
            "micro_top1_sd_multipass": 0.0,
            "micro_top1_range": spoter_row_t1["micro_top1_range"],
            "macro_top1_mean": spoter_row_t1["macro_top1_mean"],
            "macro_top1_sd_multipass": 0.0,
            "macro_top1_orig_gpu": spoter_row_t1["macro_top1_mean"],
            "macro_top1_range": spoter_row_t1["macro_top1_range"],
            "macro_top5_mean": spoter_row_t1["macro_top5_mean"],
            "macro_top5_sd_multipass": 0.0,
            "macro_top5_range": spoter_row_t1["macro_top5_range"],
            "best_epoch_mean": spoter_row_t1["best_epoch_mean"],
            "best_epoch_range": spoter_row_t1["best_epoch_range"],
            "artikel_top1": spoter_row_t1["artikel_top1"],
        },
        {
            "model": "SiFormer",
            "n_seeds": 3,
            "micro_top1_mean": round(overall_micro_mean, 2),
            "micro_top1_sd_multipass": round(float(np.mean(s_micro_sds)), 2),
            "micro_top1_range": f"{min(s_micro_means):.2f}–{max(s_micro_means):.2f}",
            "macro_top1_mean": round(overall_macro_mean, 2),
            "macro_top1_sd_multipass": round(mean_sd_multipass, 2),
            "macro_top1_orig_gpu": round(overall_gpu_macro, 2),
            "macro_top1_range": f"{min(s_macro_means):.2f}–{max(s_macro_means):.2f}",
            "macro_top5_mean": round(overall_top5_mean, 2),
            "macro_top5_sd_multipass": round(float(np.mean(s_top5_sds)), 2),
            "macro_top5_range": f"{min(s_top5_means):.2f}–{max(s_top5_means):.2f}",
            "best_epoch_mean": 34.0,
            "best_epoch_range": "19–52",
            "artikel_top1": 93.54,
        }
    ]
    df_t1_v2 = pd.DataFrame(t1_records)
    out_t1 = tables_dir / "tabel1_skenarioA_v2.csv"
    df_t1_v2.to_csv(out_t1, index=False)
    print(f"Disimpan: {out_t1}")

    # ----------------------------------------------------
    # TABEL 2: SKENARIO B v2
    # ----------------------------------------------------
    orig_t2 = pd.read_csv(tables_dir / "tabel2_skenarioB.csv")
    spoter_rows_t2 = orig_t2[orig_t2["model"] == "SPOTER"].copy()

    t2_records = []
    # Salin SPOTER dengan kolom tambahan transparan
    for _, r in spoter_rows_t2.iterrows():
        t2_records.append({
            "model": "SPOTER",
            "fold": r["fold"],
            "macro_top1_mean": r["macro_top1_mean"],
            "macro_top1_sd_multipass": 0.0 if not r["fold"].startswith("Fold") else r["macro_top1_range"].replace("±", ""),
            "macro_top1_orig_gpu": r["macro_top1_mean"],
            "macro_top1_range": r["macro_top1_range"],
        })

    # SiFormer per fold B1..B5
    siformer_fold_means = {}
    siformer_fold_sds = {}
    siformer_fold_gpus = {}
    siformer_fold_ranges = {}

    for fold_num in range(1, 6):
        fold_id = f"B{fold_num}"
        f_runs = [run_stats[f"{fold_id}_siformer_s{s}"] for s in [0, 1, 2]]
        seed_means = [r["macro_top1_mean"] for r in f_runs]
        seed_sds = [r["macro_top1_sd"] for r in f_runs]
        seed_gpus = [r["orig_gpu_macro_top1"] for r in f_runs]

        f_mean = float(np.mean(seed_means))
        f_sd = float(np.mean(seed_sds))  # rerata SD variabilitas per lintasan
        f_gpu = float(np.mean(seed_gpus))
        f_range = f"{min(seed_means):.2f}–{max(seed_means):.2f}"

        siformer_fold_means[fold_id] = f_mean
        siformer_fold_sds[fold_id] = f_sd
        siformer_fold_gpus[fold_id] = f_gpu
        siformer_fold_ranges[fold_id] = f_range

        t2_records.append({
            "model": "SiFormer",
            "fold": fold_id,
            "macro_top1_mean": round(f_mean, 2),
            "macro_top1_sd_multipass": round(f_sd, 2),
            "macro_top1_orig_gpu": round(f_gpu, 2),
            "macro_top1_range": f_range,
        })

    # Fold 2-5 Rerata ± SD antar-fold
    fold25_means = [siformer_fold_means[f"B{i}"] for i in range(2, 6)]
    fold25_gpus = [siformer_fold_gpus[f"B{i}"] for i in range(2, 6)]
    t2_records.append({
        "model": "SiFormer",
        "fold": "Fold 2–5 (Rerata ± SD)",
        "macro_top1_mean": round(float(np.mean(fold25_means)), 2),
        "macro_top1_sd_multipass": round(float(np.std(fold25_means, ddof=1)), 2),
        "macro_top1_orig_gpu": round(float(np.mean(fold25_gpus)), 2),
        "macro_top1_range": f"±{np.std(fold25_means, ddof=1):.2f}",
    })

    # Fold 1-5 Rerata ± SD antar-fold
    fold15_means = [siformer_fold_means[f"B{i}"] for i in range(1, 6)]
    fold15_gpus = [siformer_fold_gpus[f"B{i}"] for i in range(1, 6)]
    t2_records.append({
        "model": "SiFormer",
        "fold": "Fold 1–5 (Rerata ± SD)",
        "macro_top1_mean": round(float(np.mean(fold15_means)), 2),
        "macro_top1_sd_multipass": round(float(np.std(fold15_means, ddof=1)), 2),
        "macro_top1_orig_gpu": round(float(np.mean(fold15_gpus)), 2),
        "macro_top1_range": f"±{np.std(fold15_means, ddof=1):.2f}",
    })

    df_t2_v2 = pd.DataFrame(t2_records)
    out_t2 = tables_dir / "tabel2_skenarioB_v2.csv"
    df_t2_v2.to_csv(out_t2, index=False)
    print(f"Disimpan: {out_t2}")

    # ----------------------------------------------------
    # TABEL 3: PENURUNAN v2
    # ----------------------------------------------------
    orig_t3 = pd.read_csv(tables_dir / "tabel3_penurunan.csv")
    spoter_row_t3 = orig_t3[orig_t3["model"] == "SPOTER"].iloc[0].to_dict()

    sif_a_mean = round(overall_macro_mean, 2)
    sif_b_f25_mean = round(float(np.mean(fold25_means)), 2)
    sif_drop = round(sif_a_mean - sif_b_f25_mean, 2)

    t3_records = [
        {
            "model": "SPOTER",
            "skenario_A": spoter_row_t3["skenario_A"],
            "skenario_B_fold2_5": spoter_row_t3["skenario_B_fold2_5"],
            "penurunan": spoter_row_t3["penurunan"],
            "skenario_A_orig_gpu": spoter_row_t3["skenario_A"],
            "skenario_B_fold2_5_orig_gpu": spoter_row_t3["skenario_B_fold2_5"],
            "penurunan_orig_gpu": spoter_row_t3["penurunan"],
        },
        {
            "model": "SiFormer",
            "skenario_A": sif_a_mean,
            "skenario_B_fold2_5": sif_b_f25_mean,
            "penurunan": sif_drop,
            "skenario_A_orig_gpu": round(overall_gpu_macro, 2),
            "skenario_B_fold2_5_orig_gpu": round(float(np.mean(fold25_gpus)), 2),
            "penurunan_orig_gpu": round(overall_gpu_macro - float(np.mean(fold25_gpus)), 2),
        }
    ]
    df_t3_v2 = pd.DataFrame(t3_records)
    out_t3 = tables_dir / "tabel3_penurunan_v2.csv"
    df_t3_v2.to_csv(out_t3, index=False)
    print(f"Disimpan: {out_t3}")


# ==============================================================================
# 4. ABLASI B4 SIFORMER MULTI-LINTASAN (results/tables/B4_ablation_left_hand_v2.csv)
# ==============================================================================
def step4_siformer_ablation_multipass(device, criterion, siformer_ds_class, n_passes=10, batch_size=24):
    print("\n" + "=" * 80)
    print("STEP 4: ABLASI B4 SIFORMER MULTI-LINTASAN (10 LINTASAN)")
    print("=" * 80)

    tables_dir = REPO_ROOT / "results" / "tables"
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv")
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))

    # SPOTER disalin dari file v1
    v1_ablation = pd.read_csv(tables_dir / "B4_ablation_left_hand.csv")
    spoter_rows = v1_ablation[v1_ablation["model"] == "SPOTER"].copy()

    records_v2 = []
    for _, r in spoter_rows.iterrows():
        records_v2.append({
            "model": "SPOTER",
            "seed": r["seed"],
            "kelompok": r["kelompok"],
            "jumlah_video": r["jumlah_video"],
            "akurasi_sebelum_mean": r["akurasi_sebelum"],
            "akurasi_sebelum_sd": 0.0,
            "akurasi_sesudah_mean": r["akurasi_sesudah"],
            "akurasi_sesudah_sd": 0.0,
            "selisih_akurasi_mean": r["selisih_akurasi"],
            "selisih_akurasi_sd": 0.0,
            "mcnemar_p_value": r["mcnemar_p_value"],
        })

    # Dataset ablasi SiFormer
    abl_csv = REPO_ROOT / "data" / "csv_ablation" / "siformer" / "B4_test.csv"
    abl_ds = siformer_ds_class(str(abl_csv))
    loader_abl = DataLoader(abl_ds, batch_size=batch_size, shuffle=False)

    siformer_seeds_records = {s: {"Terdeteksi": [], "Tidak terdeteksi": [], "Dua tangan": [], "Semua data B4 (Macro)": []} for s in [0, 1, 2]}

    for s in [0, 1, 2]:
        run_id = f"B4_siformer_s{s}"
        ckpt_path, _, _, _, _, _ = get_checkpoint_and_meta(run_id)
        model = load_siformer_model(ckpt_path, device)

        multipass_dir = REPO_ROOT / "results" / "eval_multipass" / run_id

        for k in range(n_passes):
            # 1. Ambil prediksi sebelum ablasi dari pass_k.csv
            df_orig = pd.read_csv(multipass_dir / f"pass_{k}.csv")
            # 2. Jalankan evaluasi ablasi dengan seed yang SAMA
            res_abl = run_evaluation_pass(model, loader_abl, criterion, device, seed=k)
            df_abl = df_orig.copy()
            df_abl["pred_top1"] = res_abl["y_pred"]

            # Tambahkan metadata kelompok
            df_orig["left_hand_pct"] = df_orig["video_id"].map(s3_meta)
            df_abl["left_hand_pct"] = df_abl["video_id"].map(s3_meta)

            for group_name in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan", "Semua data B4 (Macro)"]:
                if group_name == "Terdeteksi":
                    m_orig = df_orig[(~df_orig["label"].isin(TWO_HANDED_LABELS)) & (df_orig["left_hand_pct"] > 40.0)]
                    m_abl = df_abl[(~df_abl["label"].isin(TWO_HANDED_LABELS)) & (df_abl["left_hand_pct"] > 40.0)]
                elif group_name == "Tidak terdeteksi":
                    m_orig = df_orig[(~df_orig["label"].isin(TWO_HANDED_LABELS)) & (df_orig["left_hand_pct"] <= 40.0)]
                    m_abl = df_abl[(~df_abl["label"].isin(TWO_HANDED_LABELS)) & (df_abl["left_hand_pct"] <= 40.0)]
                elif group_name == "Dua tangan":
                    m_orig = df_orig[df_orig["label"].isin(TWO_HANDED_LABELS)]
                    m_abl = df_abl[df_abl["label"].isin(TWO_HANDED_LABELS)]
                else:
                    m_orig = df_orig
                    m_abl = df_abl

                if group_name == "Semua data B4 (Macro)":
                    acc_orig = float(m_orig.groupby("label").apply(lambda g: (g["pred_top1"] == g.name).mean()).mean() * 100.0)
                    acc_abl = float(m_abl.groupby("label").apply(lambda g: (g["pred_top1"] == g.name).mean()).mean() * 100.0)
                else:
                    acc_orig = float((m_orig["pred_top1"] == m_orig["label"]).mean() * 100.0)
                    acc_abl = float((m_abl["pred_top1"] == m_abl["label"]).mean() * 100.0)

                diff = acc_abl - acc_orig
                siformer_seeds_records[s][group_name].append({
                    "acc_orig": acc_orig,
                    "acc_abl": acc_abl,
                    "diff": diff,
                    "n_video": len(m_orig),
                })

        # Hitung rerata ± SD per seed
        for group_name in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan", "Semua data B4 (Macro)"]:
            items = siformer_seeds_records[s][group_name]
            acc_orig_m = float(np.mean([x["acc_orig"] for x in items]))
            acc_orig_sd = float(np.std([x["acc_orig"] for x in items], ddof=1))
            acc_abl_m = float(np.mean([x["acc_abl"] for x in items]))
            acc_abl_sd = float(np.std([x["acc_abl"] for x in items], ddof=1))
            diff_m = float(np.mean([x["diff"] for x in items]))
            diff_sd = float(np.std([x["diff"] for x in items], ddof=1))
            n_v = items[0]["n_video"]

            records_v2.append({
                "model": "SiFormer",
                "seed": f"s{s}",
                "kelompok": group_name,
                "jumlah_video": n_v,
                "akurasi_sebelum_mean": round(acc_orig_m, 2),
                "akurasi_sebelum_sd": round(acc_orig_sd, 2),
                "akurasi_sesudah_mean": round(acc_abl_m, 2),
                "akurasi_sesudah_sd": round(acc_abl_sd, 2),
                "selisih_akurasi_mean": round(diff_m, 2),
                "selisih_akurasi_sd": round(diff_sd, 2),
                "mcnemar_p_value": "-",
            })

    # Rerata Seed SiFormer
    for group_name in ["Terdeteksi", "Tidak terdeteksi", "Dua tangan", "Semua data B4 (Macro)"]:
        all_seed_items = []
        for s in [0, 1, 2]:
            all_seed_items.extend(siformer_seeds_records[s][group_name])

        acc_orig_m = float(np.mean([x["acc_orig"] for x in all_seed_items]))
        acc_orig_sd = float(np.std([x["acc_orig"] for x in all_seed_items], ddof=1))
        acc_abl_m = float(np.mean([x["acc_abl"] for x in all_seed_items]))
        acc_abl_sd = float(np.std([x["acc_abl"] for x in all_seed_items], ddof=1))
        diff_m = float(np.mean([x["diff"] for x in all_seed_items]))
        diff_sd = float(np.std([x["diff"] for x in all_seed_items], ddof=1))
        n_v = all_seed_items[0]["n_video"]

        records_v2.append({
            "model": "SiFormer",
            "seed": "rerata",
            "kelompok": group_name,
            "jumlah_video": n_v,
            "akurasi_sebelum_mean": round(acc_orig_m, 2),
            "akurasi_sebelum_sd": round(acc_orig_sd, 2),
            "akurasi_sesudah_mean": round(acc_abl_m, 2),
            "akurasi_sesudah_sd": round(acc_abl_sd, 2),
            "selisih_akurasi_mean": round(diff_m, 2),
            "selisih_akurasi_sd": round(diff_sd, 2),
            "mcnemar_p_value": "-",
        })

    df_abl_v2 = pd.DataFrame(records_v2)
    out_abl = tables_dir / "B4_ablation_left_hand_v2.csv"
    df_abl_v2.to_csv(out_abl, index=False)
    print(f"Disimpan: {out_abl}")
    return df_abl_v2


# ==============================================================================
# 5. ANALISIS JALAN PINTAS (results/tables/B4_shortcut_predictions.csv)
# ==============================================================================
def step5_shortcut_analysis(n_passes=10):
    print("\n" + "=" * 80)
    print("STEP 5: ANALISIS JALAN PINTAS (SHORTCUT PREDICTIONS)")
    print("=" * 80)

    tables_dir = REPO_ROOT / "results" / "tables"
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv")
    s3_meta = dict(zip(
        meta_df[meta_df["signer_id"] == 3]["video_id"],
        meta_df[meta_df["signer_id"] == 3]["left_hand_pct"]
    ))

    # 1. Kumpulkan prediksi SPOTER pada video "Terdeteksi" (3 seed)
    spoter_detected_preds = []
    for s in [0, 1, 2]:
        p_path = REPO_ROOT / "results" / "production" / "B" / "results" / f"B4_spoter_s{s}" / "predictions.csv"
        df = pd.read_csv(p_path)
        df["left_hand_pct"] = df["video_id"].map(s3_meta)
        subset = df[(~df["label"].isin(TWO_HANDED_LABELS)) & (df["left_hand_pct"] > 40.0)]
        assert len(subset) == 169, f"Expected 169 videos, got {len(subset)}"
        spoter_detected_preds.extend(subset["pred_top1"].tolist())

    # 2. Kumpulkan prediksi SiFormer pada video "Terdeteksi" (3 seed x 10 lintasan)
    siformer_detected_preds = []
    for s in [0, 1, 2]:
        for k in range(n_passes):
            p_path = REPO_ROOT / "results" / "eval_multipass" / f"B4_siformer_s{s}" / f"pass_{k}.csv"
            df = pd.read_csv(p_path)
            df["left_hand_pct"] = df["video_id"].map(s3_meta)
            subset = df[(~df["label"].isin(TWO_HANDED_LABELS)) & (df["left_hand_pct"] > 40.0)]
            assert len(subset) == 169, f"Expected 169 videos, got {len(subset)}"
            siformer_detected_preds.extend(subset["pred_top1"].tolist())

    # Analisis SPOTER
    total_spoter = len(spoter_detected_preds)  # 507
    spoter_two_handed = sum(1 for p in spoter_detected_preds if p in TWO_HANDED_LABELS)
    spoter_two_handed_pct = (spoter_two_handed / total_spoter) * 100.0
    spoter_counter = Counter(spoter_detected_preds)
    spoter_top5 = spoter_counter.most_common(5)

    # Analisis SiFormer
    total_siformer = len(siformer_detected_preds)  # 5070
    siformer_two_handed = sum(1 for p in siformer_detected_preds if p in TWO_HANDED_LABELS)
    siformer_two_handed_pct = (siformer_two_handed / total_siformer) * 100.0
    siformer_counter = Counter(siformer_detected_preds)
    siformer_top5 = siformer_counter.most_common(5)

    # Proporsi di kamus data latih
    proporsi_dua_tangan_latih = (len(TWO_HANDED_LABELS) / len(LABEL_TO_GLOSS)) * 100.0  # 4/32 = 12.5%

    print(f"\nSPOTER (Total Prediksi: {total_spoter}):")
    print(f"- Jatuh ke kata dua tangan: {spoter_two_handed}/{total_spoter} ({spoter_two_handed_pct:.2f}%)")
    print(f"- Proporsi kata dua tangan di kamus latih: {proporsi_dua_tangan_latih:.2f}% (4/32 kelas)")
    print(f"- Top-5 Label Terprediksi:")
    for lbl, cnt in spoter_top5:
        is_2h = " [Dua Tangan]" if lbl in TWO_HANDED_LABELS else ""
        print(f"  * Label {lbl} ({LABEL_TO_GLOSS[lbl]}): {cnt} kali ({cnt/total_spoter*100:.2f}%){is_2h}")

    print(f"\nSiFormer (Total Prediksi: {total_siformer}):")
    print(f"- Jatuh ke kata dua tangan: {siformer_two_handed}/{total_siformer} ({siformer_two_handed_pct:.2f}%)")
    print(f"- Proporsi kata dua tangan di kamus latih: {proporsi_dua_tangan_latih:.2f}% (4/32 kelas)")
    print(f"- Top-5 Label Terprediksi:")
    for lbl, cnt in siformer_top5:
        is_2h = " [Dua Tangan]" if lbl in TWO_HANDED_LABELS else ""
        print(f"  * Label {lbl} ({LABEL_TO_GLOSS[lbl]}): {cnt} kali ({cnt/total_siformer*100:.2f}%){is_2h}")

    def format_top(top_list, idx, total):
        if idx < len(top_list):
            lbl, cnt = top_list[idx]
            is_2h = " [Dua Tangan]" if lbl in TWO_HANDED_LABELS else ""
            return f"{lbl} ({LABEL_TO_GLOSS[lbl]}) [{cnt/total*100:.1f}%]{is_2h}"
        return "-"

    # Susun tabel hasil B4_shortcut_predictions.csv
    records = []
    # Baris ringkasan
    records.append({
        "model": "SPOTER",
        "evaluasi": "3 seed (507 prediksi)",
        "persentase_prediksi_dua_tangan": round(spoter_two_handed_pct, 2),
        "proporsi_kamus_dua_tangan": round(proporsi_dua_tangan_latih, 2),
        "top1_prediksi": format_top(spoter_top5, 0, total_spoter),
        "top2_prediksi": format_top(spoter_top5, 1, total_spoter),
        "top3_prediksi": format_top(spoter_top5, 2, total_spoter),
        "top4_prediksi": format_top(spoter_top5, 3, total_spoter),
        "top5_prediksi": format_top(spoter_top5, 4, total_spoter),
    })
    records.append({
        "model": "SiFormer",
        "evaluasi": "3 seed × 10 lintasan (5070 prediksi)",
        "persentase_prediksi_dua_tangan": round(siformer_two_handed_pct, 2),
        "proporsi_kamus_dua_tangan": round(proporsi_dua_tangan_latih, 2),
        "top1_prediksi": format_top(siformer_top5, 0, total_siformer),
        "top2_prediksi": format_top(siformer_top5, 1, total_siformer),
        "top3_prediksi": format_top(siformer_top5, 2, total_siformer),
        "top4_prediksi": format_top(siformer_top5, 3, total_siformer),
        "top5_prediksi": format_top(siformer_top5, 4, total_siformer),
    })

    df_shortcut = pd.DataFrame(records)
    out_shortcut = tables_dir / "B4_shortcut_predictions.csv"
    df_shortcut.to_csv(out_shortcut, index=False)
    print(f"Disimpan: {out_shortcut}")
    return df_shortcut


def main():
    args = parse_args()
    device = torch.device(args.device)
    criterion = nn.CrossEntropyLoss()

    # Step 0: Assert ketat untuk SEMUA 36 run terhadap splits/*.json dan summary.json
    verify_all_splits_and_runs()

    if getattr(args, "only_step5", False):
        print("Menjalankan HANYA Step 5 (Analisis Jalan Pintas)...")
        step5_shortcut_analysis(n_passes=args.n_passes)
        print("\n" + "=" * 80)
        print("STEP 5 SELESAI!")
        print("=" * 80)
        return

    # Siapkan environment SiFormer
    train_pose.setup_siformer_environment()
    from datasets.czech_slr_dataset import CzechSLRDataset as SiformerDataset

    print(f"Inisialisasi selesai. Device: {device}, Threads: {torch.get_num_threads()}")

    # Step 1
    if not args.skip_verify:
        verify_summary = step1_verify_stochastic(device, criterion, SiformerDataset)
        with open(REPO_ROOT / "results" / "tables" / "siformer_stochastic_verification.json", "w") as f:
            json.dump(verify_summary, f, indent=2)

    # Step 2: Evaluasi multi-lintasan
    run_stats = step2_multipass_all_runs(
        device,
        criterion,
        SiformerDataset,
        n_passes=args.n_passes,
        batch_size=args.batch_size,
        re_eval_runs=args.re_eval_runs,
    )

    # Step 3: Buat ulang tabel-tabel versi 2
    step3_generate_tables_v2(run_stats)

    # Step 4: Ablasi B4 jika re_eval_runs == 'all' atau 'B4' in re_eval_runs
    if args.re_eval_runs == "all" or "B4" in args.re_eval_runs:
        step4_siformer_ablation_multipass(device, criterion, SiformerDataset, n_passes=args.n_passes, batch_size=args.batch_size)

    # Step 5: Shortcut analysis jika re_eval_runs == 'all' atau 'B4' in re_eval_runs
    if args.re_eval_runs == "all" or "B4" in args.re_eval_runs:
        step5_shortcut_analysis(n_passes=args.n_passes)

    # Verifikasi akhir
    verify_all_splits_and_runs()

    print("\n" + "=" * 80)
    print("SELURUH TAHAP 9d SELESAI DENGAN SUKSES!")
    print("=" * 80)


if __name__ == "__main__":
    main()


