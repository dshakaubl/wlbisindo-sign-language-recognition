"""
Evaluasi Multi-Lintasan (Multipass 10-Pass) untuk 18 Checkpoint SiFormer SSF (B1-B5 dan A) di CPU Lokal.

Prosedur identik dengan src/analysis/eval_multipass_siformer.py:
- Input test: data/csv_ssf/siformer/{split}_test.csv
- Checkpoint: results/production_ssf/results/{run_id}/best.pt
- 10 lintasan (seed 0..9)
- Output: results/eval_multipass_ssf/{run_id}/pass_{k}.csv
- Summary: results/eval_multipass_ssf/{run_id}/summary_multipass.json
"""

import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "third_party" / "WL-BISINDO" / "Siformer"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.czech_slr_dataset import CzechSLRDataset
from siformer.model import SiFormer
import train_pose


def load_siformer_model(ckpt_path: Path, device: torch.device):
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


def main():
    parser = argparse.ArgumentParser(description="Multipass SiFormer SSF Evaluation")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n_passes", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--splits", type=str, default="all", help="Splits to evaluate (comma-separated or all)")
    parser.add_argument("--skip_existing", action="store_true", default=True, help="Skip runs that have completed summary_multipass.json")
    parser.add_argument("--force", action="store_true", help="Force re-evaluation even if summary_multipass.json exists")
    args = parser.parse_args()

    if args.force:
        args.skip_existing = False

    device = torch.device(args.device)
    criterion = nn.CrossEntropyLoss()

    splits = ["B1", "B2", "B3", "B4", "B5", "A"] if args.splits == "all" else args.splits.split(",")
    runs = [f"{split}_siformer_s{s}_ssf" for split in splits for s in range(3)]

    print("=" * 80)
    print(f"EVALUASI MULTI-LINTASAN SIFORMER SSF (10 PASSES) DI {device.type.upper()}")
    print("=" * 80)
    print(f"Total runs: {len(runs)}")
    print(f"Passes per run: {args.n_passes}")

    split_cache_ds = {}
    split_cache_df = {}

    summary_records = []
    t_start_total = time.time()

    for run_idx, run_id in enumerate(runs, start=1):
        t_start_run = time.time()
        parts = run_id.split("_")
        split = parts[0]
        seed = int(parts[2].replace("s", ""))

        ckpt_path = REPO_ROOT / "results" / "production_ssf" / "results" / run_id / "best.pt"
        orig_sum_path = REPO_ROOT / "results" / "production_ssf" / "results" / run_id / "summary.json"
        assert ckpt_path.exists(), f"Checkpoint {ckpt_path} tidak ditemukan!"
        assert orig_sum_path.exists(), f"Summary {orig_sum_path} tidak ditemukan!"

        with open(orig_sum_path, "r", encoding="utf-8") as fp:
            orig_summary = json.load(fp)
        orig_gpu_macro = orig_summary["test_macro_top1"] * 100.0

        out_run_dir = REPO_ROOT / "results" / "eval_multipass_ssf" / run_id
        out_sum_file = out_run_dir / "summary_multipass.json"

        if args.skip_existing and out_sum_file.exists():
            try:
                with open(out_sum_file, "r", encoding="utf-8") as fp:
                    existing_sum = json.load(fp)
                if len(existing_sum.get("pass_metrics", [])) == args.n_passes:
                    print(f"\n[{run_idx}/{len(runs)}] {run_id} sudah selesai (Macro: {existing_sum['macro_top1_mean']:.2f} ± {existing_sum['macro_top1_sd']:.2f}%). Dilewati (--skip_existing).", flush=True)
                    summary_records.append({
                        "run_id": run_id,
                        "split": split,
                        "seed": seed,
                        "macro_top1_mean": round(existing_sum["macro_top1_mean"], 2),
                        "macro_top1_sd": round(existing_sum["macro_top1_sd"], 2),
                        "orig_gpu_macro": round(orig_gpu_macro, 2),
                        "macro_min_max": f"{round(existing_sum['macro_top1_min'], 2)}–{round(existing_sum['macro_top1_max'], 2)}",
                        "micro_top1_mean": round(existing_sum["micro_top1_mean"], 2),
                        "micro_top1_sd": round(existing_sum["micro_top1_sd"], 2),
                        "macro_top5_mean": round(existing_sum["macro_top5_mean"], 2),
                    })
                    continue
            except Exception as e:
                print(f"Warning reading existing summary for {run_id}: {e}")

        if split not in split_cache_ds:
            csv_path = REPO_ROOT / "data" / "csv_ssf" / "siformer" / f"{split}_test.csv"
            assert csv_path.exists(), f"CSV {csv_path} tidak ditemukan!"
            split_cache_ds[split] = CzechSLRDataset(str(csv_path))
            split_cache_df[split] = pd.read_csv(csv_path)

        test_ds = split_cache_ds[split]
        test_df = split_cache_df[split]

        out_run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{run_idx}/{len(runs)}] Evaluating {run_id} ({len(test_df)} samples, Orig GPU Macro: {orig_gpu_macro:.2f}%)...", flush=True)

        loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
        model = load_siformer_model(ckpt_path, device)

        pass_metrics = []
        pass_signer_accs = []

        for k in range(args.n_passes):
            t_p0 = time.time()
            pass_csv = out_run_dir / f"pass_{k}.csv"
            res = run_evaluation_pass(model, loader, criterion, device, seed=k)
            df_pred = save_pass_predictions(pass_csv, test_df, res)

            signer_accs = compute_signer_accuracies(df_pred)
            pass_signer_accs.append(signer_accs)

            pass_metrics.append({
                "pass": k,
                "macro_top1": res["macro_top1"],
                "micro_top1": res["micro_top1"],
                "macro_top5": res["macro_top5"],
            })
            dur_p = time.time() - t_p0
            print(f"  Pass {k}: macro={res['macro_top1']:.2f}% | micro={res['micro_top1']:.2f}% ({dur_p:.1f}s)", flush=True)

        macros = [m["macro_top1"] for m in pass_metrics]
        micros = [m["micro_top1"] for m in pass_metrics]
        top5s = [m["macro_top5"] for m in pass_metrics]

        macro_mean = float(np.mean(macros))
        macro_sd = float(np.std(macros, ddof=1))
        micro_mean = float(np.mean(micros))
        micro_sd = float(np.std(micros, ddof=1))
        top5_mean = float(np.mean(top5s))
        top5_sd = float(np.std(top5s, ddof=1))

        all_signers = sorted(pass_signer_accs[0].keys())
        signer_stats = {}
        for s_id in all_signers:
            vals = [acc[s_id] for acc in pass_signer_accs]
            signer_stats[s_id] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
            }

        dur_run = time.time() - t_start_run
        print(f"  -> {run_id} Selesai dalam {dur_run:.1f}s: Macro Top-1 = {macro_mean:.2f} ± {macro_sd:.2f}% (Orig GPU: {orig_gpu_macro:.2f}%)")

        run_summary = {
            "run_id": run_id,
            "split": split,
            "model": "siformer",
            "seed": seed,
            "ssf": True,
            "orig_gpu_macro_top1": orig_gpu_macro,
            "macro_top1_mean": round(macro_mean, 4),
            "macro_top1_sd": round(macro_sd, 4),
            "macro_top1_min": round(float(np.min(macros)), 4),
            "macro_top1_max": round(float(np.max(macros)), 4),
            "micro_top1_mean": round(micro_mean, 4),
            "micro_top1_sd": round(micro_sd, 4),
            "macro_top5_mean": round(top5_mean, 4),
            "macro_top5_sd": round(top5_sd, 4),
            "signer_stats": signer_stats,
            "pass_metrics": pass_metrics,
            "total_eval_duration_s": round(dur_run, 2),
        }

        with open(out_run_dir / "summary_multipass.json", "w", encoding="utf-8") as fp:
            json.dump(run_summary, fp, indent=2)

        summary_records.append({
            "run_id": run_id,
            "split": split,
            "seed": seed,
            "macro_top1_mean": round(macro_mean, 2),
            "macro_top1_sd": round(macro_sd, 2),
            "orig_gpu_macro": round(orig_gpu_macro, 2),
            "macro_min_max": f"{round(np.min(macros), 2)}–{round(np.max(macros), 2)}",
            "micro_top1_mean": round(micro_mean, 2),
            "micro_top1_sd": round(micro_sd, 2),
            "macro_top5_mean": round(top5_mean, 2),
        })

    dur_total = time.time() - t_start_total
    df_all_res = pd.DataFrame(summary_records)
    out_table = REPO_ROOT / "results" / "eval_multipass_ssf" / "siformer_ssf_multipass_summary.csv"
    df_all_res.to_csv(out_table, index=False)

    print("\n" + "=" * 80)
    print(f"EVALUASI MULTIPASS SELESAI DALAM {dur_total:.1f}s ({dur_total/60:.2f} menit)")
    print(f"Rangkuman tersimpan di: {out_table.relative_to(REPO_ROOT)}")
    print("=" * 80)
    print(df_all_res.to_string(index=False))


if __name__ == "__main__":
    main()
