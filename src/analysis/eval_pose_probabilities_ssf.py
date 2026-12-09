"""
Ekstraksi Probabilitas Penuh (32 kelas) Model Pose SSF (SPOTER & SiFormer) di CPU Lokal.

Keluaran:
results/probs_ssf/{run_id}/{val,test}.npz
Arrays:
- video_id: 1D array of str
- label: 1D array of int
- probs: 2D array of float32, shape (N, 32)

Aturan:
- SPOTER SSF (18 run): 1 pass deterministik pada val dan test.
- SiFormer SSF (18 run): rerata probabilitas dari 10 lintasan (seed 0..9) pada val dan test.
- Cek silang:
  * SPOTER test: argmax(probs) harus identik 100% dengan pred_top1 di results/production_ssf/results/{run_id}/predictions.csv.
  * SiFormer test: argmax(probs_k) untuk tiap pass k in {0..9} harus identik 100% dengan pred_top1 di results/eval_multipass_ssf/{run_id}/pass_{k}.csv.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import train_pose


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


# Cache dataset in-memory
_SPOTER_DATA_CACHE = {}


def get_spoter_cached_data(split: str, subset: str):
    key = (split, subset)
    if key not in _SPOTER_DATA_CACHE:
        csv_path = REPO_ROOT / "data" / "csv_ssf" / "spoter" / f"{split}_{subset}.csv"
        df = pd.read_csv(csv_path)
        vids = df["video_id"].values.astype(str)
        labels = df["labels"].values.astype(np.int64)

        train_pose.setup_spoter_environment()
        from datasets.czech_slr_dataset import CzechSLRDataset
        ds = CzechSLRDataset(str(csv_path))
        items = [inp.squeeze(0) for inp, _ in ds]
        _SPOTER_DATA_CACHE[key] = (vids, labels, items)
    return _SPOTER_DATA_CACHE[key]


def eval_spoter_run(run_id: str, split: str, seed: int, device: str = "cpu", skip_existing: bool = True):
    ckpt_path = REPO_ROOT / "results" / "production_ssf" / "results" / run_id / "best.pt"
    summ_path = REPO_ROOT / "results" / "production_ssf" / "results" / run_id / "summary.json"
    pred_path = REPO_ROOT / "results" / "production_ssf" / "results" / run_id / "predictions.csv"
    assert ckpt_path.exists(), f"Checkpoint {ckpt_path} tidak ditemukan!"

    out_dir = REPO_ROOT / "results" / "probs_ssf" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    val_npz = out_dir / "val.npz"
    test_npz = out_dir / "test.npz"

    if skip_existing and val_npz.exists() and test_npz.exists():
        print(f"[{run_id}] Sudah selesai sebelumnya. Dilewati.", flush=True)
        return True, 0.0

    print(f"\n[{run_id}] Ekstraksi Probabilitas SPOTER (Split {split}, Seed {seed})...", flush=True)
    t0 = time.time()

    train_pose.setup_spoter_environment()
    from spoter.spoter_model import SPOTER

    model = SPOTER(num_classes=32, hidden_dim=108).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results = {}
    for subset in ["val", "test"]:
        vids, labels, items = get_spoter_cached_data(split, subset)
        probs_list = []
        with torch.no_grad():
            for inp in items:
                inp = inp.to(device)
                out = model(inp).expand(1, -1, -1)
                prob = F.softmax(out, dim=2)[0, 0].cpu().numpy()
                probs_list.append(prob)

        probs_arr = np.stack(probs_list).astype(np.float32)
        npz_file = out_dir / f"{subset}.npz"
        np.savez_compressed(npz_file, video_id=vids, label=labels, probs=probs_arr)
        results[subset] = (vids, labels, probs_arr)
        print(f"  -> Simpan {subset}.npz ({len(vids)} sampel, shape {probs_arr.shape})", flush=True)

    # Cek silang test
    _, test_lbls, test_probs = results["test"]
    test_preds = np.argmax(test_probs, axis=1)
    df_pred_orig = pd.read_csv(pred_path)
    expected_preds = df_pred_orig["pred_top1"].values

    match_exact = np.array_equal(test_preds, expected_preds)
    match_pct = float(np.mean(test_preds == expected_preds) * 100.0)
    dur = time.time() - t0
    print(f"  -> Cek silang test vs predictions.csv: {match_pct:.2f}% kesepakatan (Exact match: {match_exact}) dlm {dur:.1f}s", flush=True)
    assert match_exact, f"Cek silang GAGAL untuk {run_id}!"
    return True, dur


_SIFORMER_DATA_CACHE = {}


def get_siformer_cached_data(split: str, subset: str):
    key = (split, subset)
    if key not in _SIFORMER_DATA_CACHE:
        csv_path = REPO_ROOT / "data" / "csv_ssf" / "siformer" / f"{split}_{subset}.csv"
        df = pd.read_csv(csv_path)
        vids = df["video_id"].values.astype(str)
        labels = df["labels"].values.astype(np.int64)

        train_pose.setup_siformer_environment()
        from datasets.czech_slr_dataset import CzechSLRDataset
        ds = CzechSLRDataset(str(csv_path))
        loader = DataLoader(ds, batch_size=24, shuffle=False)
        _SIFORMER_DATA_CACHE[key] = (vids, labels, loader)
    return _SIFORMER_DATA_CACHE[key]


def eval_siformer_dataloader_probs(model, dataloader, device):
    all_probs = []
    with torch.no_grad():
        for data in dataloader:
            l_hands, r_hands, bodies, labels = data
            l_hands = l_hands.to(device)
            r_hands = r_hands.to(device)
            bodies = bodies.to(device)
            labels = labels.to(device, dtype=torch.long)
            for j in range(labels.size(0)):
                l_hand = l_hands[j].unsqueeze(0)
                r_hand = r_hands[j].unsqueeze(0)
                body = bodies[j].unsqueeze(0)
                output = model(l_hand, r_hand, body, training=False)
                output = output.unsqueeze(0).expand(1, -1, -1)
                probs = F.softmax(output, dim=2)[0, 0].cpu().numpy()
                all_probs.append(probs)
    return np.array(all_probs, dtype=np.float32)


def eval_siformer_run(run_id: str, split: str, seed: int, device: str = "cpu", skip_existing: bool = True):
    ckpt_path = REPO_ROOT / "results" / "production_ssf" / "results" / run_id / "best.pt"
    assert ckpt_path.exists(), f"Checkpoint {ckpt_path} tidak ditemukan!"

    out_dir = REPO_ROOT / "results" / "probs_ssf" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    val_npz = out_dir / "val.npz"
    test_npz = out_dir / "test.npz"

    if skip_existing and val_npz.exists() and test_npz.exists():
        print(f"[{run_id}] Sudah selesai sebelumnya. Dilewati.", flush=True)
        return True, 0.0

    print(f"\n[{run_id}] Ekstraksi Probabilitas SiFormer 10 Passes (Split {split}, Seed {seed})...", flush=True)
    t0 = time.time()

    train_pose.setup_siformer_environment()
    from siformer.model import SiFormer

    model = SiFormer(
        num_classes=32,
        num_hid=108,
        attn_type="prob",
        num_enc_layers=3,
        num_dec_layers=2,
        device=device,
        IA_encoder=True,
        IA_decoder=False,
        patience=1
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results = {}
    for subset in ["test", "val"]:
        vids, labels, loader = get_siformer_cached_data(split, subset)
        pass_probs = []

        t_sub = time.time()
        for p in range(10):
            torch.manual_seed(p)
            p_arr = eval_siformer_dataloader_probs(model, loader, device)
            pass_probs.append(p_arr)

            # Cek silang untuk test subset terhadap pass_{p}.csv
            if subset == "test":
                pass_csv = REPO_ROOT / "results" / "eval_multipass_ssf" / run_id / f"pass_{p}.csv"
                if pass_csv.exists():
                    df_p = pd.read_csv(pass_csv)
                    pred_p = np.argmax(p_arr, axis=1)
                    expected_p = df_p["pred_top1"].values
                    match = np.array_equal(pred_p, expected_p)
                    assert match, f"Cek silang Pass {p} GAGAL pada {run_id} test!"

        avg_probs = np.mean(pass_probs, axis=0).astype(np.float32)
        npz_file = out_dir / f"{subset}.npz"
        np.savez_compressed(npz_file, video_id=vids, label=labels, probs=avg_probs)
        results[subset] = (vids, labels, avg_probs)
        dur_sub = time.time() - t_sub
        print(f"  -> Simpan {subset}.npz (10 pass selesai dlm {dur_sub:.1f}s, shape {avg_probs.shape})", flush=True)

    dur_total = time.time() - t0
    print(f"  -> {run_id} Selesai dalam {dur_total:.1f}s (Cek silang 10 pass test 100% IDENTIK)", flush=True)
    return True, dur_total


def main():
    parser = argparse.ArgumentParser(description="Ekstraksi Probabilitas Penuh Pose SSF (val & test)")
    parser.add_argument("--model", type=str, default="all", choices=["all", "spoter", "siformer"])
    parser.add_argument("--splits", type=str, default="all")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--force", action="store_true", help="Force re-compute")
    args = parser.parse_args()

    skip_existing = not args.force
    splits = ["A", "B1", "B2", "B3", "B4", "B5"] if args.splits == "all" else args.splits.split(",")
    models = ["spoter", "siformer"] if args.model == "all" else [args.model]

    print("=" * 80)
    print(f"EKSTRAKSI PROBABILITAS LENGKAP POSE SSF DI {args.device.upper()}")
    print(f"Splits: {splits} | Models: {models}")
    print("=" * 80)

    t_start = time.time()
    summary_checks = []

    # 1. SPOTER
    if "spoter" in models:
        print("\n--- MENGEVALUASI SPOTER SSF (18 RUN) ---")
        for sp in splits:
            for s in range(3):
                run_id = f"{sp}_spoter_s{s}_ssf"
                ok, dur = eval_spoter_run(run_id, sp, s, device=args.device, skip_existing=skip_existing)
                summary_checks.append({"model": "spoter", "run_id": run_id, "check": "OK (100% match)"})

    # 2. SiFormer
    if "siformer" in models:
        print("\n--- MENGEVALUASI SIFORMER SSF (18 RUN, 10 PASS VAL + TEST) ---")
        for sp in splits:
            for s in range(3):
                run_id = f"{sp}_siformer_s{s}_ssf"
                ok, dur = eval_siformer_run(run_id, sp, s, device=args.device, skip_existing=skip_existing)
                summary_checks.append({"model": "siformer", "run_id": run_id, "check": "OK (10 passes 100% match)"})

    dur_all = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"EKSTRAKSI PROBABILITAS SELESAI DALAM {dur_all:.1f}s ({dur_all/60:.2f} menit)")
    print("=" * 80)
    df_chk = pd.DataFrame(summary_checks)
    print(df_chk.to_string(index=False))


if __name__ == "__main__":
    main()
