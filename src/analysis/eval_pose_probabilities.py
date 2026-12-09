"""
Evaluasi ulang model pose (SPOTER dan SiFormer) pada CPU lokal untuk mengekstrak
probabilitas penuh (softmax 32 kelas) per video untuk data VALIDASI dan UJI (Tahap 11).

Output:
results/probs/{run_id}/{val,test}.npz
Arrays:
- video_id: 1D array of str
- label: 1D array of int
- probs: 2D array of float32, shape (N, 32)

Aturan:
- SPOTER (3 seed x 6 split = 18 run): evaluasi deterministik pada val dan test.
- SiFormer (3 seed x 6 split = 18 run): rerata probabilitas dari 10 lintasan evaluasi (seed 0-9) pada val dan test.
- Uji kewarasan (sanity check): argmax probabilitas uji harus menghasilkan macro top-1 yang sama dengan
  tabel versi 3 (SPOTER persis; SiFormer dalam +- 1 poin).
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


_SPOTER_DATA_CACHE = {}


def get_spoter_cached_data(split: str, subset: str):
    key = (split, subset)
    if key not in _SPOTER_DATA_CACHE:
        csv_path = REPO_ROOT / "data" / "csv" / "spoter" / f"{split}_{subset}.csv"
        df = pd.read_csv(csv_path)
        vids = df["video_id"].values.astype(str)
        labels = df["labels"].values.astype(np.int64)

        train_pose.setup_spoter_environment()
        from datasets.czech_slr_dataset import CzechSLRDataset
        ds = CzechSLRDataset(str(csv_path))
        items = [inp.squeeze(0) for inp, _ in ds]
        _SPOTER_DATA_CACHE[key] = (vids, labels, items)
    return _SPOTER_DATA_CACHE[key]


def eval_spoter_run(run_id: str, split: str, seed: int, device: str = "cpu", overwrite: bool = False):
    parent = "A" if split == "A" else "B"
    ckpt_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "best.pt"
    summ_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "summary.json"
    
    out_dir = REPO_ROOT / "results" / "probs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    val_npz = out_dir / "val.npz"
    test_npz = out_dir / "test.npz"
    
    if not overwrite and val_npz.exists() and test_npz.exists():
        print(f"[{run_id}] Sudah selesai sebelumnya. Melewati...", flush=True)
        d_test = np.load(test_npz)
        pred_test = np.argmax(d_test["probs"], axis=1)
        macro_test = calculate_macro_top1(d_test["label"], pred_test)
        return True, macro_test, 0.0
        
    print(f"\n=======================================================", flush=True)
    print(f"Evaluasi SPOTER: {run_id} (Split {split}, Seed {seed})", flush=True)
    print(f"Checkpoint: {ckpt_path}", flush=True)
    print(f"=======================================================", flush=True)
    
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
        
    # Uji kewarasan test
    _, test_lbls, test_probs = results["test"]
    test_preds = np.argmax(test_probs, axis=1)
    macro_top1 = calculate_macro_top1(test_lbls, test_preds)
    
    with open(summ_path, "r", encoding="utf-8") as f:
        summ = json.load(f)
    orig_macro = summ["test_macro_top1"] * 100.0
    
    diff = abs(macro_top1 - orig_macro)
    print(f"  Sanity Check Test Macro Top-1: {macro_top1:.2f}% vs Orig GPU {orig_macro:.2f}% (selisih: {diff:.4f})", flush=True)
    assert diff < 1e-3, f"Sanity check GAGAL untuk {run_id}: diff {diff} >= 1e-3!"
    return True, macro_top1, diff



# In-memory dataset cache across seeds for the same split and subset
_SIFORMER_DATA_CACHE = {}


def get_siformer_cached_data(split: str, subset: str):
    key = (split, subset)
    if key not in _SIFORMER_DATA_CACHE:
        csv_path = REPO_ROOT / "data" / "csv" / "siformer" / f"{split}_{subset}.csv"
        df = pd.read_csv(csv_path)
        vids = df["video_id"].values.astype(str)
        labels = df["labels"].values.astype(np.int64)

        train_pose.setup_siformer_environment()
        from datasets.czech_slr_dataset import CzechSLRDataset
        ds = CzechSLRDataset(str(csv_path))
        
        # Pre-extract tensors into memory list
        items = []
        for i in range(len(ds)):
            lh, rh, b, _ = ds[i]
            items.append((
                lh.unsqueeze(0),
                rh.unsqueeze(0),
                b.unsqueeze(0)
            ))
        _SIFORMER_DATA_CACHE[key] = (vids, labels, items)
    return _SIFORMER_DATA_CACHE[key]


def eval_siformer_run(run_id: str, split: str, seed: int, device: str = "cpu", overwrite: bool = False):
    parent = "A" if split == "A" else "B"
    ckpt_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "best.pt"
    summ_path = REPO_ROOT / "results" / "production" / parent / "results" / run_id / "summary.json"
    
    out_dir = REPO_ROOT / "results" / "probs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    val_npz = out_dir / "val.npz"
    test_npz = out_dir / "test.npz"
    
    if not overwrite and val_npz.exists() and test_npz.exists():
        print(f"[{run_id}] Sudah selesai sebelumnya. Melewati...", flush=True)
        d_test = np.load(test_npz)
        pred_test = np.argmax(d_test["probs"], axis=1)
        macro_test = calculate_macro_top1(d_test["label"], pred_test)
        return True, macro_test, 0.0
        
    print(f"\n=======================================================", flush=True)
    print(f"Evaluasi SiFormer (10 passes): {run_id} (Split {split}, Seed {seed})", flush=True)
    print(f"Checkpoint: {ckpt_path}", flush=True)
    print(f"=======================================================", flush=True)
    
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
    for subset in ["val", "test"]:
        vids, labels, items = get_siformer_cached_data(split, subset)
        
        # 10 lintasan (seed 0..9)
        pass_probs = []
        t0 = time.time()
        for p in range(10):
            torch.manual_seed(p)
            current_pass_probs = []
            with torch.no_grad():
                for lh, rh, b in items:
                    lh = lh.to(device)
                    rh = rh.to(device)
                    b = b.to(device)
                    out = model(lh, rh, b, training=False)
                    out = out.unsqueeze(0).expand(1, -1, -1)
                    prob = F.softmax(out, dim=2)[0, 0].cpu().numpy()
                    current_pass_probs.append(prob)
            pass_probs.append(np.stack(current_pass_probs))
            
        t1 = time.time()
        # Rerata probabilitas 10 lintasan
        avg_probs = np.mean(pass_probs, axis=0).astype(np.float32)
        npz_file = out_dir / f"{subset}.npz"
        np.savez_compressed(npz_file, video_id=vids, label=labels, probs=avg_probs)
        results[subset] = (vids, labels, avg_probs)
        print(f"  -> Simpan {subset}.npz (10 pass selesai dlm {t1-t0:.1f}s, shape {avg_probs.shape})", flush=True)
        
    # Uji kewarasan test
    _, test_lbls, test_probs = results["test"]
    test_preds = np.argmax(test_probs, axis=1)
    macro_top1 = calculate_macro_top1(test_lbls, test_preds)
    
    with open(summ_path, "r", encoding="utf-8") as f:
        summ = json.load(f)
    orig_macro = summ["test_macro_top1"] * 100.0
    
    diff = abs(macro_top1 - orig_macro)
    print(f"  Sanity Check Test Macro Top-1: {macro_top1:.2f}% vs Orig GPU {orig_macro:.2f}% (selisih: {diff:.4f})", flush=True)
    # SiFormer dalam +-1 poin
    assert diff <= 1.0, f"Sanity check GAGAL untuk {run_id}: diff {diff} > 1.0 poin!"
    return True, macro_top1, diff



def main():
    parser = argparse.ArgumentParser(description="Ekstraksi probabilitas penuh SPOTER & SiFormer")
    parser.add_argument("--model", type=str, default="all", choices=["all", "spoter", "siformer"])
    parser.add_argument("--split", type=str, default="all")
    parser.add_argument("--seed", type=str, default="all")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    
    splits = ["A", "B1", "B2", "B3", "B4", "B5"] if args.split == "all" else [args.split]
    models = ["spoter", "siformer"] if args.model == "all" else [args.model]
    seeds = [0, 1, 2] if args.seed == "all" else [int(args.seed)]
    
    summary_checks = []
    
    total_runs = len(splits) * len(models) * len(seeds)
    idx = 0
    t_start = time.time()
    
    for sp in splits:
        for m in models:
            for s in seeds:
                idx += 1
                run_id = f"{sp}_{m}_s{s}"
                print(f"\n[{idx}/{total_runs}] Memproses run: {run_id}")
                if m == "spoter":
                    ok, macro, diff = eval_spoter_run(run_id, sp, s, args.device, args.overwrite)
                else:
                    ok, macro, diff = eval_siformer_run(run_id, sp, s, args.device, args.overwrite)
                summary_checks.append({
                    "run_id": run_id,
                    "model": m,
                    "split": sp,
                    "seed": s,
                    "test_macro_top1": macro,
                    "selisih_orig": diff,
                    "status": "PASS" if ok else "FAIL"
                })
                
    t_end = time.time()
    df_checks = pd.DataFrame(summary_checks)
    print("\n" + "=" * 80)
    print("RINGKASAN UJI KEWARASAN (SANITY CHECK) SEMUA RUN POSE")
    print("=" * 80)
    print(df_checks.to_string(index=False))
    print(f"\nTotal waktu eksekusi: {t_end - t_start:.1f} detik.")


if __name__ == "__main__":
    main()
