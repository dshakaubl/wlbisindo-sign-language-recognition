"""
Konversi file dump MMAction2 (.pkl) ke format standar npz:
results/probs/{run_id}/{val,test}.npz
Arrays:
- video_id: 1D array of str
- label: 1D array of int
- probs: 2D array of float32, shape (N, 32)
"""

import argparse
import json
import os
from pathlib import Path
import pickle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def convert_mvit_split(split: str, dump_type: str = "test"):
    run_id = f"{split}_mvit_s0"
    pkl_name = f"{dump_type}_dump.pkl"
    dump_path = REPO_ROOT / "results" / "mvit" / run_id / pkl_name
    
    if not dump_path.exists():
        return False, f"Berkas {dump_path} tidak ditemukan"
        
    split_file = REPO_ROOT / "splits" / f"{split}.json"
    if not split_file.exists():
        return False, f"Berkas split {split_file} tidak ditemukan"
        
    with open(split_file, "r", encoding="utf-8") as f:
        split_records = json.load(f)
        
    target_records = [r for r in split_records if r["split"] == dump_type]
    n_expected = len(target_records)
    
    with open(dump_path, "rb") as f:
        dump_data = pickle.load(f)
        
    if len(dump_data) != n_expected:
        return False, f"Jumlah data dump ({len(dump_data)}) != jumlah anotasi ({n_expected})"
        
    vids = np.array([r["video_id"] for r in target_records], dtype=object)
    labels = np.array([r["label"] for r in target_records], dtype=np.int64)
    
    raw_scores = []
    for sample in dump_data:
        ps = sample.get("pred_score") if isinstance(sample, dict) else getattr(sample, "pred_score", None)
        if hasattr(ps, "cpu"):
            arr = ps.detach().cpu().numpy()
        else:
            arr = np.array(ps)
        raw_scores.append(arr.flatten())
        
    raw_scores = np.stack(raw_scores).astype(np.float32)
    # Cek apakah sudah softmax atau logits
    if np.any(raw_scores < 0) or not np.allclose(np.sum(raw_scores, axis=-1), 1.0, atol=1e-2):
        probs = softmax(raw_scores).astype(np.float32)
    else:
        probs = raw_scores.astype(np.float32)
        
    out_dir = REPO_ROOT / "results" / "probs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{dump_type}.npz"
    
    np.savez_compressed(out_npz, video_id=vids, label=labels, probs=probs)
    return True, f"Tersimpan: {out_npz} (shape: {probs.shape})"


def main():
    parser = argparse.ArgumentParser(description="Konversi dump MViTv2 ke npz")
    parser.add_argument("--split", type=str, default="all")
    args = parser.parse_args()
    
    if args.split == "all":
        splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    else:
        splits = [args.split]
        
    for sp in splits:
        # 1. Test dump
        ok_test, msg_test = convert_mvit_split(sp, "test")
        print(f"[{sp} TEST] {msg_test}")
        
        # 2. Val dump
        ok_val, msg_val = convert_mvit_split(sp, "val")
        print(f"[{sp} VAL ] {msg_val}")


if __name__ == "__main__":
    main()
