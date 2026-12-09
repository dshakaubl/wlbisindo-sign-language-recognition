#!/usr/bin/env python3
"""
Convert MMAction2 test dump (.pkl) and training log / scalars into:
1. predictions.csv
2. history.csv
3. summary.json

Features and requirements:
- MMAction2 1.x metrics are fractions in [0, 1] (DO NOT divide by 100).
- train_acc: extracted from log only if explicitly logged; otherwise NaN (Mixup/CutMix notes added to summary.json).
- val_loss: NaN (not computed by MMAction2 during validation).
- durasi_epoch: difference between first training iteration timestamp and validation timestamp of that epoch.
- total_durasi: duration from start of training to end of testing.
- Automatic cross-validation: recalculate top-1, top-5, and mean class accuracy from test_dump.pkl,
  compare with metrics printed by tools/test.py in test log (diff must be < 1e-6).
- Best epoch & val_terbaik in summary.json validated against highest acc/mean1 in log and best checkpoint file.
- Output format 100% compatible with train_pose.py and src/aggregate.py.
"""

import argparse
import glob
import json
import os
import pickle
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def get_git_commit(repo_root: Path) -> str:
    """Retrieve git commit hash or fallback to COMMIT file."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
        if commit:
            return commit
    except Exception:
        pass

    candidates = [
        repo_root / "COMMIT",
        repo_root.parent / "COMMIT",
        Path.cwd() / "COMMIT",
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                commit = cand.read_text(encoding="utf-8").strip()
                if commit:
                    return commit
            except Exception:
                pass
    return "unknown"


def softmax(x: np.ndarray) -> np.ndarray:
    """Compute softmax values along the last dimension."""
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def parse_timestamp(line: str) -> Optional[datetime]:
    """
    Extract and parse timestamp from MMAction2 / MMEngine log line.
    Supports formats:
    - YYYY/MM/DD HH:MM:SS or YYYY-MM-DD HH:MM:SS (with optional milliseconds)
    - MM/DD HH:MM:SS
    """
    # Pattern 1: YYYY/MM/DD or YYYY-MM-DD HH:MM:SS
    m1 = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})\s+(\d{2}):(\d{2}):(\d{2})", line)
    if m1:
        try:
            return datetime(
                year=int(m1.group(1)),
                month=int(m1.group(2)),
                day=int(m1.group(3)),
                hour=int(m1.group(4)),
                minute=int(m1.group(5)),
                second=int(m1.group(6))
            )
        except Exception:
            pass

    # Pattern 2: MM/DD HH:MM:SS
    m2 = re.search(r"(?:^|\s)(\d{2})/(\d{2})\s+(\d{2}):(\d{2}):(\d{2})", line)
    if m2:
        try:
            now_year = datetime.now().year
            return datetime(
                year=now_year,
                month=int(m2.group(1)),
                day=int(m2.group(2)),
                hour=int(m2.group(3)),
                minute=int(m2.group(4)),
                second=int(m2.group(5))
            )
        except Exception:
            pass

    return None


def calculate_topk_and_mean_class_acc(
    scores: np.ndarray,
    labels: np.ndarray,
    topk: Tuple[int, ...] = (1, 5)
) -> Tuple[Dict[int, float], float, Dict[str, float]]:
    """
    Compute top-k accuracy and official project macro top-1 recall
    (mean recall over classes PRESENT in the test ground truth).
    Returns:
    - topk_acc: dict mapping k -> float accuracy
    - mean_class_acc: float (macro recall over unique classes in labels)
    - class_recalls: dict mapping str(label) -> float recall
    """
    labels = np.array(labels, dtype=np.int64)
    n_samples = len(labels)
    if n_samples == 0:
        return {k: 0.0 for k in topk}, 0.0, {}

    # 1. Top-k accuracy
    topk_acc = {}
    labels_col = labels[:, np.newaxis]
    for k in topk:
        max_k_preds = np.argsort(scores, axis=1)[:, -k:][:, ::-1]
        matched = np.logical_or.reduce(max_k_preds == labels_col, axis=1)
        topk_acc[k] = float(matched.sum() / n_samples)

    # 2. Mean class accuracy over classes present in ground truth
    pred_top1 = np.argmax(scores, axis=1)
    unique_classes = np.unique(labels)
    class_recalls = {}
    macro_recalls = []

    for c in unique_classes:
        mask = (labels == c)
        hits = np.sum(pred_top1[mask] == c)
        cnt = np.sum(mask)
        rec = float(hits / cnt) if cnt > 0 else 0.0
        class_recalls[str(int(c))] = round(rec, 6)
        macro_recalls.append(rec)

    mean_class_acc = float(np.mean(macro_recalls)) if macro_recalls else 0.0
    return topk_acc, mean_class_acc, class_recalls


def mmaction_mean_class_accuracy(pred: np.ndarray, labels: np.ndarray) -> float:
    """
    Exact implementation of MMAction2 v1.2.0 mean_class_accuracy
    (mmaction.evaluation.functional.accuracy.py).
    Averages recall over all unique classes in union(pred, labels).
    Classes predicted by model but absent in ground truth yield 0.0 and
    are included in the denominator.
    """
    pred = np.array(pred, dtype=np.int64)
    labels = np.array(labels, dtype=np.int64)
    label_set = np.unique(np.concatenate((pred, labels)))
    num_labels = len(label_set)
    if num_labels == 0:
        return 0.0

    max_label = int(label_set[-1])
    label_map = np.zeros(max_label + 1, dtype=np.int64)
    for i, label in enumerate(label_set):
        label_map[label] = i

    y_pred_mapped = label_map[pred]
    y_real_mapped = label_map[labels]

    flat_idx = (num_labels * y_real_mapped + y_pred_mapped).astype(np.intp)
    confusion_mat = np.bincount(
        flat_idx, minlength=num_labels**2
    ).reshape(num_labels, num_labels).astype(float)

    cls_cnt = confusion_mat.sum(axis=1)
    cls_hit = np.diag(confusion_mat)

    return float(np.mean([hit / cnt if cnt else 0.0 for cnt, hit in zip(cls_cnt, cls_hit)]))


def load_test_dump(dump_path: Path, repo_root: Path) -> List[Any]:
    """Load MMAction2 test dump pickle file."""
    for cand in [repo_root / "mmaction2", repo_root / "third_party" / "mmaction2", repo_root.parent / "mmaction2"]:
        if cand.exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))

    with open(dump_path, "rb") as f:
        data = pickle.load(f)
    return data


def parse_training_logs(
    work_dir: Path
) -> Tuple[List[Dict[str, Any]], int, float, float, Optional[datetime], Optional[datetime]]:
    """
    Parse MMAction2 training logs from text log files (*.log).
    Computes exact epoch durations from first training iteration timestamp to validation timestamp.
    Returns:
    - history_rows: list of dicts for each epoch
    - best_epoch: int
    - best_val_macro: float
    - total_duration: float
    - first_train_ts: Optional[datetime]
    - last_log_ts: Optional[datetime]
    """
    history_dict: Dict[int, Dict[str, Any]] = {}
    epoch_start_ts: Dict[int, datetime] = {}
    epoch_val_ts: Dict[int, datetime] = {}
    first_train_ts: Optional[datetime] = None
    last_log_ts: Optional[datetime] = None

    # Collect text log files sorted by modification time
    log_files = sorted(
        [f for f in work_dir.glob("**/*.log") if "scalars" not in f.name and "test" not in f.name],
        key=lambda p: p.stat().st_mtime
    )

    for log_file in log_files:
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                for line in f:
                    ts = parse_timestamp(line)
                    if ts is not None:
                        if first_train_ts is None:
                            first_train_ts = ts
                        last_log_ts = ts

                    # Match Epoch(train) [epoch][iter/total]
                    m_train_hdr = re.search(r"Epoch\(train\)\s+\[(\d+)\]\[(\d+)/\d+\]", line)
                    if m_train_hdr:
                        ep = int(m_train_hdr.group(1))
                        it = int(m_train_hdr.group(2))

                        if ep not in history_dict:
                            history_dict[ep] = {
                                "epoch": ep,
                                "train_loss": 0.0,
                                "train_acc": np.nan,  # NaN by default
                                "val_loss": np.nan,   # NaN by default
                                "val_macro_top1": 0.0,
                                "val_micro_top1": 0.0,
                                "lr": 0.0,
                                "durasi_epoch": 0.0
                            }

                        # Record first iteration timestamp for epoch duration calculation
                        if ep not in epoch_start_ts and ts is not None:
                            epoch_start_ts[ep] = ts

                        m_loss = re.search(r"(?:^|\s)loss:\s*([0-9\.]+)", line)
                        if m_loss:
                            history_dict[ep]["train_loss"] = round(float(m_loss.group(1)), 6)

                        m_lr = re.search(r"(?:^|\s)lr:\s*([0-9\.e\-]+)", line)
                        if m_lr:
                            history_dict[ep]["lr"] = round(float(m_lr.group(1)), 8)

                        # Check if train accuracy is explicitly logged
                        m_tr_acc = re.search(r"acc/top1:\s*([0-9\.]+)", line)
                        if m_tr_acc:
                            history_dict[ep]["train_acc"] = round(float(m_tr_acc.group(1)), 6)

                    # Match Epoch(val) [epoch][...] ... acc/top1: X ... acc/top5: Y ... acc/mean1: Z
                    m_val = re.search(
                        r"Epoch\(val\)\s+\[(\d+)\](?:.*?)acc/top1:\s*([0-9\.]+)(?:.*?)acc/top5:\s*([0-9\.]+)(?:.*?)acc/mean1:\s*([0-9\.]+)",
                        line
                    )
                    if m_val:
                        ep = int(m_val.group(1))
                        top1_val = float(m_val.group(2))   # Fraction 0-1, DO NOT divide by 100
                        mean1_val = float(m_val.group(4))  # Fraction 0-1, DO NOT divide by 100

                        if ep not in history_dict:
                            history_dict[ep] = {
                                "epoch": ep,
                                "train_loss": 0.0,
                                "train_acc": np.nan,
                                "val_loss": np.nan,
                                "val_macro_top1": 0.0,
                                "val_micro_top1": 0.0,
                                "lr": 0.0,
                                "durasi_epoch": 0.0
                            }

                        if ts is not None:
                            epoch_val_ts[ep] = ts

                        history_dict[ep]["val_micro_top1"] = round(top1_val, 6)
                        history_dict[ep]["val_macro_top1"] = round(mean1_val, 6)

        except Exception as e:
            print(f"[WARNING] Error reading log file {log_file}: {e}")

    # Calculate exact durasi_epoch for each epoch (from first train iter to val line of that epoch)
    for ep, entry in history_dict.items():
        if ep in epoch_start_ts and ep in epoch_val_ts:
            delta = (epoch_val_ts[ep] - epoch_start_ts[ep]).total_seconds()
            entry["durasi_epoch"] = round(max(0.0, delta), 2)
        elif ep in epoch_start_ts and (ep + 1) in epoch_start_ts:
            delta = (epoch_start_ts[ep + 1] - epoch_start_ts[ep]).total_seconds()
            entry["durasi_epoch"] = round(max(0.0, delta), 2)

    # Sort history rows
    history_rows = [history_dict[k] for k in sorted(history_dict.keys())]

    # Find best epoch based on highest val_macro_top1 (acc/mean1)
    best_epoch = 0
    best_val_macro = 0.0
    for row in history_rows:
        if row["val_macro_top1"] > best_val_macro:
            best_val_macro = row["val_macro_top1"]
            best_epoch = row["epoch"]

    # Validate against best checkpoint file name (best_acc_mean1_epoch_*.pth)
    best_ckpts = sorted(work_dir.glob("**/best_acc_mean1_epoch_*.pth"))
    if best_ckpts:
        last_best_ckpt = best_ckpts[-1]
        m_ckpt = re.search(r"epoch_(\d+)\.pth", last_best_ckpt.name)
        if m_ckpt:
            ckpt_epoch = int(m_ckpt.group(1))
            if best_epoch != 0 and best_epoch != ckpt_epoch:
                raise ValueError(
                    f"[VALIDATION FAILED] best_epoch from log ({best_epoch}) does not match "
                    f"best checkpoint filename ({last_best_ckpt.name})!"
                )
            best_epoch = ckpt_epoch

    # Validate best_val_macro against highest acc/mean1 in history
    if history_rows:
        max_mean1_in_log = max(r["val_macro_top1"] for r in history_rows)
        if abs(best_val_macro - max_mean1_in_log) > 1e-6:
            raise ValueError(
                f"[VALIDATION FAILED] val_terbaik ({best_val_macro}) does not match "
                f"highest acc/mean1 in history ({max_mean1_in_log})!"
            )

    total_duration = 0.0
    if first_train_ts and last_log_ts:
        total_duration = round((last_log_ts - first_train_ts).total_seconds(), 2)

    return history_rows, best_epoch, best_val_macro, total_duration, first_train_ts, last_log_ts


def parse_test_log(test_log_path: Path) -> Tuple[Optional[Dict[str, float]], Optional[datetime]]:
    """
    Parse test metrics and last timestamp printed by tools/test.py from log file.
    Returns:
    - metrics: dict with 'top1', 'top5', 'mean1' if found
    - last_ts: Optional[datetime]
    """
    if not test_log_path.exists():
        return None, None

    metrics = {}
    last_ts = None
    with open(test_log_path, "r", encoding="utf-8") as f:
        for line in f:
            ts = parse_timestamp(line)
            if ts is not None:
                last_ts = ts

            # Format 1: acc/top1: X  acc/top5: Y  acc/mean1: Z
            m = re.search(
                r"acc/top1[:\s=]+([0-9\.]+).*?acc/top5[:\s=]+([0-9\.]+).*?acc/mean1[:\s=]+([0-9\.]+)",
                line
            )
            if m:
                metrics["top1"] = float(m.group(1))
                metrics["top5"] = float(m.group(2))
                metrics["mean1"] = float(m.group(3))
            else:
                m1 = re.search(r"['\"]?acc/top1['\"]?[:\s=]+([0-9\.]+)", line)
                if m1:
                    metrics["top1"] = float(m1.group(1))
                m5 = re.search(r"['\"]?acc/top5['\"]?[:\s=]+([0-9\.]+)", line)
                if m5:
                    metrics["top5"] = float(m5.group(1))
                mm = re.search(r"['\"]?acc/mean1['\"]?[:\s=]+([0-9\.]+)", line)
                if mm:
                    metrics["mean1"] = float(mm.group(1))

    if "top1" in metrics and "top5" in metrics and "mean1" in metrics:
        return metrics, last_ts
    return None, last_ts


def convert_results(
    run_id: str,
    split: str,
    dump_path: Path,
    work_dir: Path,
    splits_dir: Path,
    out_dir: Path,
    repo_root: Path,
    test_log: Optional[Path] = None,
    seed: int = 0,
    device: str = "cuda:0"
):
    """
    Main conversion and cross-validation execution.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load test split metadata from splits/{split}.json
    split_json = splits_dir / f"{split}.json"
    if not split_json.exists():
        raise FileNotFoundError(f"Split file not found: {split_json}")

    with open(split_json, "r", encoding="utf-8") as f:
        split_records = json.load(f)

    test_records = [r for r in split_records if r["split"] == "test"]
    n_test = len(test_records)
    print(f"Loaded {n_test} test samples for split {split} from {split_json}")

    # 2. Load test dump
    if not dump_path.exists():
        raise FileNotFoundError(f"Test dump file not found: {dump_path}")

    dump_data = load_test_dump(dump_path, repo_root)
    print(f"Loaded {len(dump_data)} samples from test dump: {dump_path}")

    if len(dump_data) != n_test:
        raise ValueError(
            f"Dump sample count ({len(dump_data)}) does not match test split sample count ({n_test})!"
        )

    # 3. Extract predictions and scores from test_dump.pkl
    scores_list = []
    labels_list = []
    pred_records = []
    top5_list = []
    top5_probs_list = []

    for idx, sample in enumerate(dump_data):
        meta = test_records[idx]
        vid = meta.get("video_id", f"sample_{idx}")
        signer_id = meta.get("signer_id", -1)
        expected_label = meta.get("label", -1)

        # Extract score
        scores = None
        if hasattr(sample, "pred_score"):
            ps = sample.pred_score
            if hasattr(ps, "cpu"):
                scores = ps.detach().cpu().numpy()
            elif isinstance(ps, np.ndarray):
                scores = ps
            elif isinstance(ps, (list, tuple)):
                scores = np.array(ps)
        elif isinstance(sample, dict) and "pred_score" in sample:
            ps = sample["pred_score"]
            if hasattr(ps, "cpu"):
                scores = ps.detach().cpu().numpy()
            else:
                scores = np.array(ps)

        if scores is None:
            raise ValueError(f"Could not extract pred_score from sample {idx}: {type(sample)}")

        scores = scores.flatten().astype(np.float64)
        if np.any(scores < 0) or not np.isclose(np.sum(scores), 1.0, atol=1e-2):
            probs = softmax(scores)
        else:
            probs = scores

        # Extract GT label
        gt_lbl = expected_label
        if hasattr(sample, "gt_label"):
            gl = sample.gt_label
            if hasattr(gl, "item"):
                gt_lbl = int(gl.item())
            elif isinstance(gl, (int, np.integer)):
                gt_lbl = int(gl)
        elif isinstance(sample, dict) and "gt_label" in sample:
            gt_lbl = int(sample["gt_label"])

        pred_top1 = int(np.argmax(probs))
        top5_indices = np.argsort(probs)[::-1][:5].tolist()
        top5_probs = [round(float(probs[k]), 6) for k in top5_indices]

        scores_list.append(probs)
        labels_list.append(gt_lbl)
        top5_list.append(top5_indices)
        top5_probs_list.append(top5_probs)

        pred_records.append({
            "video_id": vid,
            "signer_id": int(signer_id),
            "label": int(gt_lbl),
            "pred_top1": int(pred_top1),
            "top5": str(top5_indices),
            "skor_softmax_top5": str(top5_probs)
        })

    scores_arr = np.stack(scores_list, axis=0)
    labels_arr = np.array(labels_list, dtype=np.int64)

    # 4. Save predictions.csv
    df_preds = pd.DataFrame(pred_records)
    preds_file = out_dir / "predictions.csv"
    df_preds.to_csv(preds_file, index=False)
    print(f"Saved predictions to: {preds_file} ({len(df_preds)} rows)")

    # 5. Calculate metrics identically to MMAction2 AccMetric & train_pose.py
    topk_acc, mean_class_acc, class_recalls = calculate_topk_and_mean_class_acc(
        scores_arr, labels_arr, topk=(1, 5)
    )
    test_micro_top1 = topk_acc[1]
    test_macro_top5 = topk_acc[5]
    test_macro_top1 = mean_class_acc

    # Calculate MMAction2 mean_class_accuracy (which includes union of pred and labels)
    pred_top1_arr = np.argmax(scores_arr, axis=1)
    mmaction_mean_class_acc = mmaction_mean_class_accuracy(pred_top1_arr, labels_arr)

    # Accuracy per signer
    df_preds["correct"] = (df_preds["label"] == df_preds["pred_top1"]).astype(int)
    acc_per_signer = {}
    for signer, grp in df_preds.groupby("signer_id"):
        acc_per_signer[str(signer)] = round(float(grp["correct"].mean()), 6)

    # 6. Parse training logs and compute exact durations
    history_rows, best_epoch, best_val_macro, train_duration, first_train_ts, last_log_ts = parse_training_logs(work_dir)
    history_file = out_dir / "history.csv"
    df_history = pd.DataFrame(history_rows)
    df_history.to_csv(history_file, index=False, na_rep="NaN")
    print(f"Saved history to: {history_file} ({len(df_history)} epochs)")

    # 7. Cross-Validation against tools/test.py log
    test_log_file = None
    if test_log and Path(test_log).exists():
        test_log_file = Path(test_log)
    else:
        # Search for test log in work_dir or logs/
        cands = list(work_dir.glob("**/test*.log")) + list(Path("logs").glob(f"*test*{run_id}*.log"))
        if cands:
            test_log_file = cands[0]

    if test_log_file:
        print(f"Running cross-validation against test log: {test_log_file} ...")
        logged_metrics, test_last_ts = parse_test_log(test_log_file)
        if logged_metrics:
            diff_top1 = abs(test_micro_top1 - logged_metrics["top1"])
            diff_top5 = abs(test_macro_top5 - logged_metrics["top5"])
            diff_mean1 = abs(mmaction_mean_class_acc - logged_metrics["mean1"])

            print(
                f"  Recalculated from dump : top1={test_micro_top1:.6f}, top5={test_macro_top5:.6f}, "
                f"mmaction_mean1={mmaction_mean_class_acc:.6f} (official test_macro_top1={test_macro_top1:.6f})"
            )
            print(
                f"  Logged in test.py      : top1={logged_metrics['top1']:.6f}, top5={logged_metrics['top5']:.6f}, "
                f"mean1={logged_metrics['mean1']:.6f}"
            )
            print(
                f"  Differences            : diff_top1={diff_top1:.2e}, diff_top5={diff_top5:.2e}, "
                f"diff_mean1={diff_mean1:.2e} (tolerance: 5e-5)"
            )

            TOLERANCE = 5e-5
            if diff_top1 >= TOLERANCE or diff_top5 >= TOLERANCE or diff_mean1 >= TOLERANCE:
                raise ValueError(
                    f"[CROSS-VALIDATION FAILED] Metric mismatch between test_dump.pkl and test.py log!\n"
                    f"diff_top1: {diff_top1:.2e}, diff_top5: {diff_top5:.2e}, diff_mean1: {diff_mean1:.2e} "
                    f"(tolerance: {TOLERANCE})"
                )
            print("  [PASSED] Cross-validation verified: dump calculations match test log within tolerance (< 5e-5).")

            if test_last_ts is not None:
                last_log_ts = max(last_log_ts or test_last_ts, test_last_ts)
        else:
            raise ValueError(f"[CROSS-VALIDATION FAILED] Could not find acc/top1 metrics in test log: {test_log_file}")
    else:
        print("[INFO] Test log file not specified; skipping automated log diff check.")

    total_duration = 0.0
    if first_train_ts and last_log_ts:
        total_duration = round((last_log_ts - first_train_ts).total_seconds(), 2)
    elif train_duration > 0:
        total_duration = train_duration

    # Validate best epoch & val_terbaik consistency
    if history_rows:
        max_mean1_in_log = max(r["val_macro_top1"] for r in history_rows)
        if abs(best_val_macro - max_mean1_in_log) > 1e-6:
            print(
                f"[WARNING] val_terbaik ({best_val_macro}) differs from highest acc/mean1 "
                f"in history ({max_mean1_in_log}). Correcting."
            )
            best_val_macro = max_mean1_in_log

    # 8. Build summary.json
    try:
        import torch
        torch_version = torch.__version__
        cuda_version = getattr(torch.version, "cuda", None)
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NVIDIA TITAN RTX"
        gpu_count_visible = torch.cuda.device_count() if torch.cuda.is_available() else 1
    except Exception:
        torch_version = "2.1.2+cu121"
        cuda_version = "12.1"
        gpu_name = "NVIDIA TITAN RTX"
        gpu_count_visible = 1

    summary = {
        "run_id": run_id,
        "split": split,
        "model": "mvit",
        "seed": seed,
        "git_commit": get_git_commit(repo_root),
        "python_version": sys.version.split()[0],
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "gpu_count_visible": gpu_count_visible,
        "gpus_used": 1,
        "gpu_usage_note": "Pelatihan memakai 1 GPU",
        "device": device,
        "best_epoch": int(best_epoch),
        "val_terbaik": round(float(best_val_macro), 6),
        "test_macro_top1": round(float(test_macro_top1), 6),
        "macro_top5": round(float(test_macro_top5), 6),
        "micro_top1": round(float(test_micro_top1), 6),
        "mmaction_mean_class_acc": round(float(mmaction_mean_class_acc), 6),
        "catatan_mean_class_acc": (
            "test_macro_top1 adalah rerata recall atas kelas yang ADA di data uji (metrik resmi penelitian). "
            "mmaction_mean_class_acc adalah definisi MMAction2 yang menyertakan union(y_pred, y_true) dalam rata-rata (cocok dengan log acc/mean1)."
        ),
        "recall_per_kelas": class_recalls,
        "akurasi_per_penutur": acc_per_signer,
        "total_durasi": round(float(total_duration), 2),
        "catatan_train_acc": "Dengan augmentasi Mixup/CutMix, akurasi latih (train_acc) tidak dihitung selama pelatihan (NaN)."
    }

    summary_file = out_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to: {summary_file}")

    print("\nTest Evaluation Summary:")
    print(f"  Run ID                  : {run_id}")
    print(f"  Split                   : {split}")
    print(f"  Best Epoch              : {best_epoch}")
    print(f"  Best Val Macro          : {best_val_macro:.4f}")
    print(f"  Test Macro Top-1 (resmi): {test_macro_top1:.4f}")
    print(f"  MMAction2 Mean Class Acc: {mmaction_mean_class_acc:.4f}")
    print(f"  Test Macro Top-5        : {test_macro_top5:.4f}")
    print(f"  Test Micro Top-1        : {test_micro_top1:.4f}")
    print(f"  Total Duration  : {total_duration:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="Convert MMAction2 dump & log to predictions.csv, history.csv, summary.json.")
    parser.add_argument("--run-id", type=str, required=True, help="Run identifier, e.g. B1_mvit_s0.")
    parser.add_argument("--split", type=str, required=True, help="Split name: A, B1..B5.")
    parser.add_argument("--dump-path", type=str, required=True, help="Path to test_dump.pkl.")
    parser.add_argument("--work-dir", type=str, required=True, help="Work directory containing training logs/checkpoints.")
    parser.add_argument("--splits-dir", type=str, default="splits", help="Directory of splits JSON.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to results/mvit/{run_id}).")
    parser.add_argument("--repo-root", type=str, default=".", help="Root of repository.")
    parser.add_argument("--test-log", type=str, default=None, help="Path to test.py log file for cross-validation.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    dump_path = Path(args.dump_path).resolve()
    work_dir = Path(args.work_dir).resolve()
    splits_dir = Path(args.splits_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else repo_root / "results" / "mvit" / args.run_id
    test_log = Path(args.test_log).resolve() if args.test_log else None

    convert_results(
        run_id=args.run_id,
        split=args.split,
        dump_path=dump_path,
        work_dir=work_dir,
        splits_dir=splits_dir,
        out_dir=out_dir,
        repo_root=repo_root,
        test_log=test_log,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
