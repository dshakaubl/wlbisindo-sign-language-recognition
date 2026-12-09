#!/usr/bin/env python3
"""
Unit test for src/mmaction/convert_results.py:
1. Tests real B1 run scenario:
   - 12 unique test classes out of 32 total classes (120 samples).
   - 110 samples correct (top-1 = 0.916667, rounded 0.9167 in log).
   - 10 samples misclassified into classes outside the 12 ground truth classes.
   - MMAction2 mean_class_accuracy calculates 11/15 = 0.733333 (rounded 0.7333 in log).
   - Official test_macro_top1 = 11/12 = 0.916667.
   - Cross-validation with tolerance 5e-5 MUST PASS.
   - Both test_macro_top1 and mmaction_mean_class_acc must be saved to summary.json.
2. Tests real metric mismatch failure (diff > 5e-5 triggers error).
3. Tests checkpoint epoch mismatch failure.
"""

import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def test_converter():
    repo_root = Path(__file__).resolve().parent.parent
    splits_dir = repo_root / "splits"
    split = "B1"
    run_id = "B1_mvit_s0"

    with open(splits_dir / f"{split}.json", "r", encoding="utf-8") as f:
        split_data = json.load(f)
    test_records = [r for r in split_data if r["split"] == "test"]
    n_test = len(test_records)
    print(f"Loaded {n_test} test samples for split {split}")
    assert n_test == 120, f"Expected 120 samples for B1 test, got {n_test}"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        work_dir = tmp_path / "work_dirs" / "mvit" / run_id
        out_dir = tmp_path / "results" / "mvit" / run_id
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Create synthetic test_dump.pkl matching real B1 scenario
        # 12 classes (0..11), 10 samples each
        # Classes 0..10 (11 classes * 10 = 110 samples): perfectly predicted
        # Class 11 (10 samples): misclassified into classes 12, 13, 14
        num_classes = 32
        dump_data = []

        # Sort test_records by label order to match our synthesis
        for idx, r in enumerate(test_records):
            gt_label = r["label"]
            scores = np.zeros(num_classes, dtype=np.float32)

            if gt_label < 11:
                # Correct prediction
                pred_label = gt_label
            else:
                # Misclassified into classes 12, 13, 14
                pred_label = 12 + (idx % 3)

            scores[pred_label] = 10.0
            # Ensure top5 includes gt_label
            scores[gt_label] = 5.0
            probs = np.exp(scores - np.max(scores))
            probs = probs / np.sum(probs)

            dump_data.append({
                "pred_score": probs,
                "gt_label": gt_label
            })

        dump_file = out_dir / "test_dump.pkl"
        with open(dump_file, "wb") as f:
            pickle.dump(dump_data, f)

        # Expected numbers:
        # top1 = 110/120 = 0.9166666... (log: 0.9167)
        # top5 = 120/120 = 1.0000 (log: 1.0000)
        # mmaction_mean1 = 11.0 / 15 = 0.733333... (log: 0.7333)
        # official test_macro_top1 = 11.0 / 12 = 0.916666... (0.916667)
        expected_top1 = 110.0 / 120.0
        expected_top5 = 1.0
        expected_mmaction_mean1 = 11.0 / 15.0
        expected_official_macro = 11.0 / 12.0

        print(f"Scenario metrics:")
        print(f"  Top-1                  : {expected_top1:.6f} (log: 0.9167)")
        print(f"  Top-5                  : {expected_top5:.6f} (log: 1.0000)")
        print(f"  MMAction2 Mean-1       : {expected_mmaction_mean1:.6f} (log: 0.7333)")
        print(f"  Official test_macro_top1: {expected_official_macro:.6f}")

        # 2. Mock training log
        train_log_file = work_dir / "20261009_140000.log"
        with open(train_log_file, "w", encoding="utf-8") as f:
            f.write("2026/10/09 14:00:00 - mmengine - INFO - Epoch(train) [1][1/70]  lr: 3.7500e-07  loss: 3.4567\n")
            f.write("2026/10/09 14:10:48 - mmengine - INFO - Epoch(val) [1][70/70] acc/top1: 0.0500  acc/top5: 0.1357  acc/mean1: 0.0510\n")

        # 3. Mock best checkpoint file
        best_ckpt = work_dir / "best_acc_mean1_epoch_1.pth"
        best_ckpt.write_text("mock checkpoint")

        # 4. Mock test log with user's real values (rounded to 4 decimal places)
        test_log_file = work_dir / "test.log"
        with open(test_log_file, "w", encoding="utf-8") as f:
            f.write("2026/10/09 14:11:00 - mmengine - INFO - Testing start...\n")
            f.write("2026/10/09 14:12:00 - mmengine - INFO - Epoch(test) [120/120]  acc/top1: 0.9167  acc/top5: 1.0000  acc/mean1: 0.7333\n")

        # 5. Execute convert_results.py
        cmd = [
            sys.executable,
            str(repo_root / "src" / "mmaction" / "convert_results.py"),
            "--run-id", run_id,
            "--split", split,
            "--dump-path", str(dump_file),
            "--work-dir", str(work_dir),
            "--splits-dir", str(splits_dir),
            "--out-dir", str(out_dir),
            "--repo-root", str(repo_root),
            "--test-log", str(test_log_file),
            "--seed", "0"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        print("STDOUT:\n", result.stdout)
        if result.returncode != 0:
            print("STDERR:\n", result.stderr)
            raise RuntimeError(f"convert_results.py failed with returncode {result.returncode}")

        # 6. Verify summary.json
        summary_json = out_dir / "summary.json"
        assert summary_json.exists(), "summary.json was not generated!"
        with open(summary_json, "r", encoding="utf-8") as f:
            summary = json.load(f)

        assert summary["best_epoch"] == 1
        assert math.isclose(summary["val_terbaik"], 0.0510, rel_tol=1e-5)
        # Official test_macro_top1 must be ~0.916667
        assert math.isclose(summary["test_macro_top1"], expected_official_macro, abs_tol=1e-5), \
            f"Expected official test_macro_top1 ~ {expected_official_macro:.6f}, got {summary['test_macro_top1']}"
        # MMAction2 mean_class_accuracy must be ~0.733333
        assert math.isclose(summary["mmaction_mean_class_acc"], expected_mmaction_mean1, abs_tol=1e-5), \
            f"Expected mmaction_mean_class_acc ~ {expected_mmaction_mean1:.6f}, got {summary['mmaction_mean_class_acc']}"
        assert math.isclose(summary["micro_top1"], expected_top1, abs_tol=1e-5)
        assert math.isclose(summary["macro_top5"], 1.0, abs_tol=1e-5)
        assert "catatan_mean_class_acc" in summary, "catatan_mean_class_acc missing in summary.json"
        print("[TEST PASSED] B1 real scenario successfully passed cross-validation and verified metrics!")

        # 7. Test true metric mismatch (> 5e-5)
        print("\nTesting true metric mismatch failure (> 5e-5)...")
        with open(test_log_file, "w", encoding="utf-8") as f:
            f.write("2026/10/09 14:12:00 - mmengine - INFO - acc/top1: 0.9500  acc/top5: 1.0000  acc/mean1: 0.7333\n")

        res_bad = subprocess.run(cmd, capture_output=True, text=True)
        assert res_bad.returncode != 0, "convert_results.py should have failed on metric mismatch!"
        assert "CROSS-VALIDATION FAILED" in (res_bad.stdout + res_bad.stderr)
        print("[TEST PASSED] True metric mismatch correctly triggered CROSS-VALIDATION FAILED error!")

        # 8. Test checkpoint epoch mismatch
        print("\nTesting checkpoint epoch mismatch failure...")
        # Reset test log
        with open(test_log_file, "w", encoding="utf-8") as f:
            f.write("2026/10/09 14:12:00 - mmengine - INFO - acc/top1: 0.9167  acc/top5: 1.0000  acc/mean1: 0.7333\n")
        best_ckpt.unlink()
        bad_ckpt = work_dir / "best_acc_mean1_epoch_99.pth"
        bad_ckpt.write_text("mock checkpoint")

        res_bad_ckpt = subprocess.run(cmd, capture_output=True, text=True)
        assert res_bad_ckpt.returncode != 0, "convert_results.py should have failed on checkpoint epoch mismatch!"
        assert "VALIDATION FAILED" in (res_bad_ckpt.stdout + res_bad_ckpt.stderr)
        print("[TEST PASSED] Checkpoint mismatch correctly triggered VALIDATION FAILED error!")

        print("\nALL TEST CONVERTER ASSERTIONS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_converter()
