#!/usr/bin/env python3
"""
Unit test and dry-run verification for MMAction2 config split selection.
Tests:
1. Missing SPLIT env var raises ValueError.
2. Invalid SPLIT env var (e.g. 'B99', 'invalid') raises ValueError.
3. For all valid splits (A, B1, B2, B3, B4, B5):
   Verifies that ann_file_train, ann_file_val, and ann_file_test resolve strictly
   to data/mmaction_ann/{SPLIT}_{train,val,test}.txt.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "mmaction" / "mvit_s_wlbisindo.py"

VALID_SPLITS = ["A", "B1", "B2", "B3", "B4", "B5"]


def load_config_dict(split_val=None):
    if split_val is None:
        if "SPLIT" in os.environ:
            del os.environ["SPLIT"]
    else:
        os.environ["SPLIT"] = split_val

    # Read config file lines excluding _base_ list
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    # Exclude _base_ = [...] block so we can evaluate standalone without mmengine installed locally
    lines = content.splitlines()
    filtered_lines = []
    in_base = False
    for line in lines:
        if line.strip().startswith("_base_"):
            in_base = True
            continue
        if in_base:
            if "]" in line:
                in_base = False
            continue
        filtered_lines.append(line)

    code = "\n".join(filtered_lines)
    namespace = {}
    exec(code, namespace)
    return namespace


def test_missing_split():
    print("Testing missing SPLIT environment variable...")
    try:
        load_config_dict(None)
        raise AssertionError("Expected ValueError when SPLIT is missing, but succeeded!")
    except ValueError as e:
        print(f"  [PASSED] Caught expected error: {e}")


def test_invalid_split():
    print("\nTesting invalid SPLIT environment variable...")
    for bad in ["B6", "B99", "C1", "abc"]:
        try:
            load_config_dict(bad)
            raise AssertionError(f"Expected ValueError for SPLIT='{bad}', but succeeded!")
        except ValueError as e:
            print(f"  [PASSED] Caught expected error for '{bad}': {e}")


def test_valid_splits_dry_run():
    print("\nTesting all valid splits dry-run (A, B1..B5):")
    results = []
    for s in VALID_SPLITS:
        ns = load_config_dict(s)
        tr = ns["ann_file_train"]
        va = ns["ann_file_val"]
        te = ns["ann_file_test"]

        assert tr == f"data/mmaction_ann/{s}_train.txt", f"Mismatch train ann: {tr}"
        assert va == f"data/mmaction_ann/{s}_val.txt", f"Mismatch val ann: {va}"
        assert te == f"data/mmaction_ann/{s}_test.txt", f"Mismatch test ann: {te}"

        # Verify annotation files exist on disk
        tr_path = REPO_ROOT / tr
        va_path = REPO_ROOT / va
        te_path = REPO_ROOT / te
        assert tr_path.exists(), f"File does not exist: {tr_path}"
        assert va_path.exists(), f"File does not exist: {va_path}"
        assert te_path.exists(), f"File does not exist: {te_path}"

        lines_tr = len(tr_path.read_text(encoding="utf-8").strip().splitlines())
        lines_va = len(va_path.read_text(encoding="utf-8").strip().splitlines())
        lines_te = len(te_path.read_text(encoding="utf-8").strip().splitlines())

        results.append({
            "split": s,
            "ann_file_train": tr,
            "lines_train": lines_tr,
            "ann_file_val": va,
            "lines_val": lines_va,
            "ann_file_test": te,
            "lines_test": lines_te,
            "total_lines": lines_tr + lines_va + lines_te
        })
        print(f"  [OK] Split {s:<2} -> Train: {tr} ({lines_tr:4d} lines) | Val: {va} ({lines_va:4d} lines) | Test: {te} ({lines_te:4d} lines) | Total: {lines_tr+lines_va+lines_te}")

    return results


if __name__ == "__main__":
    test_missing_split()
    test_invalid_split()
    results = test_valid_splits_dry_run()
    print("\nALL SPLIT TESTS PASSED SUCCESSFULLY!")
