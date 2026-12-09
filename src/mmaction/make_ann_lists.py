#!/usr/bin/env python3
"""
Generate MMAction2 VideoDataset annotation files (<filename>.mp4 <label> per line)
from splits/*.json for splits A and B1-B5 x {train, val, test}.
Saves to data/mmaction_ann/.
Verifies line counts strictly match split JSON sample counts.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


SPLIT_NAMES = ["A", "B1", "B2", "B3", "B4", "B5"]
SUBSETS = ["train", "val", "test"]


def generate_annotation_lists(
    splits_dir: Path,
    output_dir: Path
) -> List[Dict[str, Any]]:
    """
    Read splits/*.json and generate <video_id>.mp4 <label> files.
    Returns audit records for all files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_results = []

    for split_name in SPLIT_NAMES:
        json_path = splits_dir / f"{split_name}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Split file not found: {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Group items by subset: 'train', 'val', 'test'
        grouped: Dict[str, List[Tuple[str, int]]] = {s: [] for s in SUBSETS}
        for item in data:
            v_id = item["video_id"]
            if not v_id.endswith(".mp4"):
                v_filename = f"{v_id}.mp4"
            else:
                v_filename = v_id
            label = int(item["label"])
            sub = item["split"]
            if sub in grouped:
                grouped[sub].append((v_filename, label))
            else:
                raise ValueError(f"Unknown split partition '{sub}' in {json_path}")

        for sub in SUBSETS:
            out_file = output_dir / f"{split_name}_{sub}.txt"
            items = grouped[sub]

            lines = [f"{fname} {lbl}\n" for fname, lbl in items]
            with open(out_file, "w", encoding="utf-8") as f:
                f.writelines(lines)

            # Re-read to verify line count
            with open(out_file, "r", encoding="utf-8") as f:
                re_read_lines = [line.strip() for line in f if line.strip()]

            expected_count = len(items)
            actual_count = len(re_read_lines)
            matched = (expected_count == actual_count)

            audit_results.append({
                "split": split_name,
                "subset": sub,
                "file": out_file.name,
                "expected": expected_count,
                "actual": actual_count,
                "matched": matched
            })

    return audit_results


def main():
    parser = argparse.ArgumentParser(description="Generate MMAction2 annotation list files from splits/*.json.")
    parser.add_argument("--splits-dir", type=str, default="splits", help="Directory containing split JSONs.")
    parser.add_argument("--output-dir", type=str, default="data/mmaction_ann", help="Output directory for annotation txt files.")
    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    output_dir = Path(args.output_dir)

    print(f"Generating MMAction2 annotations from {splits_dir} -> {output_dir}...")
    results = generate_annotation_lists(splits_dir, output_dir)

    print("\n" + "=" * 65)
    print(f"{'Split':<6} {'Subset':<8} {'Filename':<18} {'JSON Count':<12} {'Line Count':<12} {'Status'}")
    print("-" * 65)

    all_ok = True
    total_lines = 0
    for r in results:
        status_str = "OK" if r["matched"] else "FAIL"
        if not r["matched"]:
            all_ok = False
        total_lines += r["actual"]
        print(f"{r['split']:<6} {r['subset']:<8} {r['file']:<18} {r['expected']:<12} {r['actual']:<12} {status_str}")

    print("=" * 65)
    print(f"Total annotation files: {len(results)}")
    print(f"Total lines across all files: {total_lines}")

    if not all_ok:
        print("[ERROR] Annotation line count mismatch detected!")
        sys.exit(1)
    else:
        print("[SUCCESS] All annotation files verified with 100% exact line counts.")


if __name__ == "__main__":
    main()
