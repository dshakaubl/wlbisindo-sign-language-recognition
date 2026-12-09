import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np

# Urutan identifikasi tubuh (12 titik)
BODY_IDENTIFIERS = [
    "nose",
    "neck",
    "rightEye",
    "leftEye",
    "rightEar",
    "leftEar",
    "rightShoulder",
    "leftShoulder",
    "rightElbow",
    "leftElbow",
    "rightWrist",
    "leftWrist"
]

# Urutan identifikasi tangan (21 titik)
HAND_IDENTIFIERS = [
    "wrist",
    "indexTip",
    "indexDIP",
    "indexPIP",
    "indexMCP",
    "middleTip",
    "middleDIP",
    "middlePIP",
    "middleMCP",
    "ringTip",
    "ringDIP",
    "ringPIP",
    "ringMCP",
    "littleTip",
    "littleDIP",
    "littlePIP",
    "littleMCP",
    "thumbTip",
    "thumbIP",
    "thumbMP",
    "thumbCMC"
]


def interpolate_hand_points(kp_hand: np.ndarray, present_hand: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Melakukan interpolasi linear per titik untuk celah tidak terdeteksi di tengah video
    yang panjangnya <= 5 frame dan diapit frame terdeteksi.
    Celah di awal/akhir atau > 5 frame tetap 0.0.

    kp_hand: (T, 21, 2)
    present_hand: (T,) bool
    Return:
    - interpolated_kp: (T, 21, 2)
    - total_interpolated_frames: int
    """
    T = len(present_hand)
    interp_kp = kp_hand.copy()
    interp_frames_count = 0

    in_gap = False
    start_gap = -1

    for t in range(T):
        if not present_hand[t]:
            if not in_gap:
                in_gap = True
                start_gap = t
        else:
            if in_gap:
                in_gap = False
                end_gap = t - 1
                gap_len = end_gap - start_gap + 1
                # Celah diapit frame terdeteksi: start_gap > 0 dan t < T
                if start_gap > 0 and gap_len <= 5:
                    prev_t = start_gap - 1
                    next_t = t
                    for k in range(1, gap_len + 1):
                        cur_t = start_gap + k - 1
                        weight = k / (gap_len + 1)
                        interp_kp[cur_t] = interp_kp[prev_t] + weight * (interp_kp[next_t] - interp_kp[prev_t])
                    interp_frames_count += gap_len

    return interp_kp, interp_frames_count


def process_keypoint_file(npz_path: Path) -> Dict[str, Any]:
    """
    Membaca satu file .npz, mengaplikasikan interpolasi pada tangan,
    dan menghasilkan dictionary koordinat per titik.
    """
    data = np.load(npz_path)
    kp = data["kp"]          # (T, 54, 2)
    present = data["present"]  # (T, 3)

    T = kp.shape[0]

    # Tubuh (12 titik: indeks 0..11) tidak diinterpolasi
    body_kp = kp[:, 0:12, :]

    # Tangan kiri (21 titik: indeks 12..32)
    lh_kp, lh_interp_cnt = interpolate_hand_points(kp[:, 12:33, :], present[:, 1])

    # Tangan kanan (21 titik: indeks 33..53)
    rh_kp, rh_interp_cnt = interpolate_hand_points(kp[:, 33:54, :], present[:, 2])

    video_id = npz_path.stem
    m = re.match(r"signer(\d+)_label(\d+)", video_id)
    signer_id = int(m.group(1)) if m else -1
    label = int(m.group(2)) if m else -1

    # Format cell list per titik (float rounded to 6 decimal places)
    cells_spoter = {}
    cells_siformer = {}

    # 1. Body
    for idx, name in enumerate(BODY_IDENTIFIERS):
        x_vals = [round(float(v), 6) for v in body_kp[:, idx, 0]]
        y_vals = [round(float(v), 6) for v in body_kp[:, idx, 1]]

        cells_spoter[f"{name}_X"] = json.dumps(x_vals)
        cells_spoter[f"{name}_Y"] = json.dumps(y_vals)

        # Siformer zero-padded to 204
        x_pad = x_vals + [0.0] * (204 - T)
        y_pad = y_vals + [0.0] * (204 - T)
        cells_siformer[f"{name}_X"] = json.dumps(x_pad)
        cells_siformer[f"{name}_Y"] = json.dumps(y_pad)

    # 2. Left Hand
    for idx, name in enumerate(HAND_IDENTIFIERS):
        x_vals = [round(float(v), 6) for v in lh_kp[:, idx, 0]]
        y_vals = [round(float(v), 6) for v in lh_kp[:, idx, 1]]

        cells_spoter[f"{name}_left_X"] = json.dumps(x_vals)
        cells_spoter[f"{name}_left_Y"] = json.dumps(y_vals)

        x_pad = x_vals + [0.0] * (204 - T)
        y_pad = y_vals + [0.0] * (204 - T)
        cells_siformer[f"{name}_left_X"] = json.dumps(x_pad)
        cells_siformer[f"{name}_left_Y"] = json.dumps(y_pad)

    # 3. Right Hand
    for idx, name in enumerate(HAND_IDENTIFIERS):
        x_vals = [round(float(v), 6) for v in rh_kp[:, idx, 0]]
        y_vals = [round(float(v), 6) for v in rh_kp[:, idx, 1]]

        cells_spoter[f"{name}_right_X"] = json.dumps(x_vals)
        cells_spoter[f"{name}_right_Y"] = json.dumps(y_vals)

        x_pad = x_vals + [0.0] * (204 - T)
        y_pad = y_vals + [0.0] * (204 - T)
        cells_siformer[f"{name}_right_X"] = json.dumps(x_pad)
        cells_siformer[f"{name}_right_Y"] = json.dumps(y_pad)

    return {
        "video_id": video_id,
        "signer_id": signer_id,
        "labels": label,
        "n_frames": T,
        "lh_interp_frames": lh_interp_cnt,
        "rh_interp_frames": rh_interp_cnt,
        "spoter_cells": cells_spoter,
        "siformer_cells": cells_siformer
    }


def get_csv_columns() -> List[str]:
    """Menghasilkan daftar 111 nama kolom sesuai format yang diharapkan SPOTER/Siformer."""
    cols = ["video_id", "signer_id", "labels"]
    for name in BODY_IDENTIFIERS:
        cols.append(f"{name}_X")
        cols.append(f"{name}_Y")
    for name in HAND_IDENTIFIERS:
        cols.append(f"{name}_left_X")
        cols.append(f"{name}_left_Y")
    for name in HAND_IDENTIFIERS:
        cols.append(f"{name}_right_X")
        cols.append(f"{name}_right_Y")
    return cols


def main():
    parser = argparse.ArgumentParser(description="Build CSV dataset for SPOTER and Siformer")
    parser.add_argument(
        "--keypoints-dir",
        type=Path,
        default=Path("data/keypoints"),
        help="Direktori berisi file .npz"
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("splits"),
        help="Direktori berisi split JSON (A, B1..B5)"
    )
    parser.add_argument(
        "--output-csv-dir",
        type=Path,
        default=Path("data/csv"),
        help="Direktori output CSV"
    )

    args = parser.parse_args()

    print(f"{'=' * 75}")
    print(" PEMBUATAN DATASET CSV (SPOTER & SIFORMER)")
    print(f"{'=' * 75}")
    print(f"Direktori keypoints : {args.keypoints_dir.resolve()}")
    print(f"Direktori splits    : {args.splits_dir.resolve()}")
    print(f"Direktori output    : {args.output_csv_dir.resolve()}")
    print(f"{'=' * 75}\n")

    spoter_dir = args.output_csv_dir / "spoter"
    siformer_dir = args.output_csv_dir / "siformer"
    spoter_dir.mkdir(parents=True, exist_ok=True)
    siformer_dir.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(list(args.keypoints_dir.glob("*.npz")))
    print(f"Memproses {len(npz_files)} file .npz...")

    # Memproses seluruh video ke memory cache
    video_data_cache = {}
    interp_report_rows = []

    for idx, npz_path in enumerate(npz_files, 1):
        processed = process_keypoint_file(npz_path)
        vid = processed["video_id"]
        video_data_cache[vid] = processed

        interp_report_rows.append({
            "video_id": vid,
            "signer_id": processed["signer_id"],
            "label": processed["labels"],
            "n_frames": processed["n_frames"],
            "left_hand_interp_frames": processed["lh_interp_frames"],
            "right_hand_interp_frames": processed["rh_interp_frames"]
        })

    # Simpan data/csv/interp_report.csv
    report_csv_path = args.output_csv_dir / "interp_report.csv"
    with open(report_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "video_id", "signer_id", "label", "n_frames",
            "left_hand_interp_frames", "right_hand_interp_frames"
        ])
        writer.writeheader()
        writer.writerows(interp_report_rows)

    print(f"Laporan interpolasi tersimpan di: {report_csv_path}")

    # Hitung ringkasan interpolasi
    tot_lh_interp = sum(r["left_hand_interp_frames"] for r in interp_report_rows)
    tot_rh_interp = sum(r["right_hand_interp_frames"] for r in interp_report_rows)
    vids_with_lh = sum(1 for r in interp_report_rows if r["left_hand_interp_frames"] > 0)
    vids_with_rh = sum(1 for r in interp_report_rows if r["right_hand_interp_frames"] > 0)
    print(f"Total frame tangan kiri diinterpolasi : {tot_lh_interp} (pada {vids_with_lh} video)")
    print(f"Total frame tangan kanan diinterpolasi: {tot_rh_interp} (pada {vids_with_rh} video)\n")

    # Kolom CSV
    columns = get_csv_columns()

    # Split yang diproses: A, B1..B5
    split_names = ["A", "B1", "B2", "B3", "B4", "B5"]

    print("Membuat file CSV per split (A, B1..B5) × (train, val, test)...")
    for s_name in split_names:
        split_file = args.splits_dir / f"{s_name}.json"
        if not split_file.exists():
            print(f"[PERINGATAN] {split_file} tidak ditemukan, lewati.")
            continue

        with open(split_file, "r", encoding="utf-8") as f:
            split_entries = json.load(f)

        grouped_by_subset = {"train": [], "val": [], "test": []}
        for item in split_entries:
            sub = item["split"]
            grouped_by_subset[sub].append(item["video_id"])

        for subset_name, vids in grouped_by_subset.items():
            # 1. SPOTER version
            spoter_file = spoter_dir / f"{s_name}_{subset_name}.csv"
            with open(spoter_file, "w", encoding="utf-8", newline="") as f_sp:
                writer_sp = csv.DictWriter(f_sp, fieldnames=columns)
                writer_sp.writeheader()
                for vid in vids:
                    rec = video_data_cache[vid]
                    row_dict = {
                        "video_id": vid,
                        "signer_id": rec["signer_id"],
                        "labels": rec["labels"],
                        **rec["spoter_cells"]
                    }
                    writer_sp.writerow(row_dict)

            # 2. Siformer version
            siformer_file = siformer_dir / f"{s_name}_{subset_name}.csv"
            with open(siformer_file, "w", encoding="utf-8", newline="") as f_si:
                writer_si = csv.DictWriter(f_si, fieldnames=columns)
                writer_si.writeheader()
                for vid in vids:
                    rec = video_data_cache[vid]
                    row_dict = {
                        "video_id": vid,
                        "signer_id": rec["signer_id"],
                        "labels": rec["labels"],
                        **rec["siformer_cells"]
                    }
                    writer_si.writerow(row_dict)

        print(f"  - Split {s_name}: Selesai! (train: {len(grouped_by_subset['train'])}, val: {len(grouped_by_subset['val'])}, test: {len(grouped_by_subset['test'])})")

    print(f"\n{'=' * 75}")
    print(" SELURUH CSV DATASET BERHASIL DIBUAT DENGAN SUKSES!")
    print(f"{'=' * 75}\n")


if __name__ == "__main__":
    main()
