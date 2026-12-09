"""
Verifikasi CSV SSF terhadap CSV Asli (Tahap 12).

Memeriksa:
1. Jumlah baris dan urutan video_id sama persis.
2. Titik TUBUH identik 100% antara CSV asli dan SSF.
3. Titik TANGAN identik 100% pada frame yang tidak tersaring.
4. Pada frame tersaring, 21 titik tangan bernilai 0.0.
5. Jumlah frame tersaring dan persentase cocok dengan filter_stats.json.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

BODY_IDENTIFIERS = [
    "nose", "neck", "rightEye", "leftEye", "rightEar", "leftEar",
    "rightShoulder", "leftShoulder", "rightElbow", "leftElbow",
    "rightWrist", "leftWrist"
]

HAND_IDENTIFIERS = [
    "wrist", "indexTip", "indexDIP", "indexPIP", "indexMCP",
    "middleTip", "middleDIP", "middlePIP", "middleMCP",
    "ringTip", "ringDIP", "ringPIP", "ringMCP",
    "littleTip", "littleDIP", "littlePIP", "littleMCP",
    "thumbTip", "thumbIP", "thumbMP", "thumbCMC"
]


def verify_all():
    print("=" * 80)
    print("VERIFIKASI DATASET CSV SSF TERHADAP CSV ASLI (36 KOMBINASI)")
    print("=" * 80)

    stats_file = REPO_ROOT / "data" / "csv_ssf" / "filter_stats.json"
    with open(stats_file, "r", encoding="utf-8") as f:
        filter_stats = json.load(f)

    splits = ["A", "B1", "B2", "B3", "B4", "B5"]
    models = ["spoter", "siformer"]
    subsets = ["train", "val", "test"]

    records = []

    body_cols = []
    for b in BODY_IDENTIFIERS:
        body_cols.append(f"{b}_X")
        body_cols.append(f"{b}_Y")

    lh_cols = []
    for h in HAND_IDENTIFIERS:
        lh_cols.append(f"{h}_left_X")
        lh_cols.append(f"{h}_left_Y")

    rh_cols = []
    for h in HAND_IDENTIFIERS:
        rh_cols.append(f"{h}_right_X")
        rh_cols.append(f"{h}_right_Y")

    for sp in splits:
        for subset in subsets:
            split_subset_key = f"{sp}_{subset}"
            ref_stat = filter_stats.get(split_subset_key, {})

            for model in models:
                orig_csv = REPO_ROOT / "data" / "csv" / model / f"{sp}_{subset}.csv"
                ssf_csv = REPO_ROOT / "data" / "csv_ssf" / model / f"{sp}_{subset}.csv"

                assert orig_csv.exists(), f"Missing orig CSV: {orig_csv}"
                assert ssf_csv.exists(), f"Missing ssf CSV: {ssf_csv}"

                df_orig = pd.read_csv(orig_csv)
                df_ssf = pd.read_csv(ssf_csv)

                # 1. Jumlah baris & urutan video_id
                n_orig = len(df_orig)
                n_ssf = len(df_ssf)
                assert n_orig == n_ssf, f"Row count mismatch in {model} {split_subset_key}: {n_orig} vs {n_ssf}"

                vids_orig = df_orig["video_id"].tolist()
                vids_ssf = df_ssf["video_id"].tolist()
                assert vids_orig == vids_ssf, f"video_id order mismatch in {model} {split_subset_key}"

                labels_orig = df_orig["labels"].tolist()
                labels_ssf = df_ssf["labels"].tolist()
                assert labels_orig == labels_ssf, f"labels mismatch in {model} {split_subset_key}"

                signers_orig = df_orig["signer_id"].tolist()
                signers_ssf = df_ssf["signer_id"].tolist()
                assert signers_orig == signers_ssf, f"signer_id mismatch in {model} {split_subset_key}"

                # 2. Verifikasi koordinat
                body_mismatches = 0
                hand_unfiltered_mismatches = 0
                hand_filtered_nonzeros = 0

                tot_lh_present_frames = 0
                tot_rh_present_frames = 0
                filt_lh_frames = 0
                filt_rh_frames = 0
                changed_videos_count = 0

                for i in range(n_orig):
                    vid_changed = False

                    # Body verification
                    for col in body_cols:
                        arr_orig = json.loads(df_orig.at[i, col])
                        arr_ssf = json.loads(df_ssf.at[i, col])
                        assert len(arr_orig) == len(arr_ssf), f"Length mismatch in {col} row {i}"
                        if arr_orig != arr_ssf:
                            body_mismatches += 1

                    # Hand arrays: shape (21, T) for X and Y
                    # Left hand
                    orig_lh_x = [json.loads(df_orig.at[i, f"{h}_left_X"]) for h in HAND_IDENTIFIERS]
                    orig_lh_y = [json.loads(df_orig.at[i, f"{h}_left_Y"]) for h in HAND_IDENTIFIERS]
                    ssf_lh_x = [json.loads(df_ssf.at[i, f"{h}_left_X"]) for h in HAND_IDENTIFIERS]
                    ssf_lh_y = [json.loads(df_ssf.at[i, f"{h}_left_Y"]) for h in HAND_IDENTIFIERS]

                    n_frames_t = len(orig_lh_x[0])

                    # Check each frame for left hand
                    for t in range(n_frames_t):
                        # Wrist in orig
                        wrist_x_orig = orig_lh_x[0][t]
                        wrist_y_orig = orig_lh_y[0][t]
                        wrist_x_ssf = ssf_lh_x[0][t]
                        wrist_y_ssf = ssf_lh_y[0][t]

                        was_present = (wrist_x_orig > 0.0 or wrist_y_orig > 0.0)
                        if was_present:
                            tot_lh_present_frames += 1

                        is_filtered = (was_present and wrist_x_ssf == 0.0 and wrist_y_ssf == 0.0)

                        if is_filtered:
                            filt_lh_frames += 1
                            vid_changed = True
                            # All 21 landmarks must be 0.0
                            for k in range(21):
                                if ssf_lh_x[k][t] != 0.0 or ssf_lh_y[k][t] != 0.0:
                                    hand_filtered_nonzeros += 1
                        else:
                            # Must match orig exactly
                            for k in range(21):
                                if ssf_lh_x[k][t] != orig_lh_x[k][t] or ssf_lh_y[k][t] != orig_lh_y[k][t]:
                                    hand_unfiltered_mismatches += 1

                    # Right hand
                    orig_rh_x = [json.loads(df_orig.at[i, f"{h}_right_X"]) for h in HAND_IDENTIFIERS]
                    orig_rh_y = [json.loads(df_orig.at[i, f"{h}_right_Y"]) for h in HAND_IDENTIFIERS]
                    ssf_rh_x = [json.loads(df_ssf.at[i, f"{h}_right_X"]) for h in HAND_IDENTIFIERS]
                    ssf_rh_y = [json.loads(df_ssf.at[i, f"{h}_right_Y"]) for h in HAND_IDENTIFIERS]

                    for t in range(n_frames_t):
                        wrist_x_orig = orig_rh_x[0][t]
                        wrist_y_orig = orig_rh_y[0][t]
                        wrist_x_ssf = ssf_rh_x[0][t]
                        wrist_y_ssf = ssf_rh_y[0][t]

                        was_present = (wrist_x_orig > 0.0 or wrist_y_orig > 0.0)
                        if was_present:
                            tot_rh_present_frames += 1

                        is_filtered = (was_present and wrist_x_ssf == 0.0 and wrist_y_ssf == 0.0)

                        if is_filtered:
                            filt_rh_frames += 1
                            vid_changed = True
                            for k in range(21):
                                if ssf_rh_x[k][t] != 0.0 or ssf_rh_y[k][t] != 0.0:
                                    hand_filtered_nonzeros += 1
                        else:
                            for k in range(21):
                                if ssf_rh_x[k][t] != orig_rh_x[k][t] or ssf_rh_y[k][t] != orig_rh_y[k][t]:
                                    hand_unfiltered_mismatches += 1

                    if vid_changed:
                        changed_videos_count += 1

                # Hitung persentase
                pct_lh = round(filt_lh_frames / tot_lh_present_frames * 100.0, 2) if tot_lh_present_frames > 0 else 0.0
                pct_rh = round(filt_rh_frames / tot_rh_present_frames * 100.0, 2) if tot_rh_present_frames > 0 else 0.0

                # Cocokkan dengan filter_stats.json
                expected_changed_vids = ref_stat.get("changed_videos")
                expected_pct_lh = ref_stat.get("pct_lh_filtered")
                expected_pct_rh = ref_stat.get("pct_rh_filtered")

                stats_match = (
                    changed_videos_count == expected_changed_vids and
                    abs(pct_lh - expected_pct_lh) < 1e-2 and
                    abs(pct_rh - expected_pct_rh) < 1e-2
                )

                assert body_mismatches == 0, f"Body mismatch in {model} {split_subset_key}: {body_mismatches}"
                assert hand_unfiltered_mismatches == 0, f"Hand unfiltered mismatch in {model} {split_subset_key}"
                assert hand_filtered_nonzeros == 0, f"Filtered hand has nonzeros in {model} {split_subset_key}"
                assert stats_match, f"Stats mismatch with filter_stats.json in {model} {split_subset_key}"

                records.append({
                    "split": sp,
                    "bagian": subset,
                    "model": model,
                    "n_video": n_orig,
                    "body_identik_pct": 100.0 if body_mismatches == 0 else 0.0,
                    "tangan_unfilt_identik_pct": 100.0 if hand_unfiltered_mismatches == 0 else 0.0,
                    "video_berubah": changed_videos_count,
                    "expected_video_berubah": expected_changed_vids,
                    "frame_lh_tersaring": filt_lh_frames,
                    "pct_lh_tersaring": pct_lh,
                    "expected_pct_lh": expected_pct_lh,
                    "frame_rh_tersaring": filt_rh_frames,
                    "pct_rh_tersaring": pct_rh,
                    "expected_pct_rh": expected_pct_rh,
                    "status_verifikasi": "LOLOS (100% Cocok)"
                })

                print(f"[{sp}_{subset:5s} | {model:8s}] n={n_orig:4d} | Body: 100% | Tangan Unfilt: 100% | "
                      f"Berubah: {changed_videos_count}/{n_orig} | LH: {filt_lh_frames} ({pct_lh}%) | "
                      f"RH: {filt_rh_frames} ({pct_rh}%) -> OK")

    df_out = pd.DataFrame(records)
    out_table = REPO_ROOT / "results" / "tables" / "csv_ssf_verification.csv"
    out_table.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_table, index=False)
    print("\n" + "=" * 80)
    print(f"Verifikasi Berhasil! Tabel tersimpan di: {out_table}")
    print("=" * 80)


if __name__ == "__main__":
    verify_all()
