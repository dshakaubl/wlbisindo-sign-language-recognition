#!/usr/bin/env python3
"""
Verify resized videos against data/keypoints/meta.csv.
Counts frames using both:
1. decord.VideoReader (len(vr))
2. PyAV full decode (iterating container.decode(video=0))

Compares with n_frames from meta.csv.
Reports match/mismatch per reader and exits with an error code if any mismatch is found.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd


def verify_single_video(task: Tuple[str, int]) -> Dict[str, Any]:
    """
    Verify a single video with decord and PyAV.
    task: (video_path_str, expected_frames)
    """
    video_path_str, expected_frames = task
    video_path = Path(video_path_str)
    video_id = video_path.stem

    res = {
        "video_id": video_id,
        "expected": expected_frames,
        "decord_frames": None,
        "pyav_frames": None,
        "decord_match": False,
        "pyav_match": False,
        "error": None
    }

    if not video_path.exists():
        res["error"] = f"File not found: {video_path}"
        return res

    # 1. Test with decord
    try:
        import decord
        # Use CPU bridge
        decord.bridge.set_bridge("native")
        vr = decord.VideoReader(str(video_path))
        decord_len = len(vr)
        res["decord_frames"] = decord_len
        res["decord_match"] = (decord_len == expected_frames)
    except Exception as e:
        res["error"] = f"Decord error: {e}"

    # 2. Test with PyAV (full frame decode)
    try:
        import av
        container = av.open(str(video_path))
        av_count = 0
        for _ in container.decode(video=0):
            av_count += 1
        container.close()
        res["pyav_frames"] = av_count
        res["pyav_match"] = (av_count == expected_frames)
    except Exception as e:
        err_msg = f"PyAV error: {e}"
        res["error"] = f"{res['error']}; {err_msg}" if res["error"] else err_msg

    return res


def main():
    parser = argparse.ArgumentParser(description="Verify video frames against meta.csv using Decord and PyAV.")
    parser.add_argument("--videos-dir", type=str, default="data/videos_256", help="Directory of resized videos.")
    parser.add_argument("--meta-csv", type=str, default="data/keypoints/meta.csv", help="Path to meta.csv.")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of worker processes.")
    parser.add_argument("--video-ids", type=str, nargs="*", default=None, help="Specific video IDs to verify.")
    args = parser.parse_args()

    videos_dir = Path(args.videos_dir)
    meta_csv = Path(args.meta_csv)

    if not meta_csv.exists():
        print(f"[ERROR] meta.csv not found at {meta_csv}")
        sys.exit(1)

    df_meta = pd.read_csv(meta_csv)
    meta_dict = dict(zip(df_meta["video_id"], df_meta["n_frames"]))

    # Find videos
    if args.video_ids:
        target_ids = []
        for item in args.video_ids:
            for vid in item.replace(",", " ").split():
                target_ids.append(vid.replace(".mp4", ""))
        video_files = [videos_dir / f"{vid}.mp4" for vid in target_ids]
    else:
        video_files = sorted(list(videos_dir.glob("*.mp4")))

    if not video_files:
        print(f"[ERROR] No video files found in {videos_dir}")
        sys.exit(1)

    tasks = []
    missing_meta = []
    for vf in video_files:
        vid = vf.stem
        if vid in meta_dict:
            tasks.append((str(vf), int(meta_dict[vid])))
        else:
            missing_meta.append(vid)

    if missing_meta:
        print(f"[WARNING] {len(missing_meta)} videos not found in {meta_csv}: {missing_meta[:5]}")

    print(f"Verifying {len(tasks)} videos using Decord and PyAV (workers={args.num_workers})...")
    start_time = time.time()

    decord_matches = 0
    decord_mismatches = 0
    pyav_matches = 0
    pyav_mismatches = 0
    mismatch_details = []

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {executor.submit(verify_single_video, t): t[0] for t in tasks}
        total = len(futures)
        completed = 0

        for fut in as_completed(futures):
            res = fut.result()
            completed += 1

            d_ok = res["decord_match"]
            a_ok = res["pyav_match"]

            if d_ok:
                decord_matches += 1
            else:
                decord_mismatches += 1

            if a_ok:
                pyav_matches += 1
            else:
                pyav_mismatches += 1

            if not (d_ok and a_ok):
                mismatch_details.append(res)
                print(
                    f"[MISMATCH] {res['video_id']}: expected={res['expected']}, "
                    f"decord={res['decord_frames']} ({'OK' if d_ok else 'FAIL'}), "
                    f"pyav={res['pyav_frames']} ({'OK' if a_ok else 'FAIL'}), "
                    f"error={res['error']}"
                )
            else:
                if completed % 100 == 0 or completed == total:
                    print(
                        f"Progress: [{completed}/{total}] "
                        f"Decord OK: {decord_matches}/{completed}, "
                        f"PyAV OK: {pyav_matches}/{completed}"
                    )

    duration = time.time() - start_time
    print(f"\n================ Verification Summary ================")
    print(f"Total videos checked : {len(tasks)}")
    print(f"Decord matches       : {decord_matches} / {len(tasks)} ({decord_matches/len(tasks)*100:.2f}%)")
    print(f"Decord mismatches    : {decord_mismatches}")
    print(f"PyAV matches         : {pyav_matches} / {len(tasks)} ({pyav_matches/len(tasks)*100:.2f}%)")
    print(f"PyAV mismatches      : {pyav_mismatches}")
    print(f"Time taken           : {duration:.2f}s")
    print(f"======================================================")

    if decord_mismatches > 0 or pyav_mismatches > 0 or mismatch_details:
        print(f"\n[FAILED] Detected {len(mismatch_details)} video(s) with frame count mismatch!")
        sys.exit(1)
    else:
        print("\n[PASSED] All verified videos have EXACT frame count matching meta.csv on both Decord and PyAV!")
        sys.exit(0)


if __name__ == "__main__":
    main()
