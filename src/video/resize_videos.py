#!/usr/bin/env python3
"""
Resize videos so the shorter side is 256 px while preserving aspect ratio,
ensuring even dimensions (divisible by 2), encoded with libx264 CRF 18, no audio.

Strictly preserves frames identical to MediaPipe keypoint extraction:
- ffmpeg 4.4: -vsync passthrough (or -fps_mode passthrough on newer ffmpeg)
- honors edit lists (-ignore_editlist 0)
- does not alter frame rate / timestamps
- parallel execution (default 5 workers)
- resumable (skips already processed videos)
- logs errors per video
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any


def find_ffmpeg_executable() -> str:
    """Find ffmpeg binary in PATH or Windows-specific locations."""
    p = shutil.which("ffmpeg")
    if p:
        return p

    # Check Windows WinGet location if on Windows
    localapp = os.environ.get("LOCALAPPDATA", "")
    if localapp:
        for match in Path(localapp).glob("Microsoft/WinGet/**/ffmpeg.exe"):
            return str(match)

    return "ffmpeg"


def detect_passthrough_flag(ffmpeg_bin: str) -> List[str]:
    """
    Detect whether ffmpeg accepts -vsync passthrough (ffmpeg 4.4 on server)
    or -fps_mode passthrough (ffmpeg >= 5.1).
    """
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-vsync", "passthrough", "-h"],
            capture_output=True,
            text=True
        )
        if res.returncode == 0:
            return ["-vsync", "passthrough"]
    except Exception:
        pass
    return ["-fps_mode", "passthrough"]


def resize_single_video(task: Tuple[str, str, str, List[str], int, bool]) -> Dict[str, Any]:
    """
    Worker function to resize one video.
    task: (video_path, output_path, ffmpeg_bin, passthrough_flag, crf, force)
    """
    video_path_str, out_path_str, ffmpeg_bin, passthrough_flag, crf, force = task
    video_path = Path(video_path_str)
    out_path = Path(out_path_str)
    video_id = video_path.stem

    if out_path.exists() and not force:
        if out_path.stat().st_size > 1024:
            return {
                "video_id": video_id,
                "status": "skipped",
                "message": "Already exists and valid size."
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_out = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")

    # Scale filter: short side to 256, keep aspect ratio, both dimensions even
    # If iw >= ih (landscape): width=-2, height=256
    # If iw < ih (portrait): width=256, height=-2
    scale_filter = "scale='if(gte(iw,ih),-2,256)':'if(gte(iw,ih),256,-2)'"

    # Command:
    # ffmpeg -y -ignore_editlist 0 -i <input> -vf <scale> <passthrough_flag> -c:v libx264 -crf <crf> -preset medium -an <output>
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ignore_editlist", "0",
        "-i", str(video_path),
        "-vf", scale_filter,
    ]
    cmd.extend(passthrough_flag)
    cmd.extend([
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-an",
        str(temp_out)
    ])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if temp_out.exists():
                temp_out.unlink()
            return {
                "video_id": video_id,
                "status": "error",
                "message": f"FFmpeg returned code {proc.returncode}: {proc.stderr[-500:] if proc.stderr else ''}"
            }

        # Atomic rename
        if temp_out.exists():
            if out_path.exists():
                out_path.unlink()
            temp_out.rename(out_path)

        return {
            "video_id": video_id,
            "status": "ok",
            "message": "Successfully resized"
        }
    except Exception as e:
        if temp_out.exists():
            try:
                temp_out.unlink()
            except Exception:
                pass
        return {
            "video_id": video_id,
            "status": "error",
            "message": str(e)
        }


def main():
    parser = argparse.ArgumentParser(description="Resize videos to short edge 256px preserving frames.")
    parser.add_argument("--input-dir", type=str, default="data/raw_videos", help="Directory containing raw videos.")
    parser.add_argument("--output-dir", type=str, default="data/videos_256", help="Directory to save resized videos.")
    parser.add_argument("--num-workers", type=int, default=5, help="Number of parallel processes.")
    parser.add_argument("--ffmpeg-bin", type=str, default=None, help="Path to ffmpeg executable.")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF value (default: 18).")
    parser.add_argument("--video-ids", type=str, nargs="*", default=None, help="Specific video IDs to process.")
    parser.add_argument("--force", action="store_true", help="Force re-encode even if output exists.")
    parser.add_argument("--error-log", type=str, default=None, help="Path to save error log JSON.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = args.ffmpeg_bin or find_ffmpeg_executable()
    print(f"Using ffmpeg executable: {ffmpeg_bin}")

    passthrough_flag = detect_passthrough_flag(ffmpeg_bin)
    print(f"Detected passthrough flag: {' '.join(passthrough_flag)}")

    # Collect video files
    all_videos = sorted(list(input_dir.glob("*.mp4")))
    if not all_videos:
        print(f"No .mp4 files found in {input_dir}")
        sys.exit(1)

    if args.video_ids:
        target_ids = set()
        for v in args.video_ids:
            for item in v.replace(",", " ").split():
                target_ids.add(item.replace(".mp4", ""))
        all_videos = [v for v in all_videos if v.stem in target_ids]
        print(f"Filtered to {len(all_videos)} specific videos: {sorted(list(target_ids))}")

    print(f"Total videos to process: {len(all_videos)}")
    tasks = [
        (str(v), str(output_dir / v.name), ffmpeg_bin, passthrough_flag, args.crf, args.force)
        for v in all_videos
    ]

    start_time = time.time()
    ok_count = 0
    skipped_count = 0
    error_list = []

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {executor.submit(resize_single_video, t): t[0] for t in tasks}
        total = len(futures)
        completed = 0

        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            status = res["status"]
            if status == "ok":
                ok_count += 1
            elif status == "skipped":
                skipped_count += 1
            else:
                error_list.append(res)
                print(f"[ERROR] {res['video_id']}: {res['message']}")

            if completed % 50 == 0 or completed == total:
                elapsed = time.time() - start_time
                print(f"Progress: [{completed}/{total}] ok={ok_count}, skipped={skipped_count}, errors={len(error_list)} ({elapsed:.1f}s)")

    duration = time.time() - start_time
    print(f"\nResize complete in {duration:.2f}s:")
    print(f"  Processed (OK): {ok_count}")
    print(f"  Skipped (existing): {skipped_count}")
    print(f"  Errors: {len(error_list)}")

    if args.error_log or error_list:
        err_file = Path(args.error_log) if args.error_log else output_dir.parent / "resize_errors.json"
        with open(err_file, "w", encoding="utf-8") as f:
            json.dump(error_list, f, indent=2)
        if error_list:
            print(f"Errors saved to {err_file}")
            sys.exit(1)


if __name__ == "__main__":
    main()
