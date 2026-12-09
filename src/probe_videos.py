import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
import winreg
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Any


def find_ffprobe_executable() -> str:
    """Mencari lokasi binary ffprobe di sistem (PATH, WinGet, dsb)."""
    p = shutil.which("ffprobe")
    if p:
        return p

    # Cek dan segarkan PATH dari registry Windows
    for hkey in [winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER]:
        try:
            with winreg.OpenKey(hkey, r"Environment") as k:
                val, _ = winreg.QueryValueEx(k, "Path")
                for part in val.split(";"):
                    if part and part not in os.environ["PATH"]:
                        os.environ["PATH"] += ";" + part
        except Exception:
            pass

    p = shutil.which("ffprobe")
    if p:
        return p

    # Cek lokasi unduhan WinGet Gyan.FFmpeg
    localapp = os.environ.get("LOCALAPPDATA", "")
    if localapp:
        for match in Path(localapp).glob("Microsoft/WinGet/**/ffprobe.exe"):
            return str(match)

    return "ffprobe"


def parse_fraction_fps(val_str: Optional[str]) -> float:
    """Mengubah string rasio seperti '30/1' atau '1215/46' menjadi float."""
    if not val_str or val_str == "0/0" or val_str == "N/A":
        return 0.0
    try:
        return float(Fraction(val_str))
    except Exception:
        try:
            return float(val_str)
        except Exception:
            return 0.0


def probe_single_video(ffprobe_bin: str, video_path: Path) -> Dict[str, Any]:
    """Menjalankan ffprobe pada satu video dan mengekstrak metadatanya."""
    video_id = video_path.stem

    m = re.match(r"signer(\d+)_label(\d+)", video_id)
    signer_id = int(m.group(1)) if m else -1
    label = int(m.group(2)) if m else -1

    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,tags:stream_side_data",
        "-show_entries", "format=duration",
        "-of", "json",
        str(video_path)
    ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)
    except Exception as e:
        return {
            "video_id": video_id,
            "signer_id": signer_id,
            "label": label,
            "codec": "error",
            "width": 0,
            "height": 0,
            "rotation": 0,
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "nb_frames": 0,
            "durasi": 0.0,
            "vfr": False,
            "error": str(e)
        }

    streams = data.get("streams", [])
    if not streams:
        return {
            "video_id": video_id,
            "signer_id": signer_id,
            "label": label,
            "codec": "none",
            "width": 0,
            "height": 0,
            "rotation": 0,
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "nb_frames": 0,
            "durasi": 0.0,
            "vfr": False,
            "error": "No video stream"
        }

    st = streams[0]
    fmt = data.get("format", {})

    codec = st.get("codec_name", "unknown")
    width = int(st.get("width", 0))
    height = int(st.get("height", 0))

    # Deteksi rotasi dari metadata tags atau side_data
    rotation = 0
    tags = st.get("tags", {})
    if "rotate" in tags:
        try:
            rotation = int(float(tags["rotate"]))
        except ValueError:
            pass

    side_data_list = st.get("side_data_list", [])
    for sd in side_data_list:
        if "rotation" in sd:
            try:
                rotation = int(float(sd["rotation"]))
                break
            except ValueError:
                pass

    r_frame_rate = st.get("r_frame_rate", "0/0")
    avg_frame_rate = st.get("avg_frame_rate", "0/0")

    r_fps = parse_fraction_fps(r_frame_rate)
    avg_fps = parse_fraction_fps(avg_frame_rate)

    # VFR bernilai True jika r_frame_rate != avg_frame_rate
    vfr = bool(abs(r_fps - avg_fps) > 1e-4) or (r_frame_rate != avg_frame_rate)

    # Durasi
    dur_str = st.get("duration") or fmt.get("duration")
    try:
        durasi = round(float(dur_str), 3) if dur_str else 0.0
    except ValueError:
        durasi = 0.0

    # Jumlah frame
    nb_frames_str = st.get("nb_frames")
    if nb_frames_str and nb_frames_str != "N/A":
        try:
            nb_frames = int(nb_frames_str)
        except ValueError:
            nb_frames = round(durasi * avg_fps) if avg_fps > 0 else 0
    else:
        nb_frames = round(durasi * avg_fps) if avg_fps > 0 else 0

    return {
        "video_id": video_id,
        "signer_id": signer_id,
        "label": label,
        "codec": codec,
        "width": width,
        "height": height,
        "rotation": rotation,
        "r_frame_rate": r_frame_rate,
        "avg_frame_rate": avg_frame_rate,
        "avg_fps_numeric": avg_fps,
        "nb_frames": nb_frames,
        "durasi": durasi,
        "vfr": vfr,
        "error": None
    }


def main():
    parser = argparse.ArgumentParser(description="Probe video metadata menggunakan ffprobe")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw_videos"),
        help="Direktori video mentah (default: data/raw_videos)"
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/video_probe.csv"),
        help="Path file output CSV (default: data/video_probe.csv)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Jumlah thread worker untuk probing (default: 8)"
    )

    args = parser.parse_args()

    ffprobe_bin = find_ffprobe_executable()
    print(f"{'=' * 75}")
    print(" VIDEO PROBING MENGGUNAKAN FFPROBE")
    print(f"{'=' * 75}")
    print(f"Path binary ffprobe : {ffprobe_bin}")

    # Cek versi ffprobe
    try:
        ver_res = subprocess.run([ffprobe_bin, "-version"], capture_output=True, text=True, check=True)
        first_line = ver_res.stdout.splitlines()[0]
        print(f"Versi ffprobe       : {first_line}")
    except Exception as e:
        print(f"[ERROR] Gagal menjalankan ffprobe: {e}")
        return

    video_files = sorted(list(args.raw_dir.glob("*.mp4")))
    total_videos = len(video_files)
    print(f"Direktori video     : {args.raw_dir.resolve()}")
    print(f"Total video terdeteksi : {total_videos}")
    print(f"Output CSV          : {args.output_csv.resolve()}")
    print(f"{'=' * 75}\n")

    if total_videos == 0:
        print("[ERROR] Tidak ada berkas .mp4 ditemukan di direktori.")
        return

    print(f"Sedang mem-probe {total_videos} video secara paralel ({args.workers} workers)...")
    t0 = time.time()
    results = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_path = {
            executor.submit(probe_single_video, ffprobe_bin, p): p for p in video_files
        }
        for future in as_completed(future_to_path):
            results.append(future.result())

    elapsed = time.time() - t0
    print(f"Selesai dalam {elapsed:.2f} detik! ({total_videos / elapsed:.1f} video/detik)\n")

    # Urutkan berdasarkan video_id
    results.sort(key=lambda x: x["video_id"])

    # Tulis ke data/video_probe.csv
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_id", "signer_id", "label", "codec", "width", "height",
        "rotation", "r_frame_rate", "avg_frame_rate", "nb_frames", "durasi", "vfr"
    ]

    with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: r[k] for k in fieldnames}
            writer.writerow(row)

    print(f"Berhasil menyimpan hasil probe ke: {args.output_csv}\n")

    # Ringkasan per Penutur
    signers = sorted(list(set(r["signer_id"] for r in results)))

    print(f"{'=' * 95}")
    print(" RINGKASAN METADATA VIDEO PER PENUTUR")
    print(f"{'=' * 95}")
    header_fmt = "{:<8} | {:<5} | {:<16} | {:<10} | {:<14} | {:<8} | {:<16}"
    print(header_fmt.format("Penutur", "Total", "Rentang FPS", "VFR (Jml)", "Resolusi", "Rotasi", "Rentang Durasi (s)"))
    print(f"{'-' * 95}")

    for sid in signers:
        sub = [r for r in results if r["signer_id"] == sid]
        fps_list = [r["avg_fps_numeric"] for r in sub if r["avg_fps_numeric"] > 0]
        min_fps = min(fps_list) if fps_list else 0.0
        max_fps = max(fps_list) if fps_list else 0.0

        vfr_count = sum(1 for r in sub if r["vfr"])
        resolutions = sorted(list(set(f"{r['width']}x{r['height']}" for r in sub)))
        rotations = sorted(list(set(f"{r['rotation']}°" for r in sub)))
        durations = [r["durasi"] for r in sub if r["durasi"] > 0]
        min_dur = min(durations) if durations else 0.0
        max_dur = max(durations) if durations else 0.0

        fps_range_str = f"{min_fps:.1f} - {max_fps:.1f}"
        dur_range_str = f"{min_dur:.2f}s - {max_dur:.2f}s"
        res_str = ", ".join(resolutions)
        rot_str = ", ".join(rotations)

        print(header_fmt.format(
            f"Signer {sid}",
            len(sub),
            fps_range_str,
            f"{vfr_count} ({vfr_count/len(sub)*100:.1f}%)",
            res_str,
            rot_str,
            dur_range_str
        ))

    print(f"{'=' * 95}\n")


if __name__ == "__main__":
    main()
