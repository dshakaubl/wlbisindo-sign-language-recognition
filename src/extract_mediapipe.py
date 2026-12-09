import argparse
import csv
import multiprocessing as mp_proc
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np

# Urutan landmark tubuh (12 titik):
# nose=0, neck=avg(11,12), rightEye=5, leftEye=2, rightEar=8, leftEar=7,
# rightShoulder=12, leftShoulder=11, rightElbow=14, leftElbow=13, rightWrist=16, leftWrist=15
BODY_INDICES = [0, "neck", 5, 2, 8, 7, 12, 11, 14, 13, 16, 15]

# Urutan landmark tangan (21 titik) sesuai urutan repo:
# wrist, indexTip, indexDIP, indexPIP, indexMCP, middleTip, middleDIP, middlePIP, middleMCP,
# ringTip, ringDIP, ringPIP, ringMCP, littleTip, littleDIP, littlePIP, littleMCP,
# thumbTip, thumbIP, thumbMP, thumbCMC
HAND_ORDER_INDICES = [0, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 4, 3, 2, 1]

# Global worker instance
_worker_holistic = None


def init_worker():
    """Inisialisasi instance MediaPipe Holistic di setiap proses worker."""
    global _worker_holistic
    import mediapipe as mp
    _worker_holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def extract_frame_landmarks(results) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ekstrak 54 titik (12 tubuh + 21 tangan kiri + 21 tangan kanan) dari hasil MediaPipe.
    Output:
    - kp_frame: array float32 (54, 2)
    - present_frame: array bool (3,) -> [pose_ok, lh_ok, rh_ok]
    """
    kp = np.zeros((54, 2), dtype=np.float32)
    present = np.zeros(3, dtype=bool)

    # 1. Tubuh (12 titik)
    if results.pose_landmarks:
        present[0] = True
        plms = results.pose_landmarks.landmark

        # nose (0)
        kp[0] = [plms[0].x, plms[0].y]

        # neck: rata-rata bahu kiri (11) dan bahu kanan (12)
        neck_x = (plms[11].x + plms[12].x) / 2.0
        neck_y = (plms[11].y + plms[12].y) / 2.0
        kp[1] = [neck_x, neck_y]

        # rightEye (5)
        kp[2] = [plms[5].x, plms[5].y]
        # leftEye (2)
        kp[3] = [plms[2].x, plms[2].y]
        # rightEar (8)
        kp[4] = [plms[8].x, plms[8].y]
        # leftEar (7)
        kp[5] = [plms[7].x, plms[7].y]
        # rightShoulder (12)
        kp[6] = [plms[12].x, plms[12].y]
        # leftShoulder (11)
        kp[7] = [plms[11].x, plms[11].y]
        # rightElbow (14)
        kp[8] = [plms[14].x, plms[14].y]
        # leftElbow (13)
        kp[9] = [plms[13].x, plms[13].y]
        # rightWrist (16)
        kp[10] = [plms[16].x, plms[16].y]
        # leftWrist (15)
        kp[11] = [plms[15].x, plms[15].y]

    # 2. Tangan kiri (21 titik: indeks 12..32)
    if results.left_hand_landmarks:
        present[1] = True
        llms = results.left_hand_landmarks.landmark
        for out_idx, mp_idx in enumerate(HAND_ORDER_INDICES):
            kp[12 + out_idx] = [llms[mp_idx].x, llms[mp_idx].y]

    # 3. Tangan kanan (21 titik: indeks 33..53)
    if results.right_hand_landmarks:
        present[2] = True
        rlms = results.right_hand_landmarks.landmark
        for out_idx, mp_idx in enumerate(HAND_ORDER_INDICES):
            kp[33 + out_idx] = [rlms[mp_idx].x, rlms[mp_idx].y]

    return kp, present


def draw_overlay(frame: np.ndarray, kp: np.ndarray, present: np.ndarray, frame_idx: int) -> np.ndarray:
    """
    Menggambar 54 keypoints di atas frame asli dengan skema warna yang ditentukan:
    - Tubuh: Hijau (BGR: 0, 255, 0)
    - Titik neck: Ditandai khusus (Kuning BGR: 0, 255, 255, lingkaran ganda / lebih besar)
    - Tangan kiri: Biru (BGR: 255, 0, 0)
    - Tangan kanan: Merah (BGR: 0, 0, 255)
    """
    h, w = frame.shape[:2]
    out_frame = frame.copy()

    def to_pixel(pt):
        if pt[0] == 0.0 and pt[1] == 0.0:
            return None
        px = int(np.clip(round(pt[0] * w), 0, w - 1))
        py = int(np.clip(round(pt[1] * h), 0, h - 1))
        return px, py

    # --- 1. Gambar Tubuh ---
    if present[0]:
        body_conns = [
            (0, 1), (1, 6), (1, 7), (6, 7), (6, 8), (8, 10),
            (7, 9), (9, 11), (0, 2), (0, 3), (2, 4), (3, 5)
        ]
        # Garis koneksi
        for i1, i2 in body_conns:
            p1, p2 = to_pixel(kp[i1]), to_pixel(kp[i2])
            if p1 and p2:
                cv2.line(out_frame, p1, p2, (0, 200, 0), 2, cv2.LINE_AA)

        # Titik-titik tubuh
        for idx in range(12):
            pt = to_pixel(kp[idx])
            if pt:
                if idx == 1:  # NECK ditandai khusus
                    # Lingkaran luar putih tebal
                    cv2.circle(out_frame, pt, 8, (255, 255, 255), 2, cv2.LINE_AA)
                    # Lingkaran dalam kuning terang
                    cv2.circle(out_frame, pt, 6, (0, 255, 255), -1, cv2.LINE_AA)
                    # Tanda silang kecil di titik leher
                    cv2.line(out_frame, (pt[0] - 4, pt[1]), (pt[0] + 4, pt[1]), (0, 0, 0), 1)
                    cv2.line(out_frame, (pt[0], pt[1] - 4), (pt[0], pt[1] + 4), (0, 0, 0), 1)
                else:
                    cv2.circle(out_frame, pt, 4, (0, 255, 0), -1, cv2.LINE_AA)
                    cv2.circle(out_frame, pt, 5, (0, 100, 0), 1, cv2.LINE_AA)

    # --- 2. Gambar Tangan Kiri (Biru: 255, 0, 0) ---
    if present[1]:
        # Koneksi dalam urutan repo (offset 12):
        # wrist=12; indexMCP=16..13; middleMCP=20..17; ringMCP=24..21; littleMCP=28..25; thumbCMC=32..29
        hand_conns = [
            (12, 16), (16, 15), (15, 14), (14, 13),  # Index
            (12, 20), (20, 19), (19, 18), (18, 17),  # Middle
            (12, 24), (24, 23), (23, 22), (22, 21),  # Ring
            (12, 28), (28, 27), (27, 26), (26, 25),  # Little
            (12, 32), (32, 31), (31, 30), (30, 29),  # Thumb
        ]
        for i1, i2 in hand_conns:
            p1, p2 = to_pixel(kp[i1]), to_pixel(kp[i2])
            if p1 and p2:
                cv2.line(out_frame, p1, p2, (200, 50, 0), 2, cv2.LINE_AA)

        for idx in range(12, 33):
            pt = to_pixel(kp[idx])
            if pt:
                cv2.circle(out_frame, pt, 3, (255, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(out_frame, pt, 4, (100, 0, 0), 1, cv2.LINE_AA)

    # --- 3. Gambar Tangan Kanan (Merah: 0, 0, 255) ---
    if present[2]:
        # Koneksi (offset 33):
        # wrist=33; indexMCP=37..34; middleMCP=41..38; ringMCP=45..42; littleMCP=49..46; thumbCMC=53..50
        hand_conns = [
            (33, 37), (37, 36), (36, 35), (35, 34),  # Index
            (33, 41), (41, 40), (40, 39), (39, 38),  # Middle
            (33, 45), (45, 44), (44, 43), (43, 42),  # Ring
            (33, 49), (49, 48), (48, 47), (47, 46),  # Little
            (33, 53), (53, 52), (52, 51), (51, 50),  # Thumb
        ]
        for i1, i2 in hand_conns:
            p1, p2 = to_pixel(kp[i1]), to_pixel(kp[i2])
            if p1 and p2:
                cv2.line(out_frame, p1, p2, (0, 50, 200), 2, cv2.LINE_AA)

        for idx in range(33, 54):
            pt = to_pixel(kp[idx])
            if pt:
                cv2.circle(out_frame, pt, 3, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(out_frame, pt, 4, (0, 0, 100), 1, cv2.LINE_AA)

    # Info HUD sederhana di pojok kiri atas
    hud_bg = out_frame[10:45, 10:350].copy()
    cv2.rectangle(out_frame, (8, 8), (352, 47), (0, 0, 0), -1)
    cv2.addWeighted(hud_bg, 0.3, out_frame[10:45, 10:350], 0.7, 0, out_frame[10:45, 10:350])

    p_col = (0, 255, 0) if present[0] else (80, 80, 80)
    lh_col = (255, 100, 0) if present[1] else (80, 80, 80)
    rh_col = (0, 80, 255) if present[2] else (80, 80, 80)

    cv2.putText(out_frame, f"F:{frame_idx}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(out_frame, "Body", (65, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, p_col, 1)
    cv2.putText(out_frame, "Neck", (115, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(out_frame, "L-Hand", (165, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, lh_col, 1)
    cv2.putText(out_frame, "R-Hand", (235, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, rh_col, 1)

    return out_frame


def process_single_video(args_tuple: Tuple[str, Path, Path, Optional[Path]]) -> Dict[str, Any]:
    """
    Memproses satu video:
    - Ekstraksi koordinat MediaPipe Holistic
    - Simpan .npz
    - Simpan overlay jika diminta (pilot mode)
    - Kembalikan metrik untuk meta.csv
    """
    video_id, video_path, output_npz_path, overlay_path = args_tuple
    global _worker_holistic

    t0 = time.time()

    # Ekstrak signer_id dan label dari video_id (misal signer0_label1_sample1)
    m = re.match(r"signer(\d+)_label(\d+)", video_id)
    if m:
        signer_id = int(m.group(1))
        label = int(m.group(2))
    else:
        signer_id = -1
        label = -1

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                "video_id": video_id,
                "error": f"Gagal membuka berkas video: {video_path}"
            }

        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup VideoWriter jika overlay diminta
        video_writer = None
        if overlay_path is not None:
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            # Gunakan fps asli atau fallback ke 25 jika fps invalid
            out_fps = fps if fps > 0 else 25.0
            video_writer = cv2.VideoWriter(str(overlay_path), fourcc, out_fps, (width, height))

        kp_list = []
        present_list = []
        frame_idx = 0

        # Reset tracking internal untuk video baru
        if hasattr(_worker_holistic, "reset"):
            _worker_holistic.reset()

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Konversi BGR -> RGB untuk MediaPipe (Video TIDAK dicerminkan)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = _worker_holistic.process(frame_rgb)

            kp_frame, present_frame = extract_frame_landmarks(results)
            kp_list.append(kp_frame)
            present_list.append(present_frame)

            # Jika membuat video overlay
            if video_writer is not None:
                overlay_frame = draw_overlay(frame, kp_frame, present_frame, frame_idx)
                video_writer.write(overlay_frame)

            frame_idx += 1

        cap.release()
        if video_writer is not None:
            video_writer.release()

        actual_n_frames = len(kp_list)
        if actual_n_frames == 0:
            return {
                "video_id": video_id,
                "error": f"Video {video_id} tidak memiliki frame terbaca."
            }

        kp_arr = np.stack(kp_list, axis=0).astype(np.float32)  # (T, 54, 2)
        present_arr = np.stack(present_list, axis=0).astype(bool)  # (T, 3)

        # Simpan ke format .npz
        output_npz_path.parent.mkdir(parents=True, exist_ok=True)
        # Tulis ke file temporer lalu rename untuk atomic write
        tmp_npz = output_npz_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, kp=kp_arr, present=present_arr)
        if tmp_npz.exists():
            if output_npz_path.exists():
                output_npz_path.unlink()
            tmp_npz.rename(output_npz_path)

        proc_time = time.time() - t0

        pose_pct = round(float(np.mean(present_arr[:, 0]) * 100.0), 2)
        lh_pct = round(float(np.mean(present_arr[:, 1]) * 100.0), 2)
        rh_pct = round(float(np.mean(present_arr[:, 2]) * 100.0), 2)

        return {
            "video_id": video_id,
            "signer_id": signer_id,
            "label": label,
            "n_frames": actual_n_frames,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "pose_pct": pose_pct,
            "left_hand_pct": lh_pct,
            "right_hand_pct": rh_pct,
            "proc_time_sec": round(proc_time, 2),
            "error": None
        }

    except Exception as e:
        return {
            "video_id": video_id,
            "error": str(e)
        }


def pick_pilot_videos(raw_videos_dir: Path) -> List[str]:
    """
    Memilih tepat 10 video uji coba:
    2 video per penutur (penutur 0..4) dengan label yang berbeda-beda.
    Contoh:
    Signer 0: label 0, 1
    Signer 1: label 2, 3
    Signer 2: label 4, 5
    Signer 3: label 6, 7
    Signer 4: label 8, 9
    """
    pilot_targets = [
        (0, 0), (0, 1),
        (1, 2), (1, 3),
        (2, 4), (2, 5),
        (3, 6), (3, 7),
        (4, 8), (4, 9)
    ]

    selected_ids = []
    for s_id, l_id in pilot_targets:
        candidate = f"signer{s_id}_label{l_id}_sample1"
        vid_file = raw_videos_dir / f"{candidate}.mp4"
        if vid_file.exists():
            selected_ids.append(candidate)
        else:
            # Cari video apa pun yang cocok dengan penutur & label tersebut
            matched = list(raw_videos_dir.glob(f"signer{s_id}_label{l_id}_*.mp4"))
            if matched:
                selected_ids.append(matched[0].stem)
            else:
                raise FileNotFoundError(f"Tidak dapat menemukan video untuk signer={s_id}, label={l_id}")

    return selected_ids


def update_meta_csv(meta_csv_path: Path, new_records: List[Dict[str, Any]]):
    """Memperbarui file meta.csv tanpa menduplikasi video_id yang sudah ada."""
    fieldnames = [
        "video_id", "signer_id", "label", "n_frames", "fps",
        "width", "height", "pose_pct", "left_hand_pct", "right_hand_pct", "proc_time_sec"
    ]

    existing_rows = {}
    if meta_csv_path.exists():
        with open(meta_csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "video_id" in row:
                    existing_rows[row["video_id"]] = row

    for rec in new_records:
        if rec.get("error") is None and "video_id" in rec:
            row_dict = {k: rec.get(k, "") for k in fieldnames}
            existing_rows[rec["video_id"]] = row_dict

    # Tulis ulang seluruh baris yang terkumpul secara terurut
    sorted_rows = sorted(existing_rows.values(), key=lambda x: x["video_id"])
    meta_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Ekstraksi keypoint MediaPipe Holistic untuk WL-BISINDO"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw_videos"),
        help="Direktori video mentah (default: data/raw_videos)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/keypoints"),
        help="Direktori penyimpanan file .npz (default: data/keypoints)"
    )
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=Path("results/pilot_overlay"),
        help="Direktori penyimpanan video overlay untuk pilot mode (default: results/pilot_overlay)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Jumlah worker multiprocessing (default: 3)"
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Jalankan mode uji coba (10 video, 2 per penutur, label berbeda-beda, generate overlay)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Paksa proses ulang meskipun .npz sudah ada"
    )

    args = parser.parse_args()

    print(f"{'=' * 75}")
    print(" EKSTRAKSI KEYPOINT MEDIAPIPE HOLISTIC")
    print(f"{'=' * 75}")
    print(f"Direktori video    : {args.raw_dir.resolve()}")
    print(f"Direktori output   : {args.output_dir.resolve()}")
    print(f"Jumlah worker      : {args.workers}")
    print(f"Mode pilot         : {'AKTIF (10 video saja)' if args.pilot else 'NON-AKTIF (Semua video)'}")
    print(f"{'=' * 75}\n")

    if not args.raw_dir.exists():
        print(f"[ERROR] Direktori {args.raw_dir} tidak ditemukan.")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_csv_path = args.output_dir / "meta.csv"

    # Tentukan daftar video yang akan diproses
    if args.pilot:
        video_ids = pick_pilot_videos(args.raw_dir)
        args.overlay_dir.mkdir(parents=True, exist_ok=True)
        print(f"[PILOT MODE] Memilih 10 video uji coba:")
        for idx, vid in enumerate(video_ids, 1):
            print(f"  {idx}. {vid}")
        print()
    else:
        video_files = sorted(list(args.raw_dir.glob("*.mp4")))
        video_ids = [vf.stem for vf in video_files]
        print(f"Total video terdeteksi di {args.raw_dir}: {len(video_ids)}")

    # Siapkan tugas (task) untuk worker
    tasks = []
    skipped_count = 0

    for vid in video_ids:
        v_path = args.raw_dir / f"{vid}.mp4"
        npz_path = args.output_dir / f"{vid}.npz"
        overlay_path = (args.overlay_dir / f"{vid}_overlay.mp4") if args.pilot else None

        # Fitur resume: lewati video yang .npz-nya sudah ada
        if not args.force and npz_path.exists():
            if not args.pilot or (overlay_path and overlay_path.exists()):
                skipped_count += 1
                continue

        tasks.append((vid, v_path, npz_path, overlay_path))

    if skipped_count > 0:
        print(f"[INFO] Melewati {skipped_count} video yang sudah diproses (.npz sudah ada).")

    total_tasks = len(tasks)
    print(f"Video yang akan diproses: {total_tasks}\n")

    if total_tasks == 0:
        print("[INFO] Tidak ada video yang perlu diproses. Selesai.")
        return

    # Jalankan dengan multiprocessing Pool (3 workers)
    successful_records = []
    failed_records = []

    start_all = time.time()
    with mp_proc.Pool(processes=args.workers, initializer=init_worker) as pool:
        for idx, result in enumerate(pool.imap_unordered(process_single_video, tasks), 1):
            vid = result["video_id"]
            err = result.get("error")

            if err is not None:
                failed_records.append(result)
                print(f"[{idx}/{total_tasks}] GAGAL: {vid} | Error: {err}")
            else:
                successful_records.append(result)
                pct_str = (
                    f"Pose: {result['pose_pct']}% | "
                    f"LH: {result['left_hand_pct']}% | "
                    f"RH: {result['right_hand_pct']}%"
                )
                print(
                    f"[{idx}/{total_tasks}] SELESAI: {vid} ({result['n_frames']} f, "
                    f"{result['proc_time_sec']}s) | {pct_str}"
                )

            # Simpan berkala ke meta.csv setiap 25 video
            if idx % 25 == 0:
                update_meta_csv(meta_csv_path, successful_records)

    total_duration = time.time() - start_all

    # Simpan/update final meta.csv
    update_meta_csv(meta_csv_path, successful_records)

    # Catat error jika ada
    error_log_path = args.output_dir / "extraction_errors.log"
    if failed_records:
        with open(error_log_path, "a", encoding="utf-8") as f:
            for fr in failed_records:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {fr['video_id']}: {fr['error']}\n")
        print(f"\n[PERINGATAN] {len(failed_records)} video mengalami error. Dicatat di {error_log_path}")

    # Cetak ringkasan
    if args.pilot:
        print(f"\n{'=' * 95}")
        print(f" RINGKASAN HASIL EKSTRAKSI (PILOT MODE)")
        print(f"{'=' * 95}")
        print(f"{'video_id':<26} | {'S':<2} | {'L':<2} | {'Frames':<6} | {'FPS':<5} | {'Pose %':<7} | {'LH %':<7} | {'RH %':<7} | {'Durasi':<6}")
        print(f"{'-' * 95}")

        for r in successful_records:
            print(
                f"{r['video_id']:<26} | "
                f"{r['signer_id']:<2} | "
                f"{r['label']:<2} | "
                f"{r['n_frames']:<6} | "
                f"{r['fps']:<5.1f} | "
                f"{r['pose_pct']:<7.1f} | "
                f"{r['left_hand_pct']:<7.1f} | "
                f"{r['right_hand_pct']:<7.1f} | "
                f"{r['proc_time_sec']}s"
            )

        print(f"{'=' * 95}")
        print(f"Total video berhasil diproses : {len(successful_records)} / {total_tasks}")
        print(f"Total waktu ekstraksi         : {total_duration:.2f} detik")
        print(f"File metadata tersimpan di    : {meta_csv_path}")
        print(f"Video overlay tersimpan di    : {args.overlay_dir.resolve()}")
        print(f"\n[PERHATIAN] Mode uji coba (--pilot) selesai. BERHENTI sesuai instruksi pengguna.")
        print(f"{'=' * 95}\n")
    else:
        print(f"\n{'=' * 95}")
        print(f" EKSTRAKSI SELESAI ({total_duration:.2f} detik)")
        print(f"{'=' * 95}")
        print_full_meta_summary(meta_csv_path, error_log_path)


def print_full_meta_summary(meta_csv_path: Path, error_log_path: Path):
    """Mencetak ringkasan lengkap data/keypoints/meta.csv per penutur."""
    import pandas as pd
    if not meta_csv_path.exists():
        print(f"[ERROR] {meta_csv_path} tidak ditemukan.")
        return

    df = pd.read_csv(meta_csv_path)

    # Cek error log jika ada
    failed_by_signer = {}
    total_failed = 0
    if error_log_path.exists():
        with open(error_log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    total_failed += 1
                    m = re.search(r"signer(\d+)_", line)
                    if m:
                        sid = int(m.group(1))
                        failed_by_signer[sid] = failed_by_signer.get(sid, 0) + 1

    print(f"\n{'=' * 105}")
    print(" RINGKASAN METADATA KEYPOINTS PER PENUTUR (DARI meta.csv)")
    print(f"{'=' * 105}")
    header_fmt = "{:<8} | {:<7} | {:<6} | {:<28} | {:<28}"
    print(header_fmt.format(
        "Penutur", "Berhasil", "Gagal", "n_frames (min/med/p95/max)", "Rerata Deteksi % (Pose/LH/RH)"
    ))
    print(f"{'-' * 105}")

    all_signers = sorted(df["signer_id"].unique())
    rh_low_all = []

    for sid in all_signers:
        sub = df[df["signer_id"] == sid]
        n_ok = len(sub)
        n_fail = failed_by_signer.get(sid, 0)

        nf_min = int(sub["n_frames"].min())
        nf_med = float(sub["n_frames"].median())
        nf_p95 = float(np.percentile(sub["n_frames"], 95))
        nf_max = int(sub["n_frames"].max())

        pose_avg = float(sub["pose_pct"].mean())
        lh_avg = float(sub["left_hand_pct"].mean())
        rh_avg = float(sub["right_hand_pct"].mean())

        nf_str = f"{nf_min} / {nf_med:.1f} / {nf_p95:.1f} / {nf_max}"
        det_str = f"{pose_avg:.1f}% / {lh_avg:.1f}% / {rh_avg:.1f}%"

        print(header_fmt.format(
            f"Signer {sid}", n_ok, n_fail, nf_str, det_str
        ))

        # Video dengan tangan kanan terdeteksi < 30%
        sub_rh_low = sub[sub["right_hand_pct"] < 30.0]
        for _, row in sub_rh_low.iterrows():
            rh_low_all.append((
                str(row["video_id"]),
                int(row["signer_id"]),
                int(row["label"]),
                float(row["right_hand_pct"])
            ))

    print(f"{'-' * 105}")
    print(f"Total Video Berhasil : {len(df)}")
    print(f"Total Video Gagal    : {total_failed}")
    print(f"n_frames Maksimum Seluruh Dataset : {int(df['n_frames'].max())}")
    print(f"{'=' * 105}\n")

    # Laporan video dengan tangan kanan < 30%
    print(f"{'=' * 80}")
    print(f" DAFTAR VIDEO DENGAN TANGAN KANAN TERDETEKSI < 30% FRAME (Total: {len(rh_low_all)})")
    print(f"{'=' * 80}")
    if rh_low_all:
        for vid, sid, lbl, rh_pct in rh_low_all:
            print(f"  - {vid:<30} | Signer: {sid} | Label: {lbl:<2} | RH Deteksi: {rh_pct:.1f}%")
    else:
        print("  (Tidak ada video dengan tangan kanan < 30% frame)")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
