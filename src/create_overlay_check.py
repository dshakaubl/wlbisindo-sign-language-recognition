import argparse
import random
import re
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd

# Urutan identifikasi sesuai repo
BODY_INDICES = [0, "neck", 5, 2, 8, 7, 12, 11, 14, 13, 16, 15]
HAND_ORDER_INDICES = [0, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 4, 3, 2, 1]


def draw_overlay_frame(frame: np.ndarray, kp: np.ndarray, present: np.ndarray, frame_idx: int) -> np.ndarray:
    """Menggambar 54 keypoints di atas frame asli sesuai format mode pilot."""
    h, w = frame.shape[:2]
    out_frame = frame.copy()

    def to_pixel(pt):
        if pt[0] == 0.0 and pt[1] == 0.0:
            return None
        px = int(np.clip(round(pt[0] * w), 0, w - 1))
        py = int(np.clip(round(pt[1] * h), 0, h - 1))
        return px, py

    # 1. Tubuh (Hijau: 0, 255, 0)
    if present[0]:
        body_conns = [
            (0, 1), (1, 6), (1, 7), (6, 7), (6, 8), (8, 10),
            (7, 9), (9, 11), (0, 2), (0, 3), (2, 4), (3, 5)
        ]
        for i1, i2 in body_conns:
            p1, p2 = to_pixel(kp[i1]), to_pixel(kp[i2])
            if p1 and p2:
                cv2.line(out_frame, p1, p2, (0, 200, 0), 2, cv2.LINE_AA)

        for idx in range(12):
            pt = to_pixel(kp[idx])
            if pt:
                if idx == 1:  # NECK ditandai khusus
                    cv2.circle(out_frame, pt, 8, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(out_frame, pt, 6, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.line(out_frame, (pt[0] - 4, pt[1]), (pt[0] + 4, pt[1]), (0, 0, 0), 1)
                    cv2.line(out_frame, (pt[0], pt[1] - 4), (pt[0], pt[1] + 4), (0, 0, 0), 1)
                else:
                    cv2.circle(out_frame, pt, 4, (0, 255, 0), -1, cv2.LINE_AA)
                    cv2.circle(out_frame, pt, 5, (0, 100, 0), 1, cv2.LINE_AA)

    # 2. Tangan Kiri (Biru: 255, 0, 0)
    if present[1]:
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

    # 3. Tangan Kanan (Merah: 0, 0, 255)
    if present[2]:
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

    # HUD info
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


def generate_video_overlay(video_id: str, raw_dir: Path, keypoints_dir: Path, output_dir: Path):
    """Membaca video asli dan .npz yang sudah ada, lalu menulis video overlay."""
    raw_video_path = raw_dir / f"{video_id}.mp4"
    npz_path = keypoints_dir / f"{video_id}.npz"
    out_path = output_dir / f"{video_id}_overlay.mp4"

    assert raw_video_path.exists(), f"Video mentah {raw_video_path} tidak ditemukan!"
    assert npz_path.exists(), f"Keypoint {npz_path} tidak ditemukan!"

    # Baca keypoint
    data = np.load(npz_path)
    kp = data["kp"]          # (T, 54, 2)
    present = data["present"]  # (T, 3)

    cap = cv2.VideoCapture(str(raw_video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = fps if fps > 0 else 25.0

    output_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (width, height))

    frame_idx = 0
    total_kp_frames = len(kp)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None or frame_idx >= total_kp_frames:
            break

        overlay = draw_overlay_frame(frame, kp[frame_idx], present[frame_idx], frame_idx)
        writer.write(overlay)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"  - Berhasil membuat overlay ({frame_idx} frame): {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Generate video overlays for sample videos")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_videos"))
    parser.add_argument("--keypoints-dir", type=Path, default=Path("data/keypoints"))
    parser.add_argument("--meta-csv", type=Path, default=Path("data/keypoints/meta.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/overlay_check"))
    parser.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()

    print(f"{'=' * 75}")
    print(" PEMBUATAN VIDEO OVERLAY CHECK (PENUTUR 3 & PENUTUR 4)")
    print(f"{'=' * 75}")

    df = pd.read_csv(args.meta_csv)
    s3_vids = sorted(df[df["signer_id"] == 3]["video_id"].tolist())
    s4_vids = sorted(df[df["signer_id"] == 4]["video_id"].tolist())

    rng = random.Random(args.seed)
    s3_sampled = sorted(rng.sample(s3_vids, 5))
    s4_sampled = sorted(rng.sample(s4_vids, 5))

    print(f"Seed: {args.seed}")
    print(f"5 Video Penutur 3 terpilih : {s3_sampled}")
    print(f"5 Video Penutur 4 terpilih : {s4_sampled}")
    print(f"Direktori output           : {args.output_dir.resolve()}\n")

    targets = s3_sampled + s4_sampled
    for idx, vid in enumerate(targets, 1):
        print(f"[{idx}/10] Memproses {vid}...")
        generate_video_overlay(vid, args.raw_dir, args.keypoints_dir, args.output_dir)

    print(f"\n{'=' * 75}")
    print(" SELURUH 10 VIDEO OVERLAY BERHASIL DIBUAT DI results/overlay_check/!")
    print(f"{'=' * 75}\n")


if __name__ == "__main__":
    main()
