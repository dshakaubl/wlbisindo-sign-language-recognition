"""
Skrip Pembuatan Bahan Gambar 3 Paper: Overlay 54 Titik Kunci MediaPipe dengan SSF.

Tugas CPU-only (tidak menyentuh Kaggle).
Membaca koordinat dari CSV SPOTER (sebelum normalisasi model),
mengembalikan ke piksel frame asli video, memburamkan wajah (Gaussian blur pada elips),
dan merender:
- 12 titik tubuh (abu-abu tua + garis tulang)
- 21 titik tangan kanan (biru + garis sendi)
- 21 titik tangan kiri (oranye + garis sendi)
- Garis horizontal putus-putus batas SSF (y = y_mid + T * sw, T=1.283) berlabel "T"
- Tangan yang pergelangannya dy > T digambar sebagai lingkaran kosong merah (dibuang SSF)
- Menyimpan 9 kandidat frame (resolusi asli) dan contact sheet 3x3 ke results/figures/fig3_candidates/
"""

import ast
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# Definisi nama-nama titik kunci sesuai dataset SPOTER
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

LABEL_TO_GLOSS = {
    0: "Air", 1: "Belajar", 2: "Cari", 3: "Hari", 4: "Ingat", 5: "Lagi",
    6: "Maaf", 7: "Makan", 8: "Motor", 9: "Saya", 10: "Terima kasih",
    11: "Tuli", 12: "Apa", 13: "Siapa", 14: "Kapan", 15: "Di mana",
    16: "Mengapa", 17: "Bagaimana", 18: "Merah", 19: "Kuning", 20: "Hijau",
    21: "Hitam", 22: "Dengar", 23: "Berangkat", 24: "Datang", 25: "Teman",
    26: "Keluarga", 27: "Rumah", 28: "Pagi", 29: "Siang", 30: "Sore", 31: "Malam"
}

# Tulang tubuh (12 titik)
BODY_CONNECTIONS = [
    ("nose", "neck"),
    ("neck", "rightShoulder"), ("neck", "leftShoulder"),
    ("rightShoulder", "leftShoulder"),
    ("rightShoulder", "rightElbow"), ("rightElbow", "rightWrist"),
    ("leftShoulder", "leftElbow"), ("leftElbow", "leftWrist"),
    ("nose", "rightEye"), ("nose", "leftEye"),
    ("rightEye", "rightEar"), ("leftEye", "leftEar")
]

# Sendi jari tangan (21 titik)
HAND_CONNECTIONS = [
    # Ibu jari (Thumb)
    ("wrist", "thumbCMC"), ("thumbCMC", "thumbMP"), ("thumbMP", "thumbIP"), ("thumbIP", "thumbTip"),
    # Telunjuk (Index)
    ("wrist", "indexMCP"), ("indexMCP", "indexPIP"), ("indexPIP", "indexDIP"), ("indexDIP", "indexTip"),
    # Jari tengah (Middle)
    ("wrist", "middleMCP"), ("middleMCP", "middlePIP"), ("middlePIP", "middleDIP"), ("middleDIP", "middleTip"),
    # Jari manis (Ring)
    ("wrist", "ringMCP"), ("ringMCP", "ringPIP"), ("ringPIP", "ringDIP"), ("ringDIP", "ringTip"),
    # Kelingking (Little)
    ("wrist", "littleMCP"), ("littleMCP", "littlePIP"), ("littlePIP", "littleDIP"), ("littleDIP", "littleTip"),
    # Pangkal telapak tangan (Palm base)
    ("thumbCMC", "indexMCP"), ("indexMCP", "middleMCP"), ("middleMCP", "ringMCP"), ("ringMCP", "littleMCP")
]


def load_b4_threshold() -> float:
    """Membaca ambang batas T fold B4 dari thresholds.json."""
    th_file = REPO_ROOT / "data" / "csv_ssf" / "thresholds.json"
    if th_file.exists():
        with open(th_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return float(data["B4"]["T"])
    return 1.283


def get_candidate_definitions() -> List[Dict[str, Any]]:
    """
    Definisi 9 kandidat video (3 baris x 3 kolom) sesuai spesifikasi:
    (a) 3 video penutur 1 atau 2, kata 1-tangan, tangan kiri tidak terdeteksi.
    (b) 3 video penutur 3, kata 1-tangan, kelompok 'Terdeteksi' (>40%) di B4_per_kata_left_hand.csv.
    (c) 3 video penutur 3, kata 2-tangan (label 8, 17, 27).
    """
    return [
        # Baris 1: (a) Penutur 1 / 2, kata satu tangan, tangan kiri tidak terdeteksi
        {
            "panel": "a1",
            "group": "a",
            "video_id": "signer1_label2_sample1",
            "signer": 1,
            "label": 2,
            "kata": "Cari",
            "alasan": "Penutur 1, kata 1-tangan 'Cari'; tangan kiri tidak terdeteksi (0.0%), gestur tangan kanan bersih di data latih B4"
        },
        {
            "panel": "a2",
            "group": "a",
            "video_id": "signer2_label10_sample1",
            "signer": 2,
            "label": 10,
            "kata": "Terima kasih",
            "alasan": "Penutur 2, kata 1-tangan 'Terima kasih'; tangan kiri tidak terdeteksi (0.0%), variasi penutur latih kedua"
        },
        {
            "panel": "a3",
            "group": "a",
            "video_id": "signer1_label18_sample1",
            "signer": 1,
            "label": 18,
            "kata": "Merah",
            "alasan": "Penutur 1, kata 1-tangan 'Merah'; tangan kiri tidak terdeteksi (0.0%), gestur tangan kanan aktif dekat wajah"
        },

        # Baris 2: (b) Penutur 3, kata satu tangan, tangan kiri terdeteksi (>40%) & disaring SSF
        {
            "panel": "b1",
            "group": "b",
            "video_id": "signer3_label2_sample1",
            "signer": 3,
            "label": 2,
            "kata": "Cari",
            "alasan": "Penutur 3, kata 1-tangan 'Cari'; kelompok Terdeteksi (100.0%), tangan kiri diam di pinggang disaring SSF (dy > T); pasangan a1"
        },
        {
            "panel": "b2",
            "group": "b",
            "video_id": "signer3_label10_sample1",
            "signer": 3,
            "label": 10,
            "kata": "Terima kasih",
            "alasan": "Penutur 3, kata 1-tangan 'Terima kasih'; kelompok Terdeteksi (100.0%), tangan kiri diam disaring SSF (dy > T); pasangan a2"
        },
        {
            "panel": "b3",
            "group": "b",
            "video_id": "signer3_label18_sample1",
            "signer": 3,
            "label": 18,
            "kata": "Merah",
            "alasan": "Penutur 3, kata 1-tangan 'Merah'; kelompok Terdeteksi (100.0%), tangan kiri diam disaring SSF (dy > T); pasangan a3"
        },

        # Baris 3: (c) Penutur 3, kata dua tangan (kedua tangan dipertahankan)
        {
            "panel": "c1",
            "group": "c",
            "video_id": "signer3_label8_sample1",
            "signer": 3,
            "label": 8,
            "kata": "Motor",
            "alasan": "Penutur 3, kata 2-tangan 'Motor'; kedua pergelangan aktif di atas ambang (dy <= T), dipertahankan SSF"
        },
        {
            "panel": "c2",
            "group": "c",
            "video_id": "signer3_label17_sample1",
            "signer": 3,
            "label": 17,
            "kata": "Bagaimana",
            "alasan": "Penutur 3, kata 2-tangan 'Bagaimana'; kedua tangan terbuka sejajar dada di atas ambang (dy <= T), dipertahankan SSF"
        },
        {
            "panel": "c3",
            "group": "c",
            "video_id": "signer3_label27_sample1",
            "signer": 3,
            "label": 27,
            "kata": "Rumah",
            "alasan": "Penutur 3, kata 2-tangan 'Rumah'; kedua tangan membentuk atap di depan dada di atas ambang (dy <= T), dipertahankan SSF"
        },
    ]


def load_spoter_csv_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membaca CSV SPOTER B4 train & test serta meta.csv."""
    meta_df = pd.read_csv(REPO_ROOT / "data" / "keypoints" / "meta.csv").set_index("video_id")
    train_df = pd.read_csv(REPO_ROOT / "data" / "csv" / "spoter" / "B4_train.csv").set_index("video_id")
    test_df = pd.read_csv(REPO_ROOT / "data" / "csv" / "spoter" / "B4_test.csv").set_index("video_id")
    return meta_df, train_df, test_df


def find_peak_frame(row: pd.Series, width: float, height: float, T: float) -> Dict[str, Any]:
    """
    Mencari frame puncak isyarat: posisi pergelangan kanan tertinggi (y terkecil)
    di antara frame yang tangan kanannya terdeteksi.
    Menghitung dy tangan kiri & kanan pada frame tersebut menggunakan kode SSF yang sama.
    """
    # Parse koordinat bahu dan pergelangan
    rs_x = np.array(json.loads(row["rightShoulder_X"])) * width
    rs_y = np.array(json.loads(row["rightShoulder_Y"])) * height
    ls_x = np.array(json.loads(row["leftShoulder_X"])) * width
    ls_y = np.array(json.loads(row["leftShoulder_Y"])) * height
    
    rw_x = np.array(json.loads(row["wrist_right_X"]))
    rw_y = np.array(json.loads(row["wrist_right_Y"]))
    lw_x = np.array(json.loads(row["wrist_left_X"]))
    lw_y = np.array(json.loads(row["wrist_left_Y"]))
    
    # Deteksi tangan kanan: x > 0 atau y > 0
    valid_rw = (rw_x > 0.0) | (rw_y > 0.0)
    if not np.any(valid_rw):
        raise ValueError("Tidak ada frame dengan tangan kanan terdeteksi!")
        
    valid_indices = np.where(valid_rw)[0]
    # Posisi pergelangan tangan kanan tertinggi = y terkecil
    peak_idx = int(valid_indices[np.argmin(rw_y[valid_indices])])
    
    # Perhitungan parameter tubuh pada frame puncak
    sw = float(np.sqrt((ls_x[peak_idx] - rs_x[peak_idx]) ** 2 + (ls_y[peak_idx] - rs_y[peak_idx]) ** 2))
    y_mid = float((ls_y[peak_idx] + rs_y[peak_idx]) / 2.0)
    
    # Tangan kanan
    dy_rh = float((rw_y[peak_idx] * height - y_mid) / sw)
    rh_filtered = bool(dy_rh > T)
    
    # Tangan kiri
    lw_detected = bool((lw_x[peak_idx] > 0.0) or (lw_y[peak_idx] > 0.0))
    if lw_detected:
        dy_lh = float((lw_y[peak_idx] * height - y_mid) / sw)
        lh_filtered = bool(dy_lh > T)
    else:
        dy_lh = None
        lh_filtered = False
        
    return {
        "peak_frame": peak_idx,
        "shoulder_width": sw,
        "y_mid": y_mid,
        "dy_rh": dy_rh,
        "rh_filtered": rh_filtered,
        "lw_detected": lw_detected,
        "dy_lh": dy_lh,
        "lh_filtered": lh_filtered
    }


def extract_specific_frame(video_path: Path, target_frame_idx: int) -> np.ndarray:
    """Mengekstrak frame target dari video MP4 secara sekuensial untuk kepastian index 100%."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Tidak dapat membuka berkas video: {video_path}")
        
    cur_idx = 0
    target_frame = None
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        if cur_idx == target_frame_idx:
            target_frame = frame.copy()
            break
        cur_idx += 1
    cap.release()
    
    if target_frame is None:
        raise ValueError(f"Frame indeks {target_frame_idx} tidak ditemukan di {video_path}")
    return target_frame


def blur_face(frame: np.ndarray, body_pts: Dict[str, Tuple[float, float]]) -> np.ndarray:
    """
    Memburamkan wajah dengan Gaussian blur kuat pada elips di sekitar titik hidung/mata/telinga.
    Menjaga privasi penutur sesuai etika publikasi ilmiah.
    """
    h, w = frame.shape[:2]
    
    # Ambil titik-titik wajah yang terdeteksi
    face_pts_keys = ["nose", "rightEye", "leftEye", "rightEar", "leftEar"]
    valid_face_pts = [body_pts[k] for k in face_pts_keys if k in body_pts and (body_pts[k][0] > 0 or body_pts[k][1] > 0)]
    
    if len(valid_face_pts) < 2:
        return frame
        
    # Titik telinga kiri & kanan
    re = body_pts.get("rightEar", (0, 0))
    le = body_pts.get("leftEar", (0, 0))
    nose = body_pts.get("nose", (0, 0))
    
    # Hitung pusat elips
    if (re[0] > 0 or re[1] > 0) and (le[0] > 0 or le[1] > 0):
        xc = int(round((re[0] + le[0]) / 2.0))
        yc = int(round((re[1] + le[1] + nose[1] * 2.0) / 4.0))
        ear_dist = np.hypot(le[0] - re[0], le[1] - re[1])
        rad_x = int(round(ear_dist * 0.75))
    else:
        xs = [pt[0] for pt in valid_face_pts]
        ys = [pt[1] for pt in valid_face_pts]
        xc = int(round(np.mean(xs)))
        yc = int(round(np.mean(ys)))
        rad_x = int(round((np.max(xs) - np.min(xs) + 40) * 0.75))
        
    # Validasi radius terhadap lebar bahu jika tersedia
    rs = body_pts.get("rightShoulder", (0, 0))
    ls = body_pts.get("leftShoulder", (0, 0))
    if (rs[0] > 0 or rs[1] > 0) and (ls[0] > 0 or ls[1] > 0):
        sw = np.hypot(ls[0] - rs[0], ls[1] - rs[1])
        rad_x = max(rad_x, int(round(sw * 0.28)))
        
    rad_x = max(rad_x, int(round(w * 0.045)))
    rad_y = int(round(rad_x * 1.35))
    
    # Buat masker elips
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (xc, yc), (rad_x, rad_y), 0, 0, 360, 255, -1)
    
    # Terapkan Gaussian blur kuat
    ksize = int(rad_x // 2 * 2 + 1)
    ksize = max(51, min(ksize, 101))
    blurred_img = cv2.GaussianBlur(frame, (ksize, ksize), 35)
    
    # Feathering tepian elips agar halus
    alpha = cv2.GaussianBlur(mask, (25, 25), 8).astype(np.float32) / 255.0
    alpha_3c = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)
    
    blended = (blurred_img.astype(np.float32) * alpha_3c + frame.astype(np.float32) * (1.0 - alpha_3c)).astype(np.uint8)
    return blended


def draw_dashed_horizontal_line(
    img: np.ndarray,
    y: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 15,
    gap_len: int = 10
):
    """Menggambar garis horizontal putus-putus membentang di koordinat y."""
    w = img.shape[1]
    x = 0
    while x < w:
        x_end = min(x + dash_len, w)
        cv2.line(img, (x, y), (x_end, y), color, thickness, cv2.LINE_AA)
        x += dash_len + gap_len


def render_overlay(
    frame: np.ndarray,
    row: pd.Series,
    peak_info: Dict[str, Any],
    T: float
) -> np.ndarray:
    """
    Merender overlay 54 titik kunci MediaPipe pada frame puncak:
    - Buramkan wajah (Gaussian blur pada elips)
    - Titik tubuh (12) abu-abu tua + garis tulang
    - Tangan kanan (21) biru, tangan kiri (21) oranye + garis sendi
    - Garis putus-putus batas SSF y = y_mid + T * sw dengan label kecil 'T'
    - Tangan dengan dy > T digambar sebagai lingkaran kosong merah (dibuang SSF)
    - Tidak ada teks lain di dalam gambar
    """
    h, w = frame.shape[:2]
    out = frame.copy()
    peak_f = peak_info["peak_frame"]
    
    # 1. Parse seluruh 54 titik kunci ke piksel asli
    body_pts: Dict[str, Tuple[float, float]] = {}
    for name in BODY_IDENTIFIERS:
        px = json.loads(row[f"{name}_X"])[peak_f] * w
        py = json.loads(row[f"{name}_Y"])[peak_f] * h
        body_pts[name] = (px, py)
        
    lh_pts: Dict[str, Tuple[float, float]] = {}
    for name in HAND_IDENTIFIERS:
        px = json.loads(row[f"{name}_left_X"])[peak_f] * w
        py = json.loads(row[f"{name}_left_Y"])[peak_f] * h
        lh_pts[name] = (px, py)
        
    rh_pts: Dict[str, Tuple[float, float]] = {}
    for name in HAND_IDENTIFIERS:
        px = json.loads(row[f"{name}_right_X"])[peak_f] * w
        py = json.loads(row[f"{name}_right_Y"])[peak_f] * h
        rh_pts[name] = (px, py)

    # 2. BURAMKAN WAJAH sebelum menggambar overlay
    out = blur_face(out, body_pts)
    
    # Skala visual adaptif terhadap resolusi
    scale = w / 1920.0
    r_body = max(3, int(round(5 * scale)))
    r_hand = max(3, int(round(5 * scale)))
    thick_bone = max(2, int(round(2.5 * scale)))
    thick_line = max(2, int(round(2.0 * scale)))
    
    # Skema warna (format BGR OpenCV):
    COLOR_BODY = (75, 75, 75)          # Abu-abu tua
    COLOR_RIGHT = (235, 120, 20)       # Biru cerah (Right hand)
    COLOR_LEFT = (20, 130, 245)        # Oranye cerah (Left hand)
    COLOR_SSF_LINE = (0, 0, 220)       # Merah batas SSF
    COLOR_DISCARD = (0, 0, 230)        # Merah lingkaran kosong dibuang

    # 3. Gambar Garis Horizontal Putus-putus Batas SSF: y = y_mid + T * sw
    y_threshold = int(round(peak_info["y_mid"] + T * peak_info["shoulder_width"]))
    if 0 <= y_threshold < h:
        dash_l = int(round(16 * scale))
        gap_l = int(round(10 * scale))
        draw_dashed_horizontal_line(out, y_threshold, COLOR_SSF_LINE, thickness=thick_line, dash_len=dash_l, gap_len=gap_l)
        
        # Label kecil "T" di ujung garis
        font_scale = 0.8 * scale
        text_x = int(w - round(45 * scale))
        text_y = int(y_threshold - round(8 * scale))
        # Outline putih agar terbaca di latar apapun
        cv2.putText(out, "T", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(out, "T", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, COLOR_SSF_LINE, 2, cv2.LINE_AA)

    # 4. Gambar Tubuh (12 titik)
    # Garis tulang tubuh
    for name1, name2 in BODY_CONNECTIONS:
        p1 = body_pts[name1]
        p2 = body_pts[name2]
        if (p1[0] > 0 or p1[1] > 0) and (p2[0] > 0 or p2[1] > 0):
            pt1 = (int(round(p1[0])), int(round(p1[1])))
            pt2 = (int(round(p2[0])), int(round(p2[1])))
            cv2.line(out, pt1, pt2, COLOR_BODY, thick_bone, cv2.LINE_AA)
            
    # Titik tubuh
    for name in BODY_IDENTIFIERS:
        p = body_pts[name]
        if p[0] > 0 or p[1] > 0:
            pt = (int(round(p[0])), int(round(p[1])))
            cv2.circle(out, pt, r_body, COLOR_BODY, -1, cv2.LINE_AA)
            cv2.circle(out, pt, r_body + 1, (40, 40, 40), 1, cv2.LINE_AA)

    # 5. Gambar Tangan Kiri (21 titik)
    lh_filtered = peak_info["lh_filtered"]
    # Periksa apakah tangan kiri terdeteksi pada frame ini
    lh_has_detection = any(p[0] > 0 or p[1] > 0 for p in lh_pts.values())
    
    if lh_has_detection:
        if lh_filtered:
            # Tangan kiri DIBUANG SSF: garis tipis merah + lingkaran KOSONG merah
            for name1, name2 in HAND_CONNECTIONS:
                p1, p2 = lh_pts[name1], lh_pts[name2]
                if (p1[0] > 0 or p1[1] > 0) and (p2[0] > 0 or p2[1] > 0):
                    pt1 = (int(round(p1[0])), int(round(p1[1])))
                    pt2 = (int(round(p2[0])), int(round(p2[1])))
                    cv2.line(out, pt1, pt2, (0, 0, 180), 1, cv2.LINE_AA)
                    
            for name, p in lh_pts.items():
                if p[0] > 0 or p[1] > 0:
                    pt = (int(round(p[0])), int(round(p[1])))
                    # Lingkaran kosong merah (thickness=2)
                    cv2.circle(out, pt, r_hand + 2, COLOR_DISCARD, 2, cv2.LINE_AA)
        else:
            # Tangan kiri DIPERTAHANKAN SSF: garis oranye + titik padat oranye
            for name1, name2 in HAND_CONNECTIONS:
                p1, p2 = lh_pts[name1], lh_pts[name2]
                if (p1[0] > 0 or p1[1] > 0) and (p2[0] > 0 or p2[1] > 0):
                    pt1 = (int(round(p1[0])), int(round(p1[1])))
                    pt2 = (int(round(p2[0])), int(round(p2[1])))
                    cv2.line(out, pt1, pt2, COLOR_LEFT, thick_bone, cv2.LINE_AA)
                    
            for name, p in lh_pts.items():
                if p[0] > 0 or p[1] > 0:
                    pt = (int(round(p[0])), int(round(p[1])))
                    cv2.circle(out, pt, r_hand, COLOR_LEFT, -1, cv2.LINE_AA)
                    cv2.circle(out, pt, r_hand + 1, (10, 80, 180), 1, cv2.LINE_AA)

    # 6. Gambar Tangan Kanan (21 titik)
    rh_filtered = peak_info["rh_filtered"]
    rh_has_detection = any(p[0] > 0 or p[1] > 0 for p in rh_pts.values())
    
    if rh_has_detection:
        if rh_filtered:
            # Tangan kanan DIBUANG SSF
            for name1, name2 in HAND_CONNECTIONS:
                p1, p2 = rh_pts[name1], rh_pts[name2]
                if (p1[0] > 0 or p1[1] > 0) and (p2[0] > 0 or p2[1] > 0):
                    pt1 = (int(round(p1[0])), int(round(p1[1])))
                    pt2 = (int(round(p2[0])), int(round(p2[1])))
                    cv2.line(out, pt1, pt2, (0, 0, 180), 1, cv2.LINE_AA)
                    
            for name, p in rh_pts.items():
                if p[0] > 0 or p[1] > 0:
                    pt = (int(round(p[0])), int(round(p[1])))
                    cv2.circle(out, pt, r_hand + 2, COLOR_DISCARD, 2, cv2.LINE_AA)
        else:
            # Tangan kanan DIPERTAHANKAN SSF: garis biru + titik padat biru
            for name1, name2 in HAND_CONNECTIONS:
                p1, p2 = rh_pts[name1], rh_pts[name2]
                if (p1[0] > 0 or p1[1] > 0) and (p2[0] > 0 or p2[1] > 0):
                    pt1 = (int(round(p1[0])), int(round(p1[1])))
                    pt2 = (int(round(p2[0])), int(round(p2[1])))
                    cv2.line(out, pt1, pt2, COLOR_RIGHT, thick_bone, cv2.LINE_AA)
                    
            for name, p in rh_pts.items():
                if p[0] > 0 or p[1] > 0:
                    pt = (int(round(p[0])), int(round(p[1])))
                    cv2.circle(out, pt, r_hand, COLOR_RIGHT, -1, cv2.LINE_AA)
                    cv2.circle(out, pt, r_hand + 1, (160, 80, 10), 1, cv2.LINE_AA)

    return out


def create_contact_sheet(
    rendered_frames: List[Dict[str, Any]],
    output_path: Path,
    tile_w: int = 640,
    tile_h: int = 360,
    label_h: int = 38
) -> np.ndarray:
    """
    Membuat lembar kontak (contact sheet) 3 baris x 3 kolom dengan
    label kecil video_id di bawah setiap gambar.
    """
    pad = 12
    cols = 3
    rows = 3
    
    total_tile_h = tile_h + label_h
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * total_tile_h + (rows + 1) * pad
    
    sheet = np.full((sheet_h, sheet_w, 3), 245, dtype=np.uint8)  # Latar abu-abu sangat muda bersih
    
    for i, item in enumerate(rendered_frames):
        r = i // cols
        c = i % cols
        
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (total_tile_h + pad)
        
        # Resize frame ke ukuran seragam tile
        img_resized = cv2.resize(item["frame"], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        sheet[y0:y0 + tile_h, x0:x0 + tile_w] = img_resized
        
        # Bingkai tipis di sekeliling gambar
        cv2.rectangle(sheet, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (180, 180, 180), 1)
        
        # Kotak label di bawah gambar
        y_lbl = y0 + tile_h
        cv2.rectangle(sheet, (x0, y_lbl), (x0 + tile_w, y_lbl + label_h), (255, 255, 255), -1)
        cv2.rectangle(sheet, (x0, y_lbl), (x0 + tile_w - 1, y_lbl + label_h - 1), (200, 200, 200), 1)
        
        # Teks label video_id
        label_text = f"({item['panel']}) {item['video_id']} [{item['kata']}] f{item['peak_frame']}"
        cv2.putText(
            sheet,
            label_text,
            (x0 + 12, y_lbl + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 40, 40),
            1,
            cv2.LINE_AA
        )
        
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)
    return sheet


def main():
    print("=" * 80)
    print("MEMBUAT BAHAN GAMBAR 3 PAPER: OVERLAY 54 TITIK KUNCI MEDIAPIPE DENGAN SSF")
    print("=" * 80)
    
    T = load_b4_threshold()
    print(f"Ambang batas SSF fold B4: T = {T:.4f} (thresholds.json)\n")
    
    # 1. Baca metadata & SPOTER CSV
    meta_df, train_df, test_df = load_spoter_csv_data()
    candidates = get_candidate_definitions()
    
    # Cetak Tabel Kandidat Video
    print("-" * 105)
    print(f"{'Panel':<6} | {'Video ID':<26} | {'Penutur':<7} | {'Label':<5} | {'Kata':<14} | {'Alasan Pemilihan'}")
    print("-" * 105)
    for c in candidates:
        print(f"{c['panel']:<6} | {c['video_id']:<26} | P{c['signer']:<6} | {c['label']:<5} | {c['kata']:<14} | {c['alasan']}")
    print("-" * 105)
    print()
    
    out_dir = REPO_ROOT / "results" / "figures" / "fig3_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    rendered_list = []
    evaluation_summary = []
    
    print("Memproses kandidat dan merender frame puncak...")
    print("-" * 105)
    print(f"{'Panel':<5} | {'Video ID':<26} | {'Frame':<5} | {'dy_Kanan':<9} | {'SSF Kanan':<10} | {'dy_Kiri':<9} | {'SSF Kiri':<10} | {'Resolusi'}")
    print("-" * 105)
    
    for c in candidates:
        vid = c["video_id"]
        panel = c["panel"]
        
        # Ambil baris CSV yang sesuai
        if vid in test_df.index:
            row = test_df.loc[vid]
        elif vid in train_df.index:
            row = train_df.loc[vid]
        else:
            raise KeyError(f"Video {vid} tidak ditemukan di B4_train.csv maupun B4_test.csv!")
            
        w = float(meta_df.loc[vid, "width"])
        h = float(meta_df.loc[vid, "height"])
        
        # 2. Cari frame puncak isyarat & hitung SSF
        peak_info = find_peak_frame(row, w, h, T)
        peak_f = peak_info["peak_frame"]
        
        # 3. Ekstrak frame asli dari video MP4
        video_path = REPO_ROOT / "data" / "raw_videos" / f"{vid}.mp4"
        raw_frame = extract_specific_frame(video_path, peak_f)
        
        # 4. Render overlay
        overlay_frame = render_overlay(raw_frame, row, peak_info, T)
        
        # 5. Simpan frame individu dalam resolusi asli
        single_out_path = out_dir / f"{panel}_{vid}_f{peak_f}.png"
        cv2.imwrite(str(single_out_path), overlay_frame)
        
        rendered_list.append({
            "panel": panel,
            "video_id": vid,
            "kata": c["kata"],
            "peak_frame": peak_f,
            "frame": overlay_frame
        })
        
        # Format string untuk status penyaringan
        rh_status = "DISARING" if peak_info["rh_filtered"] else "LOLOS"
        if peak_info["lw_detected"]:
            lh_dy_str = f"{peak_info['dy_lh']:+.3f}"
            lh_status = "DISARING" if peak_info["lh_filtered"] else "LOLOS"
        else:
            lh_dy_str = "N/A"
            lh_status = "TIDAK ADA"
            
        rh_dy_str = f"{peak_info['dy_rh']:+.3f}"
        res_str = f"{int(w)}x{int(h)}"
        
        print(f"{panel:<5} | {vid:<26} | {peak_f:<5} | {rh_dy_str:<9} | {rh_status:<10} | {lh_dy_str:<9} | {lh_status:<10} | {res_str}")
        
        evaluation_summary.append({
            "panel": panel,
            "video_id": vid,
            "signer": c["signer"],
            "label": c["label"],
            "kata": c["kata"],
            "peak_frame": peak_f,
            "dy_rh": peak_info["dy_rh"],
            "rh_filtered": peak_info["rh_filtered"],
            "lw_detected": peak_info["lw_detected"],
            "dy_lh": peak_info["dy_lh"],
            "lh_filtered": peak_info["lh_filtered"],
            "file": single_out_path.name
        })
        
    print("-" * 105)
    print()
    
    # 6. Buat Lembar Kontak (Contact Sheet) 3x3
    contact_sheet_path = out_dir / "contact_sheet.png"
    create_contact_sheet(rendered_list, contact_sheet_path)
    print(f"Contact sheet tersimpan di: {contact_sheet_path}")
    print(f"9 Gambar kandidat tersimpan di: {out_dir}")
    print("\nProses selesai dengan sukses!")


if __name__ == "__main__":
    main()
