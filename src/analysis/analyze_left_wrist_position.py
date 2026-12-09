"""
Analisis Posisi Tangan Kiri dalam Koordinat Tubuh (Tahap 11b).

Untuk setiap frame dengan tangan kiri terdeteksi, hitung posisi pergelangan tangan kiri
(titik tangan 'wrist', indeks landmark 12) relatif terhadap pusat bahu,
dalam satuan lebar bahu:
- dx = (x_wrist - x_center_shoulder) / shoulder_width
- dy = (y_wrist - y_center_shoulder) / shoulder_width  (dy positif = ke bawah)

Perbandingan Distribusi:
a. Penutur 3, kata satu tangan (kelompok Terdeteksi) — tangan kiri diam di paha/pangkuan
b. Semua penutur, kata dua tangan (label 8, 17, 25, 27) — tangan kiri aktif berisyarat

Output:
- results/tables/left_wrist_position.csv
- results/figures/left_wrist_position.png
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TWO_HANDED_LABELS = {8, 17, 25, 27}  # Motor, Bagaimana, Teman, Rumah


def extract_wrist_coordinates() -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    meta_path = REPO_ROOT / "data" / "keypoints" / "meta.csv"
    meta_df = pd.read_csv(meta_path)
    
    # Kelompok a: Penutur 3, kata 1-tangan, left_hand_pct > 40.0% (Kelompok Terdeteksi)
    s3_terdeteksi_vids = set(meta_df[
        (meta_df["signer_id"] == 3) & 
        (~meta_df["label"].isin(TWO_HANDED_LABELS)) & 
        (meta_df["left_hand_pct"] > 40.0)
    ]["video_id"])
    
    # Kelompok b: Semua penutur, kata 2-tangan (label in TWO_HANDED_LABELS)
    dua_tangan_vids = set(meta_df[meta_df["label"].isin(TWO_HANDED_LABELS)]["video_id"])
    
    pts_a = []
    pts_b = []
    
    kp_dir = REPO_ROOT / "data" / "keypoints"
    
    for idx, row in meta_df.iterrows():
        vid = row["video_id"]
        is_a = vid in s3_terdeteksi_vids
        is_b = vid in dua_tangan_vids
        if not (is_a or is_b):
            continue
            
        npz_file = kp_dir / f"{vid}.npz"
        if not npz_file.exists():
            continue
            
        data = np.load(npz_file)
        kp = data["kp"]          # (T, 54, 2)
        present = data["present"]  # (T, 3) [pose, left_hand, right_hand]
        
        # Valid jika pose OK dan left_hand OK
        valid = present[:, 0] & present[:, 1]
        if not np.any(valid):
            continue
            
        w = float(row["width"])
        h = float(row["height"])
        
        kp_v = kp[valid]
        
        # Koordinat dalam piksel:
        # 6: rightShoulder, 7: leftShoulder
        # 12: wrist (tangan kiri dari hand landmarks MediaPipe)
        x_rs = kp_v[:, 6, 0] * w
        y_rs = kp_v[:, 6, 1] * h
        x_ls = kp_v[:, 7, 0] * w
        y_ls = kp_v[:, 7, 1] * h
        
        x_lw = kp_v[:, 12, 0] * w
        y_lw = kp_v[:, 12, 1] * h
        
        shoulder_width = np.sqrt((x_ls - x_rs) ** 2 + (y_ls - y_rs) ** 2)
        valid_sw = shoulder_width > 1e-3
        if not np.any(valid_sw):
            continue
            
        x_mid = (x_ls + x_rs) / 2.0
        y_mid = (y_ls + y_rs) / 2.0
        
        dx = (x_lw[valid_sw] - x_mid[valid_sw]) / shoulder_width[valid_sw]
        dy = (y_lw[valid_sw] - y_mid[valid_sw]) / shoulder_width[valid_sw]
        
        for x_val, y_val in zip(dx, dy):
            if is_a:
                pts_a.append((x_val, y_val))
            if is_b:
                pts_b.append((x_val, y_val))
                
    pts_a = np.array(pts_a, dtype=np.float32)
    pts_b = np.array(pts_b, dtype=np.float32)
    return pts_a, pts_b, meta_df


def main():
    print("Mengekstrak posisi pergelangan tangan kiri (wrist) dalam koordinat tubuh...")
    pts_a, pts_b, meta_df = extract_wrist_coordinates()
    
    print(f"Total frame (a) Penutur 3 kata 1-tangan (diam): {len(pts_a)}")
    print(f"Total frame (b) Semua penutur kata 2-tangan (aktif): {len(pts_b)}")
    
    dx_a, dy_a = pts_a[:, 0], pts_a[:, 1]
    dx_b, dy_b = pts_b[:, 0], pts_b[:, 1]
    
    # Hitung batas pemisah dy*
    thresholds = [1.30, 1.35, 1.40, 1.42, 1.45, 1.50]
    
    # 1. Tabel left_wrist_position.csv
    # Ringkasan statistik per kelompok + evaluasi threshold
    rows = []
    
    # Statistik dasar kelompok
    for name, dx, dy, label_str, n_frames in [
        ("Penutur 3 (1-tangan diam, Terdeteksi)", dx_a, dy_a, "tangan_kiri_diam", len(pts_a)),
        ("Semua Penutur (2-tangan aktif)", dx_b, dy_b, "tangan_kiri_aktif", len(pts_b))
    ]:
        row = {
            "kelompok": name,
            "kondisi": label_str,
            "n_frame": n_frames,
            "dy_median": round(float(np.median(dy)), 4),
            "dy_p5": round(float(np.percentile(dy, 5)), 4),
            "dy_p25": round(float(np.percentile(dy, 25)), 4),
            "dy_p75": round(float(np.percentile(dy, 75)), 4),
            "dy_p95": round(float(np.percentile(dy, 95)), 4),
            "dy_iqr": round(float(np.percentile(dy, 75) - np.percentile(dy, 25)), 4),
            "dx_median": round(float(np.median(dx)), 4),
            "dx_p5": round(float(np.percentile(dx, 5)), 4),
            "dx_p25": round(float(np.percentile(dx, 25)), 4),
            "dx_p75": round(float(np.percentile(dx, 75)), 4),
            "dx_p95": round(float(np.percentile(dx, 95)), 4),
            "dx_iqr": round(float(np.percentile(dx, 75) - np.percentile(dx, 25)), 4),
        }
        # Tambahkan persentase di bawah ambang batas (dy > threshold)
        for th in thresholds:
            th_str = f"pct_di_bawah_dy_{str(th).replace('.', '_')}"
            row[th_str] = round(float(np.mean(dy > th) * 100.0), 2)
        rows.append(row)
        
    df_summary = pd.DataFrame(rows)
    out_table_path = REPO_ROOT / "results" / "tables" / "left_wrist_position.csv"
    out_table_path.parent.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(out_table_path, index=False)
    print(f"\nTabel posisi tangan kiri tersimpan di: {out_table_path}")
    
    # 2. Gambar left_wrist_position.png (Histogram 2D & Distribusi Marginal)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)
    
    # Panel 1: Histogram 2D Penutur 3 (Tangan Kiri Diam)
    ax1 = axes[0]
    h1 = ax1.hist2d(
        dx_a, dy_a, 
        bins=60, 
        range=[[-0.2, 1.2], [-0.5, 2.2]], 
        cmap="Blues", 
        cmin=1
    )
    plt.colorbar(h1[3], ax=ax1, label="Jumlah Frame")
    ax1.axhline(1.42, color="crimson", linestyle="--", linewidth=1.5, label="Batas dy = 1.42")
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    ax1.axvline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    # Tandai posisi pusat bahu (0, 0)
    ax1.scatter([0.0], [0.0], color="black", marker="+", s=100, label="Pusat Bahu (0, 0)")
    ax1.scatter([np.median(dx_a)], [np.median(dy_a)], color="darkblue", marker="o", s=60, label=f"Median ({np.median(dx_a):.2f}, {np.median(dy_a):.2f})")
    ax1.set_title("(a) Penutur 3: Kata 1-Tangan (Tangan Kiri Diam)\nKelompok Terdeteksi (8,156 frame)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("dx (relatif thd pusat bahu, dlm lebar bahu)", fontsize=10)
    ax1.set_ylabel("dy (ke bawah positif, dlm lebar bahu)", fontsize=10)
    ax1.set_xlim(-0.2, 1.2)
    ax1.set_ylim(2.2, -0.5)  # Dibalik agar dy positif mengarah ke bawah (koordinat tubuh visual)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.3)
    
    # Panel 2: Histogram 2D Semua Penutur (Kata 2-Tangan Aktif)
    ax2 = axes[1]
    h2 = ax2.hist2d(
        dx_b, dy_b, 
        bins=60, 
        range=[[-0.2, 1.2], [-0.5, 2.2]], 
        cmap="Oranges", 
        cmin=1
    )
    plt.colorbar(h2[3], ax=ax2, label="Jumlah Frame")
    ax2.axhline(1.42, color="crimson", linestyle="--", linewidth=1.5, label="Batas dy = 1.42")
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    ax2.axvline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    ax2.scatter([0.0], [0.0], color="black", marker="+", s=100, label="Pusat Bahu (0, 0)")
    ax2.scatter([np.median(dx_b)], [np.median(dy_b)], color="darkred", marker="o", s=60, label=f"Median ({np.median(dx_b):.2f}, {np.median(dy_b):.2f})")
    ax2.set_title("(b) Semua Penutur: Kata 2-Tangan (Tangan Kiri Aktif)\nLabel 8, 17, 25, 27 (8,149 frame)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("dx (relatif thd pusat bahu, dlm lebar bahu)", fontsize=10)
    ax2.set_ylabel("dy (ke bawah positif, dlm lebar bahu)", fontsize=10)
    ax2.set_xlim(-0.2, 1.2)
    ax2.set_ylim(2.2, -0.5)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    out_fig_path = REPO_ROOT / "results" / "figures" / "left_wrist_position.png"
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig_path, dpi=300)
    plt.close()
    print(f"Gambar histogram 2D tersimpan di: {out_fig_path}")


if __name__ == "__main__":
    main()
