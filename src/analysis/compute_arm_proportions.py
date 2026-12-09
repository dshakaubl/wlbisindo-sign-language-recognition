"""
Pengukuran proporsi lengan dan pembingkaian kamera per penutur (Tahap 11).

Metrik yang dihitung untuk frame dengan pose terdeteksi (present[:, 0] == True):
1. Lebar bahu (jarak bahu kiri ke bahu kanan) dalam piksel dan relatif terhadap lebar frame.
2. Panjang lengan atas kiri & kanan (bahu ke siku) dalam piksel dan rasio terhadap lebar bahu.
3. Panjang lengan bawah kiri & kanan (siku ke pergelangan) dalam piksel dan rasio terhadap lebar bahu.
4. Posisi pusat bahu relatif terhadap lebar dan tinggi frame (indikator framing & skala).

Agregasi:
- Median per video (dari frame-frame yang valid)
- Median dan IQR (Interquartile Range = Q3 - Q1) per penutur (0, 1, 2, 3, 4) dan seluruh penutur.

Output:
- results/tables/proporsi_lengan_per_penutur.csv
- results/tables/proporsi_lengan_per_video.csv (data rinci per video)
- results/figures/proporsi_lengan_boxplot.png
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def compute_video_proportions(meta_df: pd.DataFrame, kp_dir: Path) -> pd.DataFrame:
    records = []
    
    # Body keypoint indices (dari extract_mediapipe.py):
    # 6: rightShoulder, 7: leftShoulder
    # 8: rightElbow, 9: leftElbow
    # 10: rightWrist, 11: leftWrist
    
    for idx, row in meta_df.iterrows():
        vid = row["video_id"]
        signer_id = int(row["signer_id"])
        label = int(row["label"])
        w = float(row["width"])
        h = float(row["height"])
        
        npz_file = kp_dir / f"{vid}.npz"
        if not npz_file.exists():
            continue
            
        data = np.load(npz_file)
        kp = data["kp"]          # (T, 54, 2)
        present = data["present"]  # (T, 3) [pose, left_hand, right_hand]
        
        # Filter frame dengan pose terdeteksi
        valid = present[:, 0]
        if not np.any(valid):
            continue
            
        kp_valid = kp[valid]
        
        # Koordinat dalam piksel
        x = kp_valid[:, :, 0] * w
        y = kp_valid[:, :, 1] * h
        
        # 1. Lebar bahu (bahu kiri 7 - bahu kanan 6)
        dx_sh = x[:, 7] - x[:, 6]
        dy_sh = y[:, 7] - y[:, 6]
        shoulder_width_px = np.hypot(dx_sh, dy_sh)
        
        # Hindari pembagian dengan nol jika ada lebar bahu <= 0
        safe_sh_w = np.where(shoulder_width_px > 1e-4, shoulder_width_px, np.nan)
        
        # 2. Panjang lengan atas (kiri: bahu 7 ke siku 9, kanan: bahu 6 ke siku 8)
        upper_arm_l_px = np.hypot(x[:, 7] - x[:, 9], y[:, 7] - y[:, 9])
        upper_arm_r_px = np.hypot(x[:, 6] - x[:, 8], y[:, 6] - y[:, 8])
        
        # 3. Panjang lengan bawah (kiri: siku 9 ke pergelangan 11, kanan: siku 8 ke pergelangan 10)
        forearm_l_px = np.hypot(x[:, 9] - x[:, 11], y[:, 9] - y[:, 11])
        forearm_r_px = np.hypot(x[:, 8] - x[:, 10], y[:, 8] - y[:, 10])
        
        # 4. Rasio terhadap lebar bahu
        ratio_ua_l = upper_arm_l_px / safe_sh_w
        ratio_ua_r = upper_arm_r_px / safe_sh_w
        ratio_fa_l = forearm_l_px / safe_sh_w
        ratio_fa_r = forearm_r_px / safe_sh_w
        
        # 5. Skala dan pembingkaian (framing) relatif terhadap frame
        shoulder_w_rel = shoulder_width_px / w
        center_sh_x_rel = ((x[:, 6] + x[:, 7]) / 2.0) / w
        center_sh_y_rel = ((y[:, 6] + y[:, 7]) / 2.0) / h
        
        # Hitung median per video
        records.append({
            "video_id": vid,
            "signer_id": signer_id,
            "label": label,
            "width": w,
            "height": h,
            "n_valid_frames": int(np.sum(valid)),
            "lebar_bahu_px": float(np.nanmedian(shoulder_width_px)),
            "lengan_atas_kiri_px": float(np.nanmedian(upper_arm_l_px)),
            "lengan_atas_kanan_px": float(np.nanmedian(upper_arm_r_px)),
            "lengan_bawah_kiri_px": float(np.nanmedian(forearm_l_px)),
            "lengan_bawah_kanan_px": float(np.nanmedian(forearm_r_px)),
            "rasio_lengan_atas_kiri": float(np.nanmedian(ratio_ua_l)),
            "rasio_lengan_atas_kanan": float(np.nanmedian(ratio_ua_r)),
            "rasio_lengan_bawah_kiri": float(np.nanmedian(ratio_fa_l)),
            "rasio_lengan_bawah_kanan": float(np.nanmedian(ratio_fa_r)),
            "lebar_bahu_rel_frame": float(np.nanmedian(shoulder_w_rel)),
            "pusat_bahu_x_rel": float(np.nanmedian(center_sh_x_rel)),
            "pusat_bahu_y_rel": float(np.nanmedian(center_sh_y_rel)),
        })
        
    return pd.DataFrame(records)


def compute_signer_aggregates(df_vids: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "lebar_bahu_px",
        "lengan_atas_kiri_px",
        "lengan_atas_kanan_px",
        "lengan_bawah_kiri_px",
        "lengan_bawah_kanan_px",
        "rasio_lengan_atas_kiri",
        "rasio_lengan_atas_kanan",
        "rasio_lengan_bawah_kiri",
        "rasio_lengan_bawah_kanan",
        "lebar_bahu_rel_frame",
        "pusat_bahu_x_rel",
        "pusat_bahu_y_rel",
    ]
    
    rows = []
    
    # Per penutur 0..4
    signers = sorted(df_vids["signer_id"].unique())
    for s in signers:
        sub = df_vids[df_vids["signer_id"] == s]
        row_dict = {
            "penutur": f"Penutur {s}",
            "signer_id": int(s),
            "n_video": len(sub),
        }
        for m in metrics:
            med = float(np.median(sub[m]))
            q25 = float(np.percentile(sub[m], 25))
            q75 = float(np.percentile(sub[m], 75))
            iqr = float(q75 - q25)
            
            # Format presisi: piksel 1 desimal, rasio 3 desimal
            if "_px" in m:
                row_dict[f"{m}_median"] = round(med, 1)
                row_dict[f"{m}_iqr"] = round(iqr, 1)
            else:
                row_dict[f"{m}_median"] = round(med, 4)
                row_dict[f"{m}_iqr"] = round(iqr, 4)
                
        rows.append(row_dict)
        
    # Keseluruhan penutur
    overall_dict = {
        "penutur": "Semua Penutur",
        "signer_id": -1,
        "n_video": len(df_vids),
    }
    for m in metrics:
        med = float(np.median(df_vids[m]))
        q25 = float(np.percentile(df_vids[m], 25))
        q75 = float(np.percentile(df_vids[m], 75))
        iqr = float(q75 - q25)
        if "_px" in m:
            overall_dict[f"{m}_median"] = round(med, 1)
            overall_dict[f"{m}_iqr"] = round(iqr, 1)
        else:
            overall_dict[f"{m}_median"] = round(med, 4)
            overall_dict[f"{m}_iqr"] = round(iqr, 4)
            
    rows.append(overall_dict)
    return pd.DataFrame(rows)


def plot_boxplots(df_vids: pd.DataFrame, out_path: Path):
    signers = sorted(df_vids["signer_id"].unique())
    n_signers = len(signers)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Analisis Proporsi Lengan dan Pembingkaian Kamera per Penutur (WL-BISINDO)", fontsize=16, fontweight="bold")
    
    # Helper to prepare grouped boxplot data
    def get_data_per_signer(col_name):
        return [df_vids[df_vids["signer_id"] == s][col_name].dropna().values for s in signers]

    # 1. Rasio Lengan Atas (Bahu-Siku / Lebar Bahu)
    ax = axes[0, 0]
    data_ua_l = get_data_per_signer("rasio_lengan_atas_kiri")
    data_ua_r = get_data_per_signer("rasio_lengan_atas_kanan")
    positions = np.arange(n_signers)
    width = 0.35
    bp1 = ax.boxplot(data_ua_l, positions=positions - width/2, widths=width*0.8, patch_artist=True,
                     boxprops=dict(facecolor="#2b5c8f", color="#2b5c8f"),
                     medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    bp2 = ax.boxplot(data_ua_r, positions=positions + width/2, widths=width*0.8, patch_artist=True,
                     boxprops=dict(facecolor="#d95f02", color="#d95f02"),
                     medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"S{s}" for s in signers])
    ax.set_title("Rasio Lengan Atas (Bahu-Siku / Lebar Bahu)", fontweight="bold")
    ax.set_xlabel("Penutur (Signer ID)")
    ax.set_ylabel("Rasio terhadap Lebar Bahu")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Kiri", "Kanan"], loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 2. Rasio Lengan Bawah (Siku-Pergelangan / Lebar Bahu)
    ax = axes[0, 1]
    data_fa_l = get_data_per_signer("rasio_lengan_bawah_kiri")
    data_fa_r = get_data_per_signer("rasio_lengan_bawah_kanan")
    bp1 = ax.boxplot(data_fa_l, positions=positions - width/2, widths=width*0.8, patch_artist=True,
                     boxprops=dict(facecolor="#2b5c8f", color="#2b5c8f"),
                     medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    bp2 = ax.boxplot(data_fa_r, positions=positions + width/2, widths=width*0.8, patch_artist=True,
                     boxprops=dict(facecolor="#d95f02", color="#d95f02"),
                     medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"S{s}" for s in signers])
    ax.set_title("Rasio Lengan Bawah (Siku-Pergelangan / Lebar Bahu)", fontweight="bold")
    ax.set_xlabel("Penutur (Signer ID)")
    ax.set_ylabel("Rasio terhadap Lebar Bahu")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Kiri", "Kanan"], loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 3. Skala Penutur: Lebar Bahu Relatif terhadap Lebar Frame (px / width)
    ax = axes[0, 2]
    data_sh_rel = get_data_per_signer("lebar_bahu_rel_frame")
    bp = ax.boxplot(data_sh_rel, positions=positions, widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor="#1b9e77", color="#1b9e77"),
                    medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"S{s}" for s in signers])
    ax.set_title("Skala Penutur: Lebar Bahu Relatif Frame", fontweight="bold")
    ax.set_xlabel("Penutur (Signer ID)")
    ax.set_ylabel("Lebar Bahu / Frame Width")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 4. Panjang Segmen Absolut dalam Piksel
    ax = axes[1, 0]
    data_sh_px = get_data_per_signer("lebar_bahu_px")
    data_ua_px = get_data_per_signer("lengan_atas_kanan_px")
    data_fa_px = get_data_per_signer("lengan_bawah_kanan_px")
    w3 = 0.25
    b1 = ax.boxplot(data_sh_px, positions=positions - w3, widths=w3*0.8, patch_artist=True,
                    boxprops=dict(facecolor="#7570b3", color="#7570b3"),
                    medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    b2 = ax.boxplot(data_ua_px, positions=positions, widths=w3*0.8, patch_artist=True,
                    boxprops=dict(facecolor="#e7298a", color="#e7298a"),
                    medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    b3 = ax.boxplot(data_fa_px, positions=positions + w3, widths=w3*0.8, patch_artist=True,
                    boxprops=dict(facecolor="#66a61e", color="#66a61e"),
                    medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"S{s}" for s in signers])
    ax.set_title("Panjang Segmen Absolut (Piksel)", fontweight="bold")
    ax.set_xlabel("Penutur (Signer ID)")
    ax.set_ylabel("Panjang (Piksel)")
    ax.legend([b1["boxes"][0], b2["boxes"][0], b3["boxes"][0]],
              ["Lebar Bahu", "Lengan Atas (Ka)", "Lengan Bawah (Ka)"], loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 5. Framing Horizontal: Pusat Bahu X Relatif
    ax = axes[1, 1]
    data_cx = get_data_per_signer("pusat_bahu_x_rel")
    bp = ax.boxplot(data_cx, positions=positions, widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor="#386cb0", color="#386cb0"),
                    medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.7, label="Pusat Frame (0.50)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"S{s}" for s in signers])
    ax.set_title("Framing Horizontal: Pusat Bahu X / Width", fontweight="bold")
    ax.set_xlabel("Penutur (Signer ID)")
    ax.set_ylabel("Pusat Bahu X Relatif")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 6. Framing Vertikal: Pusat Bahu Y Relatif
    ax = axes[1, 2]
    data_cy = get_data_per_signer("pusat_bahu_y_rel")
    bp = ax.boxplot(data_cy, positions=positions, widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor="#f0027f", color="#f0027f"),
                    medianprops=dict(color="yellow", linewidth=1.5), showfliers=False)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"S{s}" for s in signers])
    ax.set_title("Framing Vertikal: Pusat Bahu Y / Height", fontweight="bold")
    ax.set_xlabel("Penutur (Signer ID)")
    ax.set_ylabel("Pusat Bahu Y Relatif")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Gambar boxplot tersimpan di: {out_path}")



def main():
    kp_dir = REPO_ROOT / "data" / "keypoints"
    meta_path = kp_dir / "meta.csv"
    tables_dir = REPO_ROOT / "results" / "tables"
    figures_dir = REPO_ROOT / "results" / "figures"
    
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Membaca metadata dari: {meta_path}")
    meta_df = pd.read_csv(meta_path)
    print(f"Total video metadata: {len(meta_df)}")
    
    print("Menghitung proporsi lengan dan pembingkaian kamera per video...")
    df_vids = compute_video_proportions(meta_df, kp_dir)
    print(f"Berhasil memproses {len(df_vids)} video.")
    
    out_vids_csv = tables_dir / "proporsi_lengan_per_video.csv"
    df_vids.to_csv(out_vids_csv, index=False)
    print(f"Tabel rinci per video tersimpan di: {out_vids_csv}")
    
    print("Menghitung median dan IQR per penutur...")
    df_signers = compute_signer_aggregates(df_vids)
    
    out_signers_csv = tables_dir / "proporsi_lengan_per_penutur.csv"
    df_signers.to_csv(out_signers_csv, index=False)
    print(f"Tabel ringkasan per penutur tersimpan di: {out_signers_csv}")
    
    out_fig = figures_dir / "proporsi_lengan_boxplot.png"
    print("Membuat gambar boxplot...")
    plot_boxplots(df_vids, out_fig)
    print("Selesai menghitung proporsi lengan!")


if __name__ == "__main__":
    main()
