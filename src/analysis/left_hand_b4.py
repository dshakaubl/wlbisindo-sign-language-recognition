"""Analisis Tangan Kiri Penutur 3 (Protokol B, Fold B4) dan Kandidat Varian Leksikal.

Tahap 9a:
1. Membaca predictions.csv (B4 SPOTER & SiFormer seeds 0, 1, 2) dan data/keypoints/meta.csv.
2. Menghasilkan results/tables/B4_left_hand_groups.csv (kelompok Terlihat, Tidak terlihat, Dua tangan).
3. Melakukan uji Fisher exact test per model (gabungan 3 seed & per seed).
4. Menghasilkan results/tables/B4_per_kata_left_hand.csv.
5. Menghasilkan visualisasi results/figures/B4_left_hand_vs_recall.png.
6. Menghasilkan results/tables/kandidat_varian_leksikal.csv.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

LABEL_TO_GLOSS: Dict[int, str] = {
    0: "Air",
    1: "Belajar",
    2: "Cari",
    3: "Hari",
    4: "Ingat",
    5: "Lagi",
    6: "Maaf",
    7: "Makan",
    8: "Motor",
    9: "Saya",
    10: "Terima kasih",
    11: "Tuli",
    12: "Apa",
    13: "Siapa",
    14: "Kapan",
    15: "Di mana",
    16: "Mengapa",
    17: "Bagaimana",
    18: "Merah",
    19: "Kuning",
    20: "Hijau",
    21: "Hitam",
    22: "Dengar",
    23: "Berangkat",
    24: "Datang",
    25: "Teman",
    26: "Keluarga",
    27: "Rumah",
    28: "Pagi",
    29: "Siang",
    30: "Sore",
    31: "Malam",
}

TWO_HANDED_LABELS = {8, 17, 25, 27}  # Motor, Bagaimana, Teman, Rumah


def parse_args():
    parser = argparse.ArgumentParser(description="Analisis tangan kiri penutur 3 (B4)")
    parser.add_argument(
        "--prod_b_dir",
        type=str,
        default="results/production/B",
        help="Direktori hasil produksi skenario B",
    )
    parser.add_argument(
        "--meta_path",
        type=str,
        default="data/keypoints/meta.csv",
        help="Path ke meta.csv keypoints",
    )
    parser.add_argument(
        "--b_per_kelas",
        type=str,
        default="results/tables/B_per_kelas.csv",
        help="Path ke file B_per_kelas.csv",
    )
    parser.add_argument(
        "--tables_dir",
        type=str,
        default="results/tables",
        help="Direktori keluaran tabel",
    )
    parser.add_argument(
        "--figures_dir",
        type=str,
        default="results/figures",
        help="Direktori keluaran figur",
    )
    return parser.parse_args()


def get_prediction_file(base_dir: Path, run_name: str) -> Path:
    candidates = [
        base_dir / run_name / "predictions.csv",
        base_dir / "results" / run_name / "predictions.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"File predictions.csv untuk {run_name} tidak ditemukan di {candidates}"
    )


def classify_kelompok(label: int, left_hand_pct: float) -> str:
    if label in TWO_HANDED_LABELS:
        return "Dua tangan"
    elif left_hand_pct > 40.0:
        return "Terdeteksi"
    else:
        return "Tidak terdeteksi"


def load_b4_data(prod_b_dir: Path, meta_path: Path):
    meta_df = pd.read_csv(meta_path)
    s3_meta = meta_df[meta_df["signer_id"] == 3].copy()
    s3_meta["kelompok"] = s3_meta.apply(
        lambda r: classify_kelompok(int(r["label"]), float(r["left_hand_pct"])),
        axis=1,
    )

    models = ["spoter", "siformer"]
    seeds = [0, 1, 2]

    run_dfs = {}
    for m in models:
        for s in seeds:
            run_name = f"B4_{m}_s{s}"
            pred_file = get_prediction_file(prod_b_dir, run_name)
            df_pred = pd.read_csv(pred_file)
            merged = df_pred.merge(
                s3_meta[["video_id", "left_hand_pct", "kelompok"]],
                on="video_id",
                how="left",
            )
            merged["correct"] = (merged["pred_top1"] == merged["label"]).astype(int)
            merged["model"] = "SPOTER" if m == "spoter" else "SiFormer"
            merged["seed"] = f"s{s}"
            run_dfs[(m, s)] = merged

    return meta_df, s3_meta, run_dfs


def generate_groups_table(run_dfs: dict) -> pd.DataFrame:
    rows = []
    groups_order = ["Terdeteksi", "Tidak terdeteksi", "Dua tangan"]

    for m_key, m_name in [("spoter", "SPOTER"), ("siformer", "SiFormer")]:
        seed_stats = {grp: [] for grp in groups_order}

        for s in [0, 1, 2]:
            df = run_dfs[(m_key, s)]
            for grp in groups_order:
                sub = df[df["kelompok"] == grp]
                n = len(sub)
                n_corr = int(sub["correct"].sum())
                acc = round((n_corr / n) * 100.0, 2) if n > 0 else 0.0

                rows.append({
                    "model": m_name,
                    "seed": f"s{s}",
                    "kelompok": grp,
                    "jumlah_video": n,
                    "jumlah_benar": n_corr,
                    "akurasi_top1": acc,
                })
                seed_stats[grp].append((n, n_corr, acc))

        # Rerata seed per model
        for grp in groups_order:
            n_val = seed_stats[grp][0][0]  # jumlah video per seed identik (169, 111, 40)
            avg_corr = round(np.mean([item[1] for item in seed_stats[grp]]), 2)
            avg_acc = round(np.mean([item[2] for item in seed_stats[grp]]), 2)

            rows.append({
                "model": m_name,
                "seed": "rerata",
                "kelompok": grp,
                "jumlah_video": n_val,
                "jumlah_benar": avg_corr,
                "akurasi_top1": avg_acc,
            })

    return pd.DataFrame(rows)


def run_fisher_test(run_dfs: dict):
    """
    Menghitung Fisher exact test antara kelompok 'Terdeteksi' vs 'Tidak terdeteksi' (kata satu tangan).
    Tabel kontingensi 2x2:
      baris 1: Terdeteksi [Benar, Salah]
      baris 2: Tidak terdeteksi [Benar, Salah]
    """
    print("\n" + "=" * 70)
    print(" UJI STATISTIK: FISHER EXACT TEST (TERDETEKSI vs TIDAK TERDETEKSI)")
    print("=" * 70)

    results = []
    for m_key, m_name in [("spoter", "SPOTER"), ("siformer", "SiFormer")]:
        pooled_ter_corr = 0
        pooled_ter_total = 0
        pooled_tid_corr = 0
        pooled_tid_total = 0

        for s in [0, 1, 2]:
            df = run_dfs[(m_key, s)]
            sub_ter = df[df["kelompok"] == "Terdeteksi"]
            sub_tid = df[df["kelompok"] == "Tidak terdeteksi"]

            c_ter = int(sub_ter["correct"].sum())
            n_ter = len(sub_ter)
            w_ter = n_ter - c_ter

            c_tid = int(sub_tid["correct"].sum())
            n_tid = len(sub_tid)
            w_tid = n_tid - c_tid

            table_seed = [[c_ter, w_ter], [c_tid, w_tid]]
            odds_seed, p_seed = stats.fisher_exact(table_seed)

            pooled_ter_corr += c_ter
            pooled_ter_total += n_ter
            pooled_tid_corr += c_tid
            pooled_tid_total += n_tid

            print(
                f"{m_name} s{s}: Terdeteksi({c_ter}/{n_ter}) vs Tidak terdeteksi({c_tid}/{n_tid}) "
                f"-> Odds Ratio = {odds_seed:.6f}, p-value = {p_seed:.3e}"
            )
            results.append({
                "model": m_name,
                "seed": f"s{s}",
                "c_terdeteksi": c_ter,
                "n_terdeteksi": n_ter,
                "c_tidak_terdeteksi": c_tid,
                "n_tidak_terdeteksi": n_tid,
                "odds_ratio": odds_seed,
                "p_value": p_seed,
            })

        # Gabungan 3 seed
        w_ter_pool = pooled_ter_total - pooled_ter_corr
        w_tid_pool = pooled_tid_total - pooled_tid_corr
        table_pool = [[pooled_ter_corr, w_ter_pool], [pooled_tid_corr, w_tid_pool]]
        odds_pool, p_pool = stats.fisher_exact(table_pool)

        print(
            f"{m_name} (Gabungan 3 seed): Terdeteksi({pooled_ter_corr}/{pooled_ter_total}) vs "
            f"Tidak terdeteksi({pooled_tid_corr}/{pooled_tid_total}) "
            f"-> Odds Ratio = {odds_pool:.6f}, p-value = {p_pool:.3e}"
        )
        results.append({
            "model": m_name,
            "seed": "gabungan_3_seed",
            "c_terdeteksi": pooled_ter_corr,
            "n_terdeteksi": pooled_ter_total,
            "c_tidak_terdeteksi": pooled_tid_corr,
            "n_tidak_terdeteksi": pooled_tid_total,
            "odds_ratio": odds_pool,
            "p_value": p_pool,
        })

    return results


def generate_per_kata_table(meta_df: pd.DataFrame, b_kelas_path: Path) -> pd.DataFrame:
    df_b_kelas = pd.read_csv(b_kelas_path)
    s3_meta = meta_df[meta_df["signer_id"] == 3]
    s_other_meta = meta_df[meta_df["signer_id"] != 3]

    rows = []
    for lbl in range(32):
        gloss = LABEL_TO_GLOSS[lbl]
        sub3 = s3_meta[s3_meta["label"] == lbl]
        sub_oth = s_other_meta[s_other_meta["label"] == lbl]

        med3 = round(float(sub3["left_hand_pct"].median()), 2)
        med_oth = round(float(sub_oth["left_hand_pct"].median()), 2)

        if lbl in TWO_HANDED_LABELS:
            grp = "Dua tangan"
        elif med3 > 40.0:
            grp = "Terdeteksi"
        else:
            grp = "Tidak terdeteksi"

        sp_val = df_b_kelas.loc[df_b_kelas["label"] == lbl, "SPOTER_B4"].values[0]
        si_val = df_b_kelas.loc[df_b_kelas["label"] == lbl, "SiFormer_B4"].values[0]
        mean_val = round((sp_val + si_val) / 2.0, 2)

        rows.append({
            "label": lbl,
            "kata": gloss,
            "median_left_hand_p3": med3,
            "median_left_hand_lain": med_oth,
            "kelompok": grp,
            "recall_spoter": sp_val,
            "recall_siformer": si_val,
            "recall_rerata": mean_val,
        })

    return pd.DataFrame(rows)


def plot_left_hand_vs_recall(df_per_kata: pd.DataFrame, output_path: Path):
    fig, ax = plt.subplots(figsize=(11, 6.8), dpi=300)

    # Shaded areas for groups
    ax.axvspan(-5, 40, color="#2ca02c", alpha=0.08, label="Wilayah Tangan Kiri ≤ 40% (Tidak Terdeteksi)")
    ax.axvspan(40, 105, color="#d62728", alpha=0.08, label="Wilayah Tangan Kiri > 40% (Terdeteksi)")
    ax.axvline(x=40, color="#555555", linestyle="--", linewidth=1.5, label="Ambang Batas 40%")

    # Filter data
    satu_tangan = df_per_kata[df_per_kata["kelompok"] != "Dua tangan"]
    dua_tangan = df_per_kata[df_per_kata["kelompok"] == "Dua tangan"]

    # SPOTER
    ax.scatter(
        satu_tangan["median_left_hand_p3"],
        satu_tangan["recall_spoter"],
        color="#1f77b4",
        marker="o",
        s=85,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.8,
        label="SPOTER (Satu tangan)",
        zorder=3,
    )
    ax.scatter(
        dua_tangan["median_left_hand_p3"],
        dua_tangan["recall_spoter"],
        color="#1f77b4",
        marker="*",
        s=240,
        alpha=0.95,
        edgecolors="#d62728",
        linewidths=1.5,
        label="SPOTER (Dua tangan)",
        zorder=4,
    )

    # SiFormer
    ax.scatter(
        satu_tangan["median_left_hand_p3"],
        satu_tangan["recall_siformer"],
        color="#ff7f0e",
        marker="^",
        s=85,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.8,
        label="SiFormer (Satu tangan)",
        zorder=3,
    )
    ax.scatter(
        dua_tangan["median_left_hand_p3"],
        dua_tangan["recall_siformer"],
        color="#2ca02c",
        marker="P",
        s=160,
        alpha=0.95,
        edgecolors="k",
        linewidths=1.0,
        label="SiFormer (Dua tangan)",
        zorder=4,
    )

    # Anotasi kata dua tangan (diberi offset spesifik agar tidak bertumpuk)
    offsets = {
        "Motor": (12, -14),
        "Bagaimana": (-22, -18),
        "Teman": (14, 8),
        "Rumah": (-20, 10),
    }
    for _, r in dua_tangan.iterrows():
        kata = r["kata"]
        dx, dy = offsets.get(kata, (0, 10))
        max_y = max(r["recall_spoter"], r["recall_siformer"])
        ax.annotate(
            kata,
            (r["median_left_hand_p3"], max_y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff9c4", ec="#fbc02d", alpha=0.9),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.1", color="#666666", lw=0.8),
            zorder=6,
        )

    ax.set_xlim(-4, 104)
    ax.set_ylim(-6, 114)
    ax.set_xlabel("Median Persentase Frame Tangan Kiri Terdeteksi (Penutur 3) [%]", fontsize=11, fontweight="bold")
    ax.set_ylabel("Recall Top-1 Rerata 3 Seed [%]", fontsize=11, fontweight="bold")
    ax.set_title(
        "Korelasi Deteksi Tangan Kiri Penutur 3 vs. Recall Model (Fold B4)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.grid(True, linestyle=":", alpha=0.6, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, framealpha=0.95, fontsize=9.2)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Grafik tersimpan di: {output_path}")


def find_lexical_variants(b_kelas_path: Path, meta_df: pd.DataFrame) -> pd.DataFrame:
    df_b = pd.read_csv(b_kelas_path)
    fold_to_signer = {"B1": 0, "B2": 1, "B3": 2, "B4": 3, "B5": 4}
    # Evaluasi pada penutur selain penutur 3 (karena B4 adalah subjek analisis tangan kiri)
    target_folds = ["B1", "B2", "B3", "B5"]

    candidates = []
    for _, r in df_b.iterrows():
        lbl = int(r["label"])
        gloss = r["gloss"]

        for tf in target_folds:
            sp_tf = r[f"SPOTER_{tf}"]
            si_tf = r[f"SiFormer_{tf}"]
            if pd.isna(sp_tf) or pd.isna(si_tf):
                continue

            avg_tf = (sp_tf + si_tf) / 2.0
            # Kriteria 1: Recall rerata kedua model < 30% pada satu penutur
            if avg_tf < 30.0:
                other_folds = [f for f in target_folds if f != tf]
                other_recalls = []
                for of in other_folds:
                    sp_o = r[f"SPOTER_{of}"]
                    si_o = r[f"SiFormer_{of}"]
                    if not pd.isna(sp_o) and not pd.isna(si_o):
                        other_recalls.append((sp_o + si_o) / 2.0)

                # Kriteria 2: Median recall di fold lain (tanpa B4) >= 80%
                med_other = float(np.median(other_recalls)) if other_recalls else 0.0
                if med_other >= 80.0:
                    signer_id = fold_to_signer[tf]
                    vids = (
                        meta_df[
                            (meta_df["signer_id"] == signer_id) & (meta_df["label"] == lbl)
                        ]["video_id"]
                        .tolist()
                    )
                    vids.sort()
                    ex1 = vids[0] if len(vids) > 0 else ""
                    ex2 = ""
                    for v in vids:
                        if "sample2" in v:
                            ex2 = v
                            break
                    if not ex2 and len(vids) > 1:
                        ex2 = vids[1]

                    candidates.append({
                        "kata": gloss,
                        "penutur": f"Penutur {signer_id}",
                        "recall_spoter": sp_tf,
                        "recall_siformer": si_tf,
                        "recall_rerata": round(avg_tf, 2),
                        "median_fold_lain_tanpa_b4": round(med_other, 2),
                        "video_id_1": ex1,
                        "video_id_2": ex2,
                    })

    return pd.DataFrame(candidates)


def main():
    args = parse_args()
    prod_b_dir = Path(args.prod_b_dir)
    meta_path = Path(args.meta_path)
    b_kelas_path = Path(args.b_per_kelas)
    tables_dir = Path(args.tables_dir)
    figures_dir = Path(args.figures_dir)

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Memuat metadata dan predictions B4...")
    meta_df, s3_meta, run_dfs = load_b4_data(prod_b_dir, meta_path)

    # 1. Tabel kelompok tangan kiri B4
    df_groups = generate_groups_table(run_dfs)
    groups_csv = tables_dir / "B4_left_hand_groups.csv"
    df_groups.to_csv(groups_csv, index=False)
    print(f"\nTabel kelompok tersimpan di: {groups_csv}")
    print(df_groups.to_string(index=False))

    # 2. Uji statistik Fisher exact test
    run_fisher_test(run_dfs)

    # 3. Tabel per kata tangan kiri B4
    df_per_kata = generate_per_kata_table(meta_df, b_kelas_path)
    per_kata_csv = tables_dir / "B4_per_kata_left_hand.csv"
    df_per_kata.to_csv(per_kata_csv, index=False)
    print(f"\nTabel per kata tersimpan di: {per_kata_csv}")
    print(df_per_kata.to_string(index=False))

    # 4. Gambar B4_left_hand_vs_recall.png
    fig_path = figures_dir / "B4_left_hand_vs_recall.png"
    plot_left_hand_vs_recall(df_per_kata, fig_path)

    # 5. Kandidat varian leksikal
    df_varian = find_lexical_variants(b_kelas_path, meta_df)
    varian_csv = tables_dir / "kandidat_varian_leksikal.csv"
    df_varian.to_csv(varian_csv, index=False)
    print(f"\nTabel kandidat varian leksikal tersimpan di: {varian_csv}")
    print(df_varian.to_string(index=False))


if __name__ == "__main__":
    main()
