"""
Hitung ulang kolom 'Signer 3' Tabel III paper dengan metrik macro top-1.

Metrik:
- Macro top-1: rata-rata recall per kelas, hanya atas kelas yang muncul di subset Signer 3.
- Micro top-1: total benar / total video pada subset Signer 3.
- Model:
  * SPOTER: 3 seed (s0, s1, s2), rata-rata antar-seed.
  * SiFormer: 3 seed (s0, s1, s2), 10 eval pass per seed (multipass), rata-rata per seed, lalu rata-rata antar-seed.
  * MViTv2-S: 1 seed (s0).
- B4_macro dibaca langsung dari results/tables/tabel2_skenarioB_v3.csv.
- drop_macro = A_signer3_macro - B4_macro.
"""

from pathlib import Path
import pandas as pd
import numpy as np


def compute_signer_metrics(csv_path: Path, signer_id: int = 3):
    """
    Hitung micro top-1 dan macro top-1 untuk subset signer tertentu.
    Macro top-1 dihitung hanya atas kelas yang muncul pada subset tersebut.
    """
    df = pd.read_csv(csv_path)
    sub = df[df["signer_id"] == signer_id].copy()
    n_video = len(sub)
    unique_classes = sorted(sub["label"].unique())
    n_kelas = len(unique_classes)

    # Recall per kelas
    recalls = []
    for c in unique_classes:
        c_sub = sub[sub["label"] == c]
        recalls.append((c_sub["pred_top1"] == c_sub["label"]).mean())

    macro_top1 = float(np.mean(recalls)) * 100.0
    micro_top1 = float((sub["pred_top1"] == sub["label"]).mean()) * 100.0

    return {
        "n_video": n_video,
        "n_kelas": n_kelas,
        "micro_top1": micro_top1,
        "macro_top1": macro_top1,
    }


def main():
    repo_root = Path(__file__).resolve().parent.parent

    # 1. Tentukan path file prediksi
    spoter_paths = [
        repo_root / f"results/production/A/results/A_spoter_s{s}/predictions.csv"
        for s in range(3)
    ]
    siformer_multipass_paths = {
        s: [
            repo_root / f"results/eval_multipass/A_siformer_s{s}/pass_{k}.csv"
            for k in range(10)
        ]
        for s in range(3)
    }
    mvit_path = repo_root / "results/mvit/A_mvit_s0/predictions.csv"

    print("=" * 80)
    print("PATH PREDIKSI YANG DIGUNAKAN")
    print("=" * 80)
    print("1. SPOTER (3 seeds):")
    for p in spoter_paths:
        print(f"   - {p.relative_to(repo_root)} (exists: {p.exists()})")

    print("\n2. SiFormer (3 seeds x 10 passes = 30 files):")
    for s, passes in siformer_multipass_paths.items():
        print(f"   Seed {s}: {passes[0].relative_to(repo_root)} ... {passes[-1].relative_to(repo_root)}")
        for p in passes:
            assert p.exists(), f"File {p} tidak ditemukan!"

    print("\n3. MViTv2-S (1 seed):")
    print(f"   - {mvit_path.relative_to(repo_root)} (exists: {mvit_path.exists()})")

    # 2. Baca B4_macro dari file hasil
    tabel2_path = repo_root / "results/tables/tabel2_skenarioB_v3.csv"
    assert tabel2_path.exists(), f"File {tabel2_path} tidak ditemukan!"
    df_tabel2 = pd.read_csv(tabel2_path)

    b4_rows = df_tabel2[df_tabel2["fold"] == "B4"].set_index("model")
    b4_macro_spoter = float(b4_rows.loc["SPOTER", "macro_top1_mean"])
    b4_macro_siformer = float(b4_rows.loc["SiFormer", "macro_top1_mean"])
    b4_macro_mvit = float(b4_rows.loc["MViTv2-S", "macro_top1_mean"])

    print("\n" + "=" * 80)
    print("NILAI B4_MACRO DARI FILE HASIL (results/tables/tabel2_skenarioB_v3.csv)")
    print("=" * 80)
    print(f"SPOTER   B4 macro: {b4_macro_spoter:.2f}% (cek silang harus 33.12)")
    print(f"SiFormer B4 macro: {b4_macro_siformer:.2f}% (cek silang harus 34.69)")
    print(f"MViTv2-S B4 macro: {b4_macro_mvit:.2f}% (cek silang harus 69.69)")
    assert np.isclose(b4_macro_spoter, 33.12, atol=0.01)
    assert np.isclose(b4_macro_siformer, 34.69, atol=0.01)
    assert np.isclose(b4_macro_mvit, 69.69, atol=0.01)

    # 3. Hitung metrik per model
    print("\n" + "=" * 80)
    print("PERHITUNGAN NILAI PER SEED (SIGNER 3 SUBSET)")
    print("=" * 80)

    # A. SPOTER
    print("\n--- SPOTER ---")
    spoter_seed_micros = []
    spoter_seed_macros = []
    spoter_n_video = None
    spoter_n_kelas = None

    for s, p in enumerate(spoter_paths):
        res = compute_signer_metrics(p, signer_id=3)
        spoter_seed_micros.append(res["micro_top1"])
        spoter_seed_macros.append(res["macro_top1"])
        spoter_n_video = res["n_video"]
        spoter_n_kelas = res["n_kelas"]
        print(f"Seed {s}: micro = {res['micro_top1']:.2f}%, macro = {res['macro_top1']:.2f}%")

    spoter_mean_micro = float(np.mean(spoter_seed_micros))
    spoter_mean_macro = float(np.mean(spoter_seed_macros))
    print(f"SPOTER Mean (3 seeds): micro = {spoter_mean_micro:.2f}%, macro = {spoter_mean_macro:.2f}%")

    # B. SiFormer
    print("\n--- SiFormer (Multipass: 10 passes x 3 seeds) ---")
    siformer_seed_micros = []
    siformer_seed_macros = []
    siformer_n_video = None
    siformer_n_kelas = None

    for s in range(3):
        pass_micros = []
        pass_macros = []
        for k in range(10):
            p = siformer_multipass_paths[s][k]
            res = compute_signer_metrics(p, signer_id=3)
            pass_micros.append(res["micro_top1"])
            pass_macros.append(res["macro_top1"])
            siformer_n_video = res["n_video"]
            siformer_n_kelas = res["n_kelas"]

        seed_micro = float(np.mean(pass_micros))
        seed_macro = float(np.mean(pass_macros))
        siformer_seed_micros.append(seed_micro)
        siformer_seed_macros.append(seed_macro)
        print(f"Seed {s} (rerata 10 pass): micro = {seed_micro:.2f}%, macro = {seed_macro:.2f}%")
        print(f"   Detail 10 pass macro: {[round(x, 2) for x in pass_macros]}")

    siformer_mean_micro = float(np.mean(siformer_seed_micros))
    siformer_mean_macro = float(np.mean(siformer_seed_macros))
    print(f"SiFormer Mean (3 seeds): micro = {siformer_mean_micro:.2f}%, macro = {siformer_mean_macro:.2f}%")

    # C. MViTv2-S
    print("\n--- MViTv2-S ---")
    res_mvit = compute_signer_metrics(mvit_path, signer_id=3)
    mvit_micro = res_mvit["micro_top1"]
    mvit_macro = res_mvit["macro_top1"]
    mvit_n_video = res_mvit["n_video"]
    mvit_n_kelas = res_mvit["n_kelas"]
    print(f"Seed 0 (1 seed): micro = {mvit_micro:.2f}%, macro = {mvit_macro:.2f}%")

    # 4. Buat Tabel Ringkasan
    # model | n_video | n_kelas | A_signer3_micro | A_signer3_macro | B4_macro | drop_macro
    records = [
        {
            "model": "SPOTER",
            "n_video": spoter_n_video,
            "n_kelas": spoter_n_kelas,
            "A_signer3_micro": f"{spoter_mean_micro:.2f}",
            "A_signer3_macro": f"{spoter_mean_macro:.2f}",
            "B4_macro": f"{b4_macro_spoter:.2f}",
            "drop_macro": f"{(spoter_mean_macro - b4_macro_spoter):.2f}",
        },
        {
            "model": "SiFormer",
            "n_video": siformer_n_video,
            "n_kelas": siformer_n_kelas,
            "A_signer3_micro": f"{siformer_mean_micro:.2f}",
            "A_signer3_macro": f"{siformer_mean_macro:.2f}",
            "B4_macro": f"{b4_macro_siformer:.2f}",
            "drop_macro": f"{(siformer_mean_macro - b4_macro_siformer):.2f}",
        },
        {
            "model": "MViTv2-S",
            "n_video": mvit_n_video,
            "n_kelas": mvit_n_kelas,
            "A_signer3_micro": f"{mvit_micro:.2f}",
            "A_signer3_macro": f"{mvit_macro:.2f}",
            "B4_macro": f"{b4_macro_mvit:.2f}",
            "drop_macro": f"{(mvit_macro - b4_macro_mvit):.2f}",
        },
    ]

    df_out = pd.DataFrame(records)
    out_csv = repo_root / "results/tables/table3_signer3_macro.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print(f"TABEL HASIL DISIMPAN KE: {out_csv.relative_to(repo_root)}")
    print("=" * 80)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
