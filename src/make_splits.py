import argparse
import json
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
from sklearn.model_selection import train_test_split


def load_metadata(metadata_path: Path) -> List[Dict[str, Any]]:
    """Membaca SD_split_metadata.json dan mengekstrak semua instance."""
    with open(metadata_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = []
    for class_info in data:
        label = int(class_info["label"])
        for instance in class_info["instances"]:
            records.append({
                "video_id": str(instance["video_id"]),
                "label": label,
                "signer_id": int(instance["signer_id"]),
                "orig_split": str(instance.get("split", "")),
                "sample_id": instance.get("sample_id")
            })

    # Urutkan secara deterministik berdasarkan video_id
    records.sort(key=lambda x: x["video_id"])
    return records


def generate_split_a(records: List[Dict[str, Any]], seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Menghasilkan split A:
    - test = video berlabel 'test' di metadata asli.
    - Dari video 'train', ambil ~15% sebagai 'val' secara terstratifikasi
      per (signer_id, label) dengan seed 2026; sisanya 'train'.
    """
    df = pd.DataFrame(records)
    test_df = df[df["orig_split"] == "test"].copy()
    train_pool_df = df[df["orig_split"] == "train"].copy()

    # Stratify key per (signer_id, label)
    train_pool_df["strat_key"] = (
        train_pool_df["signer_id"].astype(str) + "_" + train_pool_df["label"].astype(str)
    )

    train_df, val_df = train_test_split(
        train_pool_df,
        test_size=0.15,
        random_state=seed,
        stratify=train_pool_df["strat_key"]
    )

    result = []
    for _, row in train_df.iterrows():
        result.append({
            "video_id": row["video_id"],
            "label": int(row["label"]),
            "signer_id": int(row["signer_id"]),
            "split": "train"
        })
    for _, row in val_df.iterrows():
        result.append({
            "video_id": row["video_id"],
            "label": int(row["label"]),
            "signer_id": int(row["signer_id"]),
            "split": "val"
        })
    for _, row in test_df.iterrows():
        result.append({
            "video_id": row["video_id"],
            "label": int(row["label"]),
            "signer_id": int(row["signer_id"]),
            "split": "test"
        })

    result.sort(key=lambda x: x["video_id"])
    return result


def generate_split_b(
    records: List[Dict[str, Any]],
    test_signers: List[int],
    val_signers: List[int],
    train_signers: List[int]
) -> List[Dict[str, Any]]:
    """
    Menghasilkan split B berdasarkan penutur:
    Contoh: B1 test=[0], val=[1], train=[2, 3, 4]
    """
    result = []
    for rec in records:
        sid = rec["signer_id"]
        if sid in test_signers:
            split_name = "test"
        elif sid in val_signers:
            split_name = "val"
        elif sid in train_signers:
            split_name = "train"
        else:
            raise ValueError(f"Signer ID {sid} tidak termasuk ke train/val/test.")

        result.append({
            "video_id": rec["video_id"],
            "label": rec["label"],
            "signer_id": sid,
            "split": split_name
        })

    result.sort(key=lambda x: x["video_id"])
    return result


def print_and_validate(split_name: str, records: List[Dict[str, Any]], expected_counts: Dict[str, Any]):
    """Mencetak tabel statistik jumlah video dan melakukan validasi assertions."""
    df = pd.DataFrame(records)

    print(f"\n{'=' * 70}")
    print(f" STATISTIK SPLIT: {split_name}.json")
    print(f"{'=' * 70}")

    # Tabel Split x Signer
    crosstab = pd.crosstab(
        df["signer_id"],
        df["split"],
        margins=True,
        margins_name="Total"
    )
    cols = [col for col in ["train", "val", "test", "Total"] if col in crosstab.columns]
    crosstab = crosstab[cols]
    print("\n--- Tabel Distribusi Signer x Split ---")
    print(crosstab.to_string())

    split_counts = df["split"].value_counts().to_dict()
    signer_counts = df["signer_id"].value_counts().to_dict()

    train_c = split_counts.get("train", 0)
    val_c = split_counts.get("val", 0)
    test_c = split_counts.get("test", 0)
    total_c = len(df)

    print(f"\nRingkasan Split: Train={train_c}, Val={val_c}, Test={test_c}, Total={total_c}")

    # --- ASSERTIONS ---
    # 1. Total 1600 per file
    assert total_c == 1600, f"[{split_name}] Total video ({total_c}) != 1600"

    # 2. Jumlah per penutur: 0=120, 1=420, 2=420, 3=320, 4=320
    expected_signers = {0: 120, 1: 420, 2: 420, 3: 320, 4: 320}
    for sid, exp_c in expected_signers.items():
        actual_c = signer_counts.get(sid, 0)
        assert actual_c == exp_c, (
            f"[{split_name}] Signer {sid} memiliki {actual_c} video, diharapkan {exp_c}"
        )

    # 3. Jumlah train/val/test untuk B1..B5 jika ada
    if "expected_splits" in expected_counts:
        exp_train, exp_val, exp_test = expected_counts["expected_splits"]
        assert (train_c, val_c, test_c) == (exp_train, exp_val, exp_test), (
            f"[{split_name}] Jumlah (train, val, test) = ({train_c}, {val_c}, {test_c}), "
            f"diharapkan ({exp_train}, {exp_val}, {exp_test})"
        )

    # 4. Semua 32 label ada di train setiap file
    train_labels = set(df[df["split"] == "train"]["label"].unique())
    assert len(train_labels) == 32, (
        f"[{split_name}] Jumlah label di train ({len(train_labels)}) != 32. "
        f"Missing: {set(range(32)) - train_labels}"
    )

    # 5. Tidak ada video_id ganda antar-split & total unique 1600
    assert df["video_id"].nunique() == 1600, f"[{split_name}] Ada video_id duplikat dalam file!"
    train_ids = set(df[df["split"] == "train"]["video_id"])
    val_ids = set(df[df["split"] == "val"]["video_id"])
    test_ids = set(df[df["split"] == "test"]["video_id"])

    assert train_ids.isdisjoint(val_ids), f"[{split_name}] Ada tumpang tindih antara train dan val!"
    assert train_ids.isdisjoint(test_ids), f"[{split_name}] Ada tumpang tindih antara train dan test!"
    assert val_ids.isdisjoint(test_ids), f"[{split_name}] Ada tumpang tindih antara val dan test!"

    # 6. Untuk A.json, setiap pasangan (signer_id, label) punya >= 1 video val
    if split_name == "A":
        all_pairs = set(zip(df["signer_id"], df["label"]))
        val_df = df[df["split"] == "val"]
        val_pairs = set(zip(val_df["signer_id"], val_df["label"]))
        missing_val_pairs = all_pairs - val_pairs
        assert len(missing_val_pairs) == 0, (
            f"[{split_name}] Ada pasangan (signer_id, label) tanpa video val: {missing_val_pairs}"
        )

    print(f"ASSERTIONS PASSED untuk {split_name}.json")


def main():
    parser = argparse.ArgumentParser(description="Generate dataset splits (A, B1..B5)")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("third_party/WL-BISINDO/data_structuring/SD_split_metadata.json"),
        help="Path ke file SD_split_metadata.json"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("splits"),
        help="Direktori tujuan penyimpanan file split"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed untuk stratifikasi split A (default: 2026)"
    )

    args = parser.parse_args()

    assert args.metadata.exists(), f"File metadata tidak ditemukan di {args.metadata}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Membaca metadata dari: {args.metadata}")
    records = load_metadata(args.metadata)
    print(f"Total video dimuat: {len(records)}")

    # Definisi konfigurasi split B1..B5
    # B1 test=0 val=1 train=2,3,4 | B2 test=1 val=2 train=0,3,4 | B3 test=2 val=3 train=0,1,4
    # B4 test=3 val=4 train=0,1,2 | B5 test=4 val=1 train=0,2,3
    b_configs = {
        "B1": {
            "test": [0],
            "val": [1],
            "train": [2, 3, 4],
            "expected_splits": (1060, 420, 120)
        },
        "B2": {
            "test": [1],
            "val": [2],
            "train": [0, 3, 4],
            "expected_splits": (760, 420, 420)
        },
        "B3": {
            "test": [2],
            "val": [3],
            "train": [0, 1, 4],
            "expected_splits": (860, 320, 420)
        },
        "B4": {
            "test": [3],
            "val": [4],
            "train": [0, 1, 2],
            "expected_splits": (960, 320, 320)
        },
        "B5": {
            "test": [4],
            "val": [1],
            "train": [0, 2, 3],
            "expected_splits": (860, 420, 320)
        }
    }

    # 1. Split A
    split_a_records = generate_split_a(records, seed=args.seed)
    file_a = args.output_dir / "A.json"
    with open(file_a, "w", encoding="utf-8") as f:
        json.dump(split_a_records, f, indent=2)
    print(f"\nBerhasil menyimpan {file_a}")
    print_and_validate("A", split_a_records, {})

    # 2. Split B1 .. B5
    for b_name, cfg in b_configs.items():
        b_records = generate_split_b(
            records,
            test_signers=cfg["test"],
            val_signers=cfg["val"],
            train_signers=cfg["train"]
        )
        file_b = args.output_dir / f"{b_name}.json"
        with open(file_b, "w", encoding="utf-8") as f:
            json.dump(b_records, f, indent=2)
        print(f"\nBerhasil menyimpan {file_b}")
        print_and_validate(b_name, b_records, cfg)

    print(f"\n{'=' * 70}")
    print(" SEMUA SPLIT (A, B1, B2, B3, B4, B5) BERHASIL DIBUAT DAN LOLOS SEMUA ASSERT!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
