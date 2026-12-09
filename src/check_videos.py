import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def normalize_pattern(name: str) -> str:
    """
    Normalisasi nama berkas untuk mendeteksi variasi penamaan seperti:
    - 'signer_0_label_0_sample_1' vs 'signer0_label0_sample1'
    - 'signer0_label00_sample01' vs 'signer0_label0_sample1'
    """
    stem = Path(name).stem.lower()
    # Hapus underscore berlebih
    stem = stem.replace("_", "")
    # Normalisasi format signerXlabelYsampleZ
    m = re.match(r"signer(\d+)label(\d+)sample(\d+)", stem)
    if m:
        s_id, l_id, smp_id = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"s{s_id}_l{l_id}_samp{smp_id}"
    return stem


def load_expected_video_ids(source_path: Path) -> List[Dict[str, str]]:
    """
    Membaca video_id yang diharapkan dari file JSON
    (bisa SD_split_metadata.json atau salah satu splits/X.json).
    """
    with open(source_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    expected = []
    if isinstance(data, list):
        if len(data) > 0 and "instances" in data[0]:
            # Format SD_split_metadata.json
            for c in data:
                label = c.get("label", -1)
                for inst in c.get("instances", []):
                    expected.append({
                        "video_id": inst["video_id"],
                        "signer_id": inst.get("signer_id", -1),
                        "label": label
                    })
        else:
            # Format splits/*.json
            for item in data:
                expected.append({
                    "video_id": item["video_id"],
                    "signer_id": item.get("signer_id", -1),
                    "label": item.get("label", -1)
                })
    return expected


def check_video_files(
    expected_records: List[Dict[str, str]],
    raw_video_dir: Path
) -> Tuple[List[str], List[Path], Dict[str, Path]]:
    """
    Memeriksa keberadaan file video untuk setiap video_id di raw_video_dir.
    Mendukung pencarian rekursif dan variasi pola nama.
    """
    # Kumpulkan semua file video di raw_video_dir
    all_video_files = [
        p for p in raw_video_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]

    # Map exact stem (case-insensitive) -> Path
    stem_map: Dict[str, Path] = {}
    # Map normalized pattern -> Path
    norm_map: Dict[str, Path] = {}

    for f in all_video_files:
        stem_lower = f.stem.lower()
        stem_map[stem_lower] = f
        norm_map[normalize_pattern(f.name)] = f

    matched_exact: Dict[str, Path] = {}
    matched_fuzzy: Dict[str, Tuple[Path, str]] = {}
    missing_video_ids: List[Dict[str, str]] = []
    used_file_paths: Set[Path] = set()

    for item in expected_records:
        vid = item["video_id"]
        vid_lower = vid.lower()

        # 1. Cek kecocokan persis stem
        if vid_lower in stem_map:
            matched_path = stem_map[vid_lower]
            matched_exact[vid] = matched_path
            used_file_paths.add(matched_path)
            continue

        # 2. Cek variasi pola (misal pola penamaan Kaggle alternatif)
        norm_key = normalize_pattern(vid)
        if norm_key in norm_map:
            matched_path = norm_map[norm_key]
            matched_fuzzy[vid] = (matched_path, matched_path.name)
            used_file_paths.add(matched_path)
            continue

        missing_video_ids.append(item)

    # File yang ada di raw_videos tapi tidak cocok dengan video_id mana pun
    unmatched_files = [f for f in all_video_files if f not in used_file_paths]

    return all_video_files, matched_exact, matched_fuzzy, missing_video_ids, unmatched_files


def main():
    parser = argparse.ArgumentParser(
        description="Periksa ketersediaan file video untuk setiap video_id di data/raw_videos/"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw_videos"),
        help="Direktori yang berisi berkas video mentah (default: data/raw_videos)"
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("third_party/WL-BISINDO/data_structuring/SD_split_metadata.json"),
        help="Path ke file metadata JSON (default: SD_split_metadata.json atau splits/A.json)"
    )

    args = parser.parse_args()

    print(f"{'=' * 75}")
    print(" VERIFIKASI KEBERADAAN FILE VIDEO (RAW VIDEOS CHECKER)")
    print(f"{'=' * 75}")
    print(f"Direktori video : {args.raw_dir.resolve()}")
    print(f"Sumber metadata : {args.metadata.resolve()}")

    if not args.raw_dir.exists():
        print(f"\n[ERROR] Direktori {args.raw_dir} tidak ditemukan!")
        exit(1)

    if not args.metadata.exists():
        # Coba fallback ke splits/A.json jika ada
        fallback = Path("splits/A.json")
        if fallback.exists():
            print(f"[INFO] Metadata di {args.metadata} tidak ada, menggunakan fallback: {fallback}")
            args.metadata = fallback
        else:
            print(f"\n[ERROR] File metadata {args.metadata} tidak ditemukan!")
            exit(1)

    expected_records = load_expected_video_ids(args.metadata)
    total_expected = len(expected_records)
    print(f"Total video_id diharapkan: {total_expected}")

    all_files, matched_exact, matched_fuzzy, missing, unmatched = check_video_files(
        expected_records, args.raw_dir
    )

    print(f"\n--- Ringkasan Temuan ---")
    print(f"Total file video di direktori : {len(all_files)}")
    print(f"Cocok persis (exact match)    : {len(matched_exact)} / {total_expected}")
    if matched_fuzzy:
        print(f"Cocok via normalisasi pola    : {len(matched_fuzzy)} / {total_expected}")
    print(f"Video ID yang hilang (missing): {len(missing)}")
    print(f"File berlebih (tidak cocok)   : {len(unmatched)}")

    # Laporan kecocokan dengan pola berbeda (jika ada, misal format Kaggle)
    if matched_fuzzy:
        print(f"\n[INFO] Berkas yang cocok dengan variasi penamaan:")
        for vid, (path, actual_name) in list(matched_fuzzy.items())[:10]:
            print(f"  - video_id: '{vid}'  -->  nama berkas: '{actual_name}' (relatif: {path.relative_to(args.raw_dir)})")
        if len(matched_fuzzy) > 10:
            print(f"  ... dan {len(matched_fuzzy) - 10} berkas lainnya.")

    # Laporan video_id yang tidak memiliki file
    if missing:
        print(f"\n[PERINGATAN] Daftar video_id yang TIDAK ditemukan file videonya (sampel max 20):")
        for m in missing[:20]:
            print(f"  - video_id: '{m['video_id']}' (signer: {m['signer_id']}, label: {m['label']})")
        if len(missing) > 20:
            print(f"  ... dan {len(missing) - 20} video_id lainnya.")

    # Laporan file yang ada di folder tapi tidak cocok dengan video_id manapun
    if unmatched:
        print(f"\n[PERINGATAN] Berkas di direktori yang TIDAK cocok dengan video_id manapun (sampel max 20):")
        for u in unmatched[:20]:
            print(f"  - Berkas: '{u.name}' (path: {u.relative_to(args.raw_dir)})")
        if len(unmatched) > 20:
            print(f"  ... dan {len(unmatched) - 20} berkas lainnya.")

    print(f"\n{'=' * 75}")
    if len(missing) == 0 and len(unmatched) == 0:
        print(f" STATUS: SEMUA {total_expected} VIDEO_ID COCOK 100% DENGAN BERKAS DI {args.raw_dir}!")
    elif len(missing) == 0:
        print(f" STATUS: SEMUA {total_expected} VIDEO_ID DITEMUKAN (ada {len(unmatched)} berkas ekstra di folder).")
    else:
        print(f" STATUS: GAGAL - Terdapat {len(missing)} video_id yang tidak memiliki berkas video!")
    print(f"{'=' * 75}\n")


if __name__ == "__main__":
    main()
