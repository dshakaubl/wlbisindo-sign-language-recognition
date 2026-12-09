"""
Menyiapkan folder dataset Kaggle wlbisindo-si-data-ssf (Tahap 11d).
JANGAN di-push ke Kaggle dan JANGAN dijalankan latihannya.
"""

import json
import os
from pathlib import Path
import shutil
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=" * 80)
    print("Menyiapkan Dataset Kaggle: wlbisindo-si-data-ssf")
    print("=" * 80)
    
    target_dir = REPO_ROOT / "kaggle" / "wlbisindo-si-data-ssf"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Metadata
    meta = {
        "title": "wlbisindo-si-data-ssf",
        "id": f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/wlbisindo-si-data-ssf",
        "licenses": [
            {
                "name": "CC0-1.0"
            }
        ]
    }
    with open(target_dir / "dataset-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("  -> dataset-metadata.json dibuat.")
    
    # 2. Copy CSVs ke data/csv_ssf/spoter dan data/csv_ssf/siformer
    (target_dir / "data" / "csv_ssf" / "spoter").mkdir(parents=True, exist_ok=True)
    (target_dir / "data" / "csv_ssf" / "siformer").mkdir(parents=True, exist_ok=True)
    
    src_sp = REPO_ROOT / "data" / "csv_ssf" / "spoter"
    dst_sp = target_dir / "data" / "csv_ssf" / "spoter"
    for f in src_sp.glob("*.csv"):
        shutil.copy2(f, dst_sp / f.name)
        
    src_sf = REPO_ROOT / "data" / "csv_ssf" / "siformer"
    dst_sf = target_dir / "data" / "csv_ssf" / "siformer"
    for f in src_sf.glob("*.csv"):
        shutil.copy2(f, dst_sf / f.name)
    print(f"  -> Disalin 18 CSV SPOTER dan 18 CSV SiFormer ke data/csv_ssf/.")
    
    # 3. Copy thresholds dan stats
    shutil.copy2(REPO_ROOT / "data" / "csv_ssf" / "thresholds.json", target_dir / "data" / "csv_ssf" / "thresholds.json")
    if (REPO_ROOT / "data" / "csv_ssf" / "filter_stats.json").exists():
        shutil.copy2(REPO_ROOT / "data" / "csv_ssf" / "filter_stats.json", target_dir / "data" / "csv_ssf" / "filter_stats.json")
    print("  -> thresholds.json dan filter_stats.json disalin.")
    
    # 4. Copy splits
    (target_dir / "splits").mkdir(parents=True, exist_ok=True)
    for f in (REPO_ROOT / "splits").glob("*.json"):
        shutil.copy2(f, target_dir / "splits" / f.name)
    print("  -> 6 file splits/*.json disalin.")
    
    # 5. Hitung total ukuran uncompressed
    total_uncompressed_bytes = 0
    file_count = 0
    for root, _, files in os.walk(target_dir):
        for f in files:
            fp = Path(root) / f
            total_uncompressed_bytes += fp.stat().st_size
            file_count += 1
            
    uncompressed_mb = total_uncompressed_bytes / (1024 * 1024)
    print(f"\nTotal file dalam dataset: {file_count}")
    print(f"Ukuran Uncompressed: {total_uncompressed_bytes:,} bytes ({uncompressed_mb:.2f} MB)")
    
    # 6. Buat file zip estimasi untuk --dir-mode zip
    zip_path = REPO_ROOT / "kaggle" / "wlbisindo-si-data-ssf.zip"
    print(f"\nMembuat archive zip untuk mengukur ukuran transfer Kaggle (--dir-mode zip)...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(target_dir):
            for f in files:
                fp = Path(root) / f
                arcname = fp.relative_to(target_dir)
                zf.write(fp, arcname)
                
    zip_bytes = zip_path.stat().st_size
    zip_mb = zip_bytes / (1024 * 1024)
    print(f"Ukuran Zip Archive: {zip_bytes:,} bytes ({zip_mb:.2f} MB)")
    
    # Simpan ringkasan info dataset
    dataset_info = {
        "dataset_name": "wlbisindo-si-data-ssf",
        "dataset_id": f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/wlbisindo-si-data-ssf",
        "privacy": "private",
        "dir_mode": "zip",
        "total_files": file_count,
        "uncompressed_bytes": total_uncompressed_bytes,
        "uncompressed_mb": round(uncompressed_mb, 2),
        "zip_bytes": zip_bytes,
        "zip_mb": round(zip_mb, 2),
        "compression_ratio": round((1 - zip_bytes / total_uncompressed_bytes) * 100, 2)
    }
    with open(REPO_ROOT / "kaggle" / "dataset_ssf_info.json", "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=2)
    print(f"Info tersimpan di kaggle/dataset_ssf_info.json")


if __name__ == "__main__":
    main()
