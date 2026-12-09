import os
import sys
import shutil
import json
import subprocess
from pathlib import Path

# Prevent bytecode generation
sys.dont_write_bytecode = True

from kaggle import api


def get_git_commit(root_dir: Path) -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root_dir,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
        return commit
    except Exception:
        return "unknown"


def copy_directory(src: Path, dst: Path, ignore_patterns=None):
    if not src.exists():
        raise FileNotFoundError(f"Source directory {src} does not exist.")
    if dst.exists():
        shutil.rmtree(dst)
    
    def _ignore(directory, contents):
        ignored = set()
        for item in contents:
            if item == "__pycache__" or item.endswith(".pyc") or item == ".ipynb_checkpoints":
                ignored.add(item)
            if ignore_patterns:
                for pat in ignore_patterns:
                    if pat in item:
                        ignored.add(item)
        return ignored

    shutil.copytree(src, dst, ignore=_ignore)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["all", "data", "code"], default="all")
    args = parser.parse_args()

    api.authenticate()
    username = api.get_config_value("username")
    if not username:
        username = os.environ.get("KAGGLE_USERNAME", "")
        if not username:
            raise ValueError("Set KAGGLE_USERNAME environment variable or configure ~/.kaggle/kaggle.json")

    project_root = Path(__file__).resolve().parent.parent
    kaggle_dir = project_root / "kaggle"
    git_hash = get_git_commit(project_root)

    print(f"Kaggle user: {username}")
    print(f"Git commit hash: {git_hash}")

    # Existing datasets
    try:
        my_datasets = [str(d.ref).lower() for d in api.dataset_list(mine=True)]
    except Exception as e:
        print(f"Warning checking dataset list: {e}")
        my_datasets = []

    kaggle_bin = project_root / ".venv" / "Scripts" / "kaggle.exe"
    if not kaggle_bin.exists():
        kaggle_cmd = "kaggle"
    else:
        kaggle_cmd = str(kaggle_bin)

    # 1. Prepare and push wlbisindo-si-data
    if args.target in ("all", "data"):
        data_dir = kaggle_dir / "wlbisindo-si-data"
        data_dir.mkdir(parents=True, exist_ok=True)

        print("\n--- Preparing wlbisindo-si-data ---")
        # Copy data/csv
        copy_directory(project_root / "data" / "csv", data_dir / "data" / "csv")
        # Copy splits
        copy_directory(project_root / "splits", data_dir / "splits")

        # Metadata
        data_meta_path = data_dir / "dataset-metadata.json"
        data_meta = {
            "title": "wlbisindo-si-data",
            "id": f"{username}/wlbisindo-si-data",
            "licenses": [{"name": "CC0-1.0"}]
        }
        with open(data_meta_path, "w", encoding="utf-8") as f:
            json.dump(data_meta, f, indent=2)

        data_slug = f"{username}/wlbisindo-si-data".lower()
        if data_slug in my_datasets:
            print(f"Dataset {data_slug} exists. Creating new version...")
            cmd = [kaggle_cmd, "datasets", "version", "-p", str(data_dir), "-m", git_hash, "--dir-mode", "zip"]
        else:
            print(f"Dataset {data_slug} not found. Creating new private dataset...")
            cmd = [kaggle_cmd, "datasets", "create", "-p", str(data_dir), "--dir-mode", "zip"]

        print(f"Running: {' '.join(cmd)}")
        subprocess.check_call(cmd)
        print("wlbisindo-si-data push completed successfully.")

    # 2. Prepare and push wlbisindo-si-code
    if args.target in ("all", "code"):
        code_dir = kaggle_dir / "wlbisindo-si-code"
    code_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Preparing wlbisindo-si-code ---")
    # Copy src
    copy_directory(project_root / "src", code_dir / "src")
    # Copy spoter and Siformer from third_party
    copy_directory(
        project_root / "third_party" / "WL-BISINDO" / "spoter",
        code_dir / "third_party" / "WL-BISINDO" / "spoter"
    )
    copy_directory(
        project_root / "third_party" / "WL-BISINDO" / "Siformer",
        code_dir / "third_party" / "WL-BISINDO" / "Siformer"
    )
    # Copy requirements-train.txt
    shutil.copy2(project_root / "requirements-train.txt", code_dir / "requirements-train.txt")
    # Write COMMIT file
    with open(code_dir / "COMMIT", "w", encoding="utf-8") as f:
        f.write(git_hash + "\n")

    # Metadata
    code_meta_path = code_dir / "dataset-metadata.json"
    code_meta = {
        "title": "wlbisindo-si-code",
        "id": f"{username}/wlbisindo-si-code",
        "licenses": [{"name": "CC0-1.0"}]
    }
    with open(code_meta_path, "w", encoding="utf-8") as f:
        json.dump(code_meta, f, indent=2)

    code_slug = f"{username}/wlbisindo-si-code".lower()
    if code_slug in my_datasets:
        print(f"Dataset {code_slug} exists. Creating new version...")
        cmd = [kaggle_cmd, "datasets", "version", "-p", str(code_dir), "-m", git_hash, "--dir-mode", "zip"]
    else:
        print(f"Dataset {code_slug} not found. Creating new private dataset...")
        cmd = [kaggle_cmd, "datasets", "create", "-p", str(code_dir), "--dir-mode", "zip"]

    print(f"Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)
    print("wlbisindo-si-code push completed successfully.")


if __name__ == "__main__":
    main()
