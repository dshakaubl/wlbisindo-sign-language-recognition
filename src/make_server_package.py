#!/usr/bin/env bash
"""
Package creation script for server execution.
Creates server_pkg.zip containing:
- src/ (without pycache)
- configs/
- scripts/server/
- splits/
- data/keypoints/meta.csv
- data/mmaction_ann/
- docs/
- COMMIT

Excludes videos, .npz, results/, .git/, .venv/, etc.
"""

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path


def get_git_commit(repo_root: Path) -> str:
    """Get current git commit hash or read existing COMMIT file."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
        if commit:
            return commit
    except Exception:
        pass

    commit_file = repo_root / "COMMIT"
    if commit_file.is_file():
        return commit_file.read_text(encoding="utf-8").strip()

    return "unknown"


def should_include_file(rel_path: str) -> bool:
    """Filter to ensure no videos, pycache, or large files are included."""
    norm = rel_path.replace("\\", "/")

    # Exclude patterns
    exclude_keywords = [
        "__pycache__", ".pyc", ".pyo", ".git/", ".venv/",
        "results/", "kaggle/", "data/raw_videos", "data/videos_256",
        "scratch/", ".ipynb_checkpoints", "third_party/"
    ]
    for kw in exclude_keywords:
        if kw in norm:
            return False

    # Exclude video and binary extensions
    exclude_exts = {".mp4", ".avi", ".mov", ".mkv", ".npz", ".npy", ".tar", ".gz", ".zip"}
    if Path(norm).suffix.lower() in exclude_exts:
        return False

    return True


def create_server_package(repo_root: Path, output_zip: Path) -> int:
    """Build server_pkg.zip package."""
    # 1. Update/write COMMIT file in root
    commit_hash = get_git_commit(repo_root)
    commit_file = repo_root / "COMMIT"
    commit_file.write_text(commit_hash + "\n", encoding="utf-8")
    print(f"Recorded git commit in COMMIT: {commit_hash}")

    # 2. Files and directories to include
    include_paths = [
        ("src", repo_root / "src"),
        ("configs", repo_root / "configs"),
        ("scripts/server", repo_root / "scripts" / "server"),
        ("splits", repo_root / "splits"),
        ("data/keypoints/meta.csv", repo_root / "data" / "keypoints" / "meta.csv"),
        ("data/mmaction_ann", repo_root / "data" / "mmaction_ann"),
        ("docs", repo_root / "docs"),
        ("COMMIT", commit_file),
    ]

    files_to_zip = []

    for arc_prefix, disk_path in include_paths:
        if not disk_path.exists():
            raise FileNotFoundError(f"Required path not found: {disk_path}")

        if disk_path.is_file():
            if should_include_file(arc_prefix):
                files_to_zip.append((disk_path, arc_prefix))
        elif disk_path.is_dir():
            for root, _, files in os.walk(disk_path):
                for f in files:
                    full_p = Path(root) / f
                    rel_p = full_p.relative_to(repo_root).as_posix()
                    if should_include_file(rel_p):
                        files_to_zip.append((full_p, rel_p))

    # Sort files for deterministic zip structure
    files_to_zip.sort(key=lambda x: x[1])

    if output_zip.exists():
        output_zip.unlink()

    print(f"Creating zip file: {output_zip} ...")
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for disk_p, arc_p in files_to_zip:
            zf.write(disk_p, arcname=arc_p)

    zip_size_bytes = output_zip.stat().st_size
    zip_size_mb = zip_size_bytes / (1024 * 1024)

    print("\n" + "=" * 65)
    print("SERVER PACKAGE SUMMARY:")
    print("=" * 65)
    print(f"Total files included : {len(files_to_zip)}")
    print(f"Package path         : {output_zip}")
    print(f"Package size         : {zip_size_bytes:,} bytes ({zip_size_mb:.2f} MB)")
    print("=" * 65)

    return len(files_to_zip)


def main():
    parser = argparse.ArgumentParser(description="Create server deployment package (server_pkg.zip).")
    parser.add_argument("--repo-root", type=str, default=".", help="Root path of repository.")
    parser.add_argument("--out", type=str, default="server_pkg.zip", help="Output zip filename.")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_zip = Path(args.out).resolve()

    create_server_package(repo_root, output_zip)


if __name__ == "__main__":
    main()
