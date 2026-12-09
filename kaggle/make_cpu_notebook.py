import json
from pathlib import Path

out_dir = Path("kaggle/cpu_test")
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Metadata
metadata = {
    "id": f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/cpu-test",
    "title": "cpu-test",
    "code_file": "cpu_test.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [
        f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/wlbisindo-si-data",
        f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/wlbisindo-si-code"
    ],
    "kernel_sources": [],
    "competition_sources": []
}

with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

# 2. Notebook
cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["# WL-BISINDO CPU Timing Test (SPOTER B1, Seed 0, Epochs 2)"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import time\n",
            "import json\n",
            "import shutil\n",
            "import subprocess\n",
            "import psutil\n",
            "from pathlib import Path\n",
            "\n",
            "print('=== Kaggle CPU and RAM System Specs ===')\n",
            "print('os.cpu_count():', os.cpu_count())\n",
            "mem = psutil.virtual_memory()\n",
            "print(f'Total RAM: {mem.total / (1024**3):.2f} GB')\n",
            "print(f'Available RAM: {mem.available / (1024**3):.2f} GB')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Pre-flight dependency check\n",
            "for dep in ['torch', 'torchvision', 'numpy', 'pandas', 'sklearn']:\n",
            "    mod = __import__(dep)\n",
            "    print(f'Dependency OK: {dep} ({getattr(mod, \"__version__\", \"unknown\")})')\n",
            "print('All dependencies verified.')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "working_dir = Path('/kaggle/working')\n",
            "input_root = Path('/kaggle/input')\n",
            "\n",
            "# Copy src and third_party code\n",
            "src_sources = [p for p in input_root.glob('**/src') if (p / 'train_pose.py').exists()]\n",
            "if src_sources:\n",
            "    dest_src = working_dir / 'src'\n",
            "    if dest_src.exists():\n",
            "        shutil.rmtree(dest_src)\n",
            "    shutil.copytree(src_sources[0], dest_src)\n",
            "    print(f'Copied src from {src_sources[0]}')\n",
            "\n",
            "tp_sources = [p for p in input_root.glob('**/WL-BISINDO') if (p / 'spoter').exists()]\n",
            "if tp_sources:\n",
            "    dest_tp = working_dir / 'third_party' / 'WL-BISINDO'\n",
            "    if dest_tp.exists():\n",
            "        shutil.rmtree(dest_tp)\n",
            "    dest_tp.parent.mkdir(parents=True, exist_ok=True)\n",
            "    shutil.copytree(tp_sources[0], dest_tp)\n",
            "    print(f'Copied third_party from {tp_sources[0]}')\n",
            "\n",
            "commit_files = list(input_root.glob('**/COMMIT'))\n",
            "if commit_files:\n",
            "    shutil.copy2(commit_files[0], working_dir / 'COMMIT')\n",
            "    print(f'Copied COMMIT from {commit_files[0]}')\n",
            "\n",
            "csv_candidates = [p for p in input_root.glob('**/data/csv') if (p / 'spoter' / 'B1_train.csv').exists()]\n",
            "if not csv_candidates:\n",
            "    csv_candidates = [p for p in input_root.glob('**/csv') if (p / 'spoter' / 'B1_train.csv').exists()]\n",
            "assert len(csv_candidates) > 0, 'Could not find csv_root!'\n",
            "csv_root = csv_candidates[0]\n",
            "print(f'Using csv_root: {csv_root}')\n",
            "\n",
            "assert (working_dir / 'src' / 'train_pose.py').exists()\n",
            "assert (working_dir / 'third_party' / 'WL-BISINDO' / 'spoter').exists()\n",
            "print('Working directory setup complete!')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Run SPOTER on CPU\n",
            "print('=== Menjalankan SPOTER di CPU Kaggle ===')\n",
            "out_root = working_dir / 'results'\n",
            "out_root.mkdir(parents=True, exist_ok=True)\n",
            "\n",
            "cmd = [\n",
            "    sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "    '--model', 'spoter', '--split', 'B1', '--seed', '0', '--epochs', '2',\n",
            "    '--csv_root', str(csv_root), '--out_root', str(out_root), '--device', 'cpu'\n",
            "]\n",
            "\n",
            "t0 = time.time()\n",
            "proc = subprocess.run(cmd, cwd=working_dir, capture_output=True, text=True)\n",
            "dur = time.time() - t0\n",
            "\n",
            "print('Exit code:', proc.returncode)\n",
            "print('STDOUT:\\n', proc.stdout)\n",
            "if proc.stderr: print('STDERR:\\n', proc.stderr)\n",
            "assert proc.returncode == 0, 'CPU training failed!'\n",
            "print(f'Selesai dalam {dur:.2f}s!')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "hist_file = working_dir / 'results' / 'B1_spoter_s0' / 'history.csv'\n",
            "summary_file = working_dir / 'results' / 'B1_spoter_s0' / 'summary.json'\n",
            "\n",
            "print('=== SPOTER CPU HISTORY ===')\n",
            "if hist_file.exists():\n",
            "    df = pd.read_csv(hist_file)\n",
            "    print(df.to_string(index=False))\n",
            "\n",
            "print('\\n=== SPOTER CPU SUMMARY ===')\n",
            "if summary_file.exists():\n",
            "    with open(summary_file) as f:\n",
            "        print(json.dumps(json.load(f), indent=2))\n"
        ]
    }
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(out_dir / "cpu_test.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Generated kaggle/cpu_test files successfully.")
