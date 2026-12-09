import json
from pathlib import Path

out_dir = Path("kaggle/parallel_test")
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Metadata
metadata = {
    "id": f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/parallel-test",
    "title": "parallel-test",
    "code_file": "parallel_test.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "machine_shape": "NvidiaTeslaT4",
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
        "source": ["# WL-BISINDO Parallel GPU Training Test (P1 and P2)"]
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
            "import zipfile\n",
            "import subprocess\n",
            "import psutil\n",
            "from pathlib import Path\n",
            "\n",
            "print('=== CPU and RAM System Specs ===')\n",
            "print('os.cpu_count():', os.cpu_count())\n",
            "mem = psutil.virtual_memory()\n",
            "print(f'Total RAM: {mem.total / (1024**3):.2f} GB')\n",
            "print(f'Available RAM: {mem.available / (1024**3):.2f} GB')\n",
            "\n",
            "print('\\n=== Physical GPUs from nvidia-smi ===')\n",
            "try:\n",
            "    smi = subprocess.check_output(['nvidia-smi', '-L'], text=True)\n",
            "    print(smi.strip())\n",
            "except Exception as e:\n",
            "    print(f'nvidia-smi check failed: {e}')\n"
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
            "# Copy src and third_party code to working_dir\n",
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
            "# Copy COMMIT file to working_dir\n",
            "commit_files = list(input_root.glob('**/COMMIT'))\n",
            "if commit_files:\n",
            "    shutil.copy2(commit_files[0], working_dir / 'COMMIT')\n",
            "    print(f'Copied COMMIT from {commit_files[0]}')\n",
            "\n",
            "# Find csv_root\n",
            "csv_candidates = [p for p in input_root.glob('**/data/csv') if (p / 'spoter' / 'B1_train.csv').exists()]\n",
            "if not csv_candidates:\n",
            "    csv_candidates = [p for p in input_root.glob('**/csv') if (p / 'spoter' / 'B1_train.csv').exists()]\n",
            "assert len(csv_candidates) > 0, 'Could not find csv_root!'\n",
            "csv_root = csv_candidates[0]\n",
            "print(f'Using csv_root: {csv_root}')\n",
            "\n",
            "assert (working_dir / 'src' / 'train_pose.py').exists()\n",
            "assert (working_dir / 'third_party' / 'WL-BISINDO' / 'spoter').exists()\n",
            "assert (working_dir / 'third_party' / 'WL-BISINDO' / 'Siformer').exists()\n",
            "print('Working directory setup complete!')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Skenario P1: 2 proses bersamaan (spoter B1 s0 di GPU 0, siformer B1 s0 di GPU 1)\n",
            "print('=== Menjalankan Skenario P1 ===')\n",
            "out_p1 = working_dir / 'results_p1'\n",
            "out_p1.mkdir(parents=True, exist_ok=True)\n",
            "\n",
            "cmd_p1_spoter = [\n",
            "    sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "    '--model', 'spoter', '--split', 'B1', '--seed', '0', '--epochs', '2',\n",
            "    '--csv_root', str(csv_root), '--out_root', str(out_p1), '--device', 'cuda'\n",
            "]\n",
            "cmd_p1_siformer = [\n",
            "    sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "    '--model', 'siformer', '--split', 'B1', '--seed', '0', '--epochs', '2',\n",
            "    '--csv_root', str(csv_root), '--out_root', str(out_p1), '--device', 'cuda'\n",
            "]\n",
            "\n",
            "env_gpu0 = os.environ.copy()\n",
            "env_gpu0['CUDA_VISIBLE_DEVICES'] = '0'\n",
            "env_gpu1 = os.environ.copy()\n",
            "env_gpu1['CUDA_VISIBLE_DEVICES'] = '1'\n",
            "\n",
            "t0_p1 = time.time()\n",
            "p1_sp = subprocess.Popen(cmd_p1_spoter, cwd=working_dir, env=env_gpu0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n",
            "p1_sif = subprocess.Popen(cmd_p1_siformer, cwd=working_dir, env=env_gpu1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n",
            "\n",
            "out_sp, err_sp = p1_sp.communicate()\n",
            "out_sif, err_sif = p1_sif.communicate()\n",
            "dur_p1_total = time.time() - t0_p1\n",
            "\n",
            "print('P1 SPOTER exit code:', p1_sp.returncode)\n",
            "print('P1 SPOTER stdout:\\n', out_sp)\n",
            "if err_sp: print('P1 SPOTER stderr:\\n', err_sp)\n",
            "\n",
            "print('P1 SiFormer exit code:', p1_sif.returncode)\n",
            "print('P1 SiFormer stdout:\\n', out_sif)\n",
            "if err_sif: print('P1 SiFormer stderr:\\n', err_sif)\n",
            "\n",
            "assert p1_sp.returncode == 0, 'P1 SPOTER failed!'\n",
            "assert p1_sif.returncode == 0, 'P1 SiFormer failed!'\n",
            "print(f'Skenario P1 selesai dalam {dur_p1_total:.2f}s!')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Skenario P2: 4 proses bersamaan (2 per GPU)\n",
            "# GPU 0: spoter B1 s0, spoter B1 s1\n",
            "# GPU 1: siformer B1 s0, siformer B1 s1\n",
            "print('=== Menjalankan Skenario P2 ===')\n",
            "out_p2 = working_dir / 'results_p2'\n",
            "out_p2.mkdir(parents=True, exist_ok=True)\n",
            "\n",
            "cmd_p2_sp_s0 = [\n",
            "    sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "    '--model', 'spoter', '--split', 'B1', '--seed', '0', '--epochs', '2',\n",
            "    '--csv_root', str(csv_root), '--out_root', str(out_p2), '--device', 'cuda'\n",
            "]\n",
            "cmd_p2_sp_s1 = [\n",
            "    sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "    '--model', 'spoter', '--split', 'B1', '--seed', '1', '--epochs', '2',\n",
            "    '--csv_root', str(csv_root), '--out_root', str(out_p2), '--device', 'cuda'\n",
            "]\n",
            "cmd_p2_sif_s0 = [\n",
            "    sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "    '--model', 'siformer', '--split', 'B1', '--seed', '0', '--epochs', '2',\n",
            "    '--csv_root', str(csv_root), '--out_root', str(out_p2), '--device', 'cuda'\n",
            "]\n",
            "cmd_p2_sif_s1 = [\n",
            "    sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "    '--model', 'siformer', '--split', 'B1', '--seed', '1', '--epochs', '2',\n",
            "    '--csv_root', str(csv_root), '--out_root', str(out_p2), '--device', 'cuda'\n",
            "]\n",
            "\n",
            "env_gpu0 = os.environ.copy()\n",
            "env_gpu0['CUDA_VISIBLE_DEVICES'] = '0'\n",
            "env_gpu1 = os.environ.copy()\n",
            "env_gpu1['CUDA_VISIBLE_DEVICES'] = '1'\n",
            "\n",
            "t0_p2 = time.time()\n",
            "p2_sp_s0 = subprocess.Popen(cmd_p2_sp_s0, cwd=working_dir, env=env_gpu0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n",
            "p2_sp_s1 = subprocess.Popen(cmd_p2_sp_s1, cwd=working_dir, env=env_gpu0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n",
            "p2_sif_s0 = subprocess.Popen(cmd_p2_sif_s0, cwd=working_dir, env=env_gpu1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n",
            "p2_sif_s1 = subprocess.Popen(cmd_p2_sif_s1, cwd=working_dir, env=env_gpu1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)\n",
            "\n",
            "out1, err1 = p2_sp_s0.communicate()\n",
            "out2, err2 = p2_sp_s1.communicate()\n",
            "out3, err3 = p2_sif_s0.communicate()\n",
            "out4, err4 = p2_sif_s1.communicate()\n",
            "dur_p2_total = time.time() - t0_p2\n",
            "\n",
            "print('P2 SP s0 returncode:', p2_sp_s0.returncode)\n",
            "print('P2 SP s1 returncode:', p2_sp_s1.returncode)\n",
            "print('P2 SIF s0 returncode:', p2_sif_s0.returncode)\n",
            "print('P2 SIF s1 returncode:', p2_sif_s1.returncode)\n",
            "\n",
            "assert p2_sp_s0.returncode == 0\n",
            "assert p2_sp_s1.returncode == 0\n",
            "assert p2_sif_s0.returncode == 0\n",
            "assert p2_sif_s1.returncode == 0\n",
            "print(f'Skenario P2 selesai dalam {dur_p2_total:.2f}s!')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Print ringkasan hasil P1 dan P2\n",
            "import pandas as pd\n",
            "\n",
            "print('=== HASIL SKENARIO P1 ===')\n",
            "for r in sorted((working_dir / 'results_p1').glob('*/history.csv')):\n",
            "    print(f'\\n--- {r.parent.name} history.csv ---')\n",
            "    df = pd.read_csv(r)\n",
            "    print(df[['epoch', 'durasi_epoch', 'train_loss', 'val_macro_top1']].to_string(index=False))\n",
            "\n",
            "for r in sorted((working_dir / 'results_p1').glob('*/summary.json')):\n",
            "    print(f'\\n--- {r.parent.name} summary.json ---')\n",
            "    with open(r) as f: print(json.dumps(json.load(f), indent=2))\n",
            "\n",
            "print('\\n=== HASIL SKENARIO P2 ===')\n",
            "for r in sorted((working_dir / 'results_p2').glob('*/history.csv')):\n",
            "    print(f'\\n--- {r.parent.name} history.csv ---')\n",
            "    df = pd.read_csv(r)\n",
            "    print(df[['epoch', 'durasi_epoch', 'train_loss', 'val_macro_top1']].to_string(index=False))\n",
            "\n",
            "for r in sorted((working_dir / 'results_p2').glob('*/summary.json')):\n",
            "    print(f'\\n--- {r.parent.name} summary.json ---')\n",
            "    with open(r) as f: print(json.dumps(json.load(f), indent=2))\n"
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

with open(out_dir / "parallel_test.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Generated kaggle/parallel_test files successfully.")
