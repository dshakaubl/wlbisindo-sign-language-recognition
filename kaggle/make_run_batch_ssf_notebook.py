"""
Generator Notebook Kaggle run_batch_ssf untuk Pelatihan Ulang Model Pose dengan Signing-Space Filter (Tahap 11d).
Mendukung run_id berakhiran _ssf (misal B4_spoter_s0_ssf) dan membaca dataset wlbisindo-si-data-ssf.
"""

import argparse
import json
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Generate run_batch notebook with SSF dataset")
    parser.add_argument("--batch", type=int, choices=[0, 1, 2, 3, 4], default=0,
                        help="Batch number (0: Test [2 runs, 2 epochs], 1: B1 & B2 [12 runs], 2: B3 & B4 [12 runs], 3: B5 [6 runs], 4: A [6 runs])")
    parser.add_argument("--target_dir", type=str, default="kaggle/run_batch",
                        help="Target output directory (default: kaggle/run_batch)")
    return parser.parse_args()

args = parse_args()

out_dir = Path(args.target_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Tentukan RUNS dengan akhiran _ssf
if args.batch == 0:
    runs = ["B4_spoter_s0_ssf", "B4_siformer_s0_ssf"]
    batch_title = "Uji Jalan SSF 2 Epoch (B4_spoter_s0_ssf & B4_siformer_s0_ssf)"
    epochs_val = 2
    slots_per_gpu = 1
elif args.batch == 1:
    runs = [
        "B1_spoter_s0_ssf", "B1_siformer_s0_ssf",
        "B1_spoter_s1_ssf", "B1_siformer_s1_ssf",
        "B1_spoter_s2_ssf", "B1_siformer_s2_ssf",
        "B2_spoter_s0_ssf", "B2_siformer_s0_ssf",
        "B2_spoter_s1_ssf", "B2_siformer_s1_ssf",
        "B2_spoter_s2_ssf", "B2_siformer_s2_ssf"
    ]
    batch_title = "Skenario B SSF - Batch 1 (B1 & B2, 12 runs)"
    epochs_val = 100
    slots_per_gpu = 2
elif args.batch == 2:
    runs = [
        "B3_spoter_s0_ssf", "B3_siformer_s0_ssf",
        "B3_spoter_s1_ssf", "B3_siformer_s1_ssf",
        "B3_spoter_s2_ssf", "B3_siformer_s2_ssf",
        "B4_spoter_s0_ssf", "B4_siformer_s0_ssf",
        "B4_spoter_s1_ssf", "B4_siformer_s1_ssf",
        "B4_spoter_s2_ssf", "B4_siformer_s2_ssf"
    ]
    batch_title = "Skenario B SSF - Batch 2 (B3 & B4, 12 runs)"
    epochs_val = 100
    slots_per_gpu = 2
elif args.batch == 3:
    runs = [
        "B5_spoter_s0_ssf", "B5_siformer_s0_ssf",
        "B5_spoter_s1_ssf", "B5_siformer_s1_ssf",
        "B5_spoter_s2_ssf", "B5_siformer_s2_ssf"
    ]
    batch_title = "Skenario B SSF - Batch 3 (B5, 6 runs)"
    epochs_val = 100
    slots_per_gpu = 2
elif args.batch == 4:
    runs = [
        "A_spoter_s0_ssf", "A_siformer_s0_ssf",
        "A_spoter_s1_ssf", "A_siformer_s1_ssf",
        "A_spoter_s2_ssf", "A_siformer_s2_ssf"
    ]
    batch_title = "Skenario A SSF - Batch 4 (A, 6 runs)"
    epochs_val = 100
    slots_per_gpu = 2

# Metadata dataset SSF (gunakan variabel lingkungan KAGGLE_USERNAME)
metadata = {
    "id": f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/run-batch-scenario-a",
    "title": "run-batch-scenario-a",
    "code_file": "run_batch.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "docker_image_pinning_type": "original",
    "dataset_sources": [
        f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/wlbisindo-si-data-ssf",
        f"{os.environ.get('KAGGLE_USERNAME', '<your-kaggle-username>')}/wlbisindo-si-code"
    ],
    "kernel_sources": [],
    "competition_sources": []
}

with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

# Notebook Cells
cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [f"# WL-BISINDO Batch Runner dengan Signing-Space Filter: {batch_title}"]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Parameter Utama Run Batch SSF\n",
            f"RUNS = {json.dumps(runs, indent=4)}\n",
            f"SLOTS_PER_GPU = {slots_per_gpu}\n",
            f"EPOCHS = {epochs_val}\n",
            "\n",
            "print(f'Configured RUNS ({len(RUNS)} runs): {RUNS}')\n",
            "print(f'SLOTS_PER_GPU: {SLOTS_PER_GPU}')\n",
            "print(f'EPOCHS: {EPOCHS}')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Pengaman Lingkungan (STRICT)\n",
            "import os\n",
            "import sys\n",
            "import psutil\n",
            "import torch\n",
            "\n",
            "print('=== Verifikasi Pengaman Lingkungan (STRICT) ===')\n",
            "\n",
            "# 1. Versi Python harus 3.13.x\n",
            "py_ver = sys.version_info\n",
            "print(f'Python version: {sys.version}')\n",
            "assert py_ver.major == 3 and py_ver.minor == 13, (\n",
            "    f'STRICT check failed: Python version must be 3.13.x, found {sys.version}'\n",
            ")\n",
            "\n",
            "# 2. Versi PyTorch harus 2.11.0+cu128\n",
            "print(f'PyTorch version: {torch.__version__}')\n",
            "assert torch.__version__ == '2.11.0+cu128', (\n",
            "    f'STRICT check failed: PyTorch version must be \"2.11.0+cu128\", found \"{torch.__version__}\"'\n",
            ")\n",
            "\n",
            "# 3. GPU harus tersedia dan memuat \"T4\"\n",
            "assert torch.cuda.is_available(), 'STRICT check failed: CUDA is not available!'\n",
            "n_gpus = torch.cuda.device_count()\n",
            "print(f'Visible GPU count: {n_gpus}')\n",
            "assert n_gpus >= 2, f'STRICT check failed: Expected at least 2 GPUs, found {n_gpus}'\n",
            "\n",
            "for i in range(n_gpus):\n",
            "    gpu_name = torch.cuda.get_device_name(i)\n",
            "    print(f'GPU {i}: {gpu_name}')\n",
            "    assert 'T4' in gpu_name, (\n",
            "        f'STRICT check failed: GPU {i} (\"{gpu_name}\") does not contain \"T4\"!'\n",
            "    )\n",
            "\n",
            "# 4. RAM & CPU Info\n",
            "print(f'os.cpu_count(): {os.cpu_count()}')\n",
            "mem = psutil.virtual_memory()\n",
            "print(f'Total RAM: {mem.total / (1024**3):.2f} GB')\n",
            "print(f'Available RAM: {mem.available / (1024**3):.2f} GB')\n",
            "\n",
            "# 5. Dependencies check\n",
            "for dep in ['torchvision', 'numpy', 'pandas', 'sklearn']:\n",
            "    mod = __import__(dep)\n",
            "    print(f'Dependency OK: {dep} ({getattr(mod, \"__version__\", \"unknown\")})')\n",
            "\n",
            "print('\\nSemua pengaman lingkungan STRICT LOLOS!')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Setup Working Directory\n",
            "import shutil\n",
            "from pathlib import Path\n",
            "\n",
            "working_dir = Path('/kaggle/working')\n",
            "input_root = Path('/kaggle/input')\n",
            "\n",
            "# Salin src\n",
            "src_sources = [p for p in input_root.glob('**/src') if (p / 'train_pose.py').exists()]\n",
            "assert len(src_sources) > 0, 'Could not find src in input datasets!'\n",
            "dest_src = working_dir / 'src'\n",
            "if dest_src.exists():\n",
            "    shutil.rmtree(dest_src)\n",
            "shutil.copytree(src_sources[0], dest_src)\n",
            "print(f'Copied src from {src_sources[0]}')\n",
            "\n",
            "# Salin third_party\n",
            "tp_sources = [p for p in input_root.glob('**/WL-BISINDO') if (p / 'spoter').exists() and (p / 'Siformer').exists()]\n",
            "assert len(tp_sources) > 0, 'Could not find third_party in input datasets!'\n",
            "dest_tp = working_dir / 'third_party' / 'WL-BISINDO'\n",
            "if dest_tp.exists():\n",
            "    shutil.rmtree(dest_tp)\n",
            "dest_tp.parent.mkdir(parents=True, exist_ok=True)\n",
            "shutil.copytree(tp_sources[0], dest_tp)\n",
            "print(f'Copied third_party from {tp_sources[0]}')\n",
            "\n",
            "# Salin COMMIT\n",
            "commit_files = list(input_root.glob('**/COMMIT'))\n",
            "if commit_files:\n",
            "    shutil.copy2(commit_files[0], working_dir / 'COMMIT')\n",
            "    print(f'Copied COMMIT from {commit_files[0]}')\n",
            "\n",
            "# Lokasi data CSV SSF (membaca wlbisindo-si-data-ssf)\n",
            "csv_candidates = [p for p in input_root.glob('**/wlbisindo-si-data-ssf/**/data/csv_ssf') if (p / 'spoter').exists()]\n",
            "if not csv_candidates:\n",
            "    csv_candidates = [p for p in input_root.glob('**/data/csv_ssf') if (p / 'spoter').exists()]\n",
            "if not csv_candidates:\n",
            "    csv_candidates = [p for p in input_root.glob('**/wlbisindo-si-data-ssf/**/data/csv') if (p / 'spoter').exists()]\n",
            "if not csv_candidates:\n",
            "    csv_candidates = [p for p in input_root.glob('**/data/csv') if (p / 'spoter').exists()]\n",
            "assert len(csv_candidates) > 0, 'Could not find csv_root with spoter folder in wlbisindo-si-data-ssf!'\n",
            "csv_root = csv_candidates[0]\n",
            "print(f'Using csv_root (SSF): {csv_root}')\n",
            "assert 'csv_ssf' in str(csv_root), f'Assert failed: csv_root ({csv_root}) does not contain csv_ssf!'\n",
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
            "# Penjadwal Antrean Multiprocessing dengan run_id _ssf\n",
            "import time\n",
            "import subprocess\n",
            "from collections import deque\n",
            "\n",
            "out_results_dir = working_dir / 'results'\n",
            "out_results_dir.mkdir(parents=True, exist_ok=True)\n",
            "\n",
            "# Parsing runs (misal: B4_spoter_s0_ssf)\n",
            "parsed_runs = []\n",
            "for r in RUNS:\n",
            "    parts = r.split('_')\n",
            "    split = parts[0]\n",
            "    model = parts[1]\n",
            "    seed = int(parts[2].replace('s', ''))\n",
            "    parsed_runs.append({\n",
            "        'run_id': r,\n",
            "        'split': split,\n",
            "        'model': model,\n",
            "        'seed': seed\n",
            "    })\n",
            "\n",
            "# Buat slot GPU (2 GPU x SLOTS_PER_GPU)\n",
            "NUM_GPUS = 2\n",
            "total_slots = NUM_GPUS * SLOTS_PER_GPU\n",
            "slots = []\n",
            "for g in range(NUM_GPUS):\n",
            "    for s in range(SLOTS_PER_GPU):\n",
            "        slots.append({\n",
            "            'slot_id': len(slots),\n",
            "            'gpu_id': g,\n",
            "            'running_task': None,\n",
            "            'proc': None,\n",
            "            'log_file': None,\n",
            "            'start_time': None\n",
            "        })\n",
            "\n",
            "queue = deque(parsed_runs)\n",
            "completed_results = []\n",
            "\n",
            "print(f'=== Memulai Eksekusi {len(parsed_runs)} Run SSF pada {total_slots} Slot ({NUM_GPUS} GPU x {SLOTS_PER_GPU} slot) ===')\n",
            "\n",
            "def pick_next_task_for_gpu(gpu_id):\n",
            "    running_models = [\n",
            "        s['running_task']['model']\n",
            "        for s in slots\n",
            "        if s['gpu_id'] == gpu_id and s['running_task'] is not None\n",
            "    ]\n",
            "    if len(running_models) == 1:\n",
            "        preferred_model = 'siformer' if running_models[0] == 'spoter' else 'spoter'\n",
            "        for idx, task in enumerate(queue):\n",
            "            if task['model'] == preferred_model:\n",
            "                del queue[idx]\n",
            "                return task\n",
            "    return queue.popleft() if queue else None\n",
            "\n",
            "def launch_task_on_slot(slot, task):\n",
            "    run_id = task['run_id']\n",
            "    run_dir = out_results_dir / run_id\n",
            "    run_dir.mkdir(parents=True, exist_ok=True)\n",
            "    log_path = run_dir / 'run.log'\n",
            "    log_file = open(log_path, 'w', encoding='utf-8')\n",
            "    \n",
            "    cmd = [\n",
            "        sys.executable, str(working_dir / 'src' / 'train_pose.py'),\n",
            "        '--model', task['model'],\n",
            "        '--split', task['split'],\n",
            "        '--seed', str(task['seed']),\n",
            "        '--run_id', run_id,\n",
            "        '--epochs', str(EPOCHS),\n",
            "        '--csv_root', str(csv_root),\n",
            "        '--out_root', str(out_results_dir),\n",
            "        '--device', 'auto',\n",
            "        '--ssf'\n",
            "    ]\n",
            "    \n",
            "    env = os.environ.copy()\n",
            "    env['CUDA_VISIBLE_DEVICES'] = str(slot['gpu_id'])\n",
            "    \n",
            "    proc = subprocess.Popen(\n",
            "        cmd,\n",
            "        cwd=str(working_dir),\n",
            "        stdout=log_file,\n",
            "        stderr=subprocess.STDOUT,\n",
            "        env=env\n",
            "    )\n",
            "    \n",
            "    slot['running_task'] = task\n",
            "    slot['proc'] = proc\n",
            "    slot['log_file'] = log_file\n",
            "    slot['start_time'] = time.time()\n",
            "    print(f'[{time.strftime(\"%H:%M:%S\")}] [START] Slot {slot[\"slot_id\"]} (GPU {slot[\"gpu_id\"]}): {run_id} (PID: {proc.pid})')\n",
            "\n",
            "# Dispatch awal\n",
            "for slot in slots:\n",
            "    if queue:\n",
            "        task = pick_next_task_for_gpu(slot['gpu_id'])\n",
            "        if task:\n",
            "            launch_task_on_slot(slot, task)\n",
            "\n",
            "# Polling loop\n",
            "start_batch_time = time.time()\n",
            "while any(slot['proc'] is not None for slot in slots):\n",
            "    time.sleep(5)\n",
            "    for slot in slots:\n",
            "        proc = slot['proc']\n",
            "        if proc is not None:\n",
            "            ret = proc.poll()\n",
            "            if ret is not None:\n",
            "                slot['log_file'].close()\n",
            "                dur = time.time() - slot['start_time']\n",
            "                task = slot['running_task']\n",
            "                run_id = task['run_id']\n",
            "                \n",
            "                print(f'[{time.strftime(\"%H:%M:%S\")}] [FINISH] Slot {slot[\"slot_id\"]} (GPU {slot[\"gpu_id\"]}): {run_id} Exit Code: {ret} Durasi: {dur:.1f}s ({dur/60:.2f}m)')\n",
            "                \n",
            "                last_pt = out_results_dir / run_id / 'last.pt'\n",
            "                if ret == 0 and last_pt.exists():\n",
            "                    try:\n",
            "                        last_pt.unlink()\n",
            "                        print(f'  -> last.pt dihapus dari {run_id}')\n",
            "                    except Exception as e:\n",
            "                        print(f'  -> Gagal menghapus last.pt: {e}')\n",
            "                \n",
            "                completed_results.append({\n",
            "                    'run_id': run_id,\n",
            "                    'model': task['model'],\n",
            "                    'seed': task['seed'],\n",
            "                    'gpu_id': slot['gpu_id'],\n",
            "                    'exit_code': ret,\n",
            "                    'durasi_s': round(dur, 2)\n",
            "                })\n",
            "                \n",
            "                slot['running_task'] = None\n",
            "                slot['proc'] = None\n",
            "                slot['log_file'] = None\n",
            "                slot['start_time'] = None\n",
            "                \n",
            "                if queue:\n",
            "                    next_task = pick_next_task_for_gpu(slot['gpu_id'])\n",
            "                    if next_task:\n",
            "                        launch_task_on_slot(slot, next_task)\n",
            "\n",
            "total_batch_dur = time.time() - start_batch_time\n",
            "print(f'\\n=== Semua Run Selesai dalam {total_batch_dur:.1f}s ({total_batch_dur/60:.2f} menit)! ===\\n')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Ringkasan Akhir Status & Metrik Semua Run SSF\n",
            "import json\n",
            "import pandas as pd\n",
            "\n",
            "rows = []\n",
            "for res in completed_results:\n",
            "    run_id = res['run_id']\n",
            "    sum_file = out_results_dir / run_id / 'summary.json'\n",
            "    \n",
            "    info = {\n",
            "        'run_id': run_id,\n",
            "        'model': res['model'],\n",
            "        'seed': res['seed'],\n",
            "        'exit_code': res['exit_code'],\n",
            "        'durasi_s': res['durasi_s'],\n",
            "        'git_commit': 'N/A',\n",
            "        'best_epoch': None,\n",
            "        'val_macro_top1': None,\n",
            "        'test_macro_top1': None,\n",
            "        'test_micro_top1': None,\n",
            "        'test_macro_top5': None\n",
            "    }\n",
            "    \n",
            "    if sum_file.exists():\n",
            "        try:\n",
            "            with open(sum_file) as f:\n",
            "                sd = json.load(f)\n",
            "            info['git_commit'] = sd.get('git_commit', 'unknown')\n",
            "            info['best_epoch'] = sd.get('best_epoch')\n",
            "            info['val_macro_top1'] = sd.get('val_terbaik')\n",
            "            info['test_macro_top1'] = sd.get('test_macro_top1')\n",
            "            info['test_micro_top1'] = sd.get('micro_top1')\n",
            "            info['test_macro_top5'] = sd.get('macro_top5')\n",
            "        except Exception as e:\n",
            "            print(f'Error reading {sum_file}: {e}')\n",
            "            \n",
            "    rows.append(info)\n",
            "\n",
            "df_summary = pd.DataFrame(rows)\n",
            "print('=== RINGKASAN STATUS RUN PRODUKSI SSF ===')\n",
            "print(df_summary.to_string(index=False))\n"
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

with open(out_dir / "run_batch.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Generated kaggle/run_batch_ssf for Batch {args.batch} ({len(runs)} runs) successfully.")
