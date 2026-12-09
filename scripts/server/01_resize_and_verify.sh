#!/usr/bin/env bash
# ==============================================================================
# 01_resize_and_verify.sh: Resize 1600 video ke data/videos_256 dan verifikasi
# Dijalankan di server Linux: /path/to/wlbisindo-sign-language-recognition
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${WORK_DIR}"

mkdir -p logs data/videos_256

LOG_FILE="logs/01_resize_and_verify_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "======================================================================"
echo "Tahap 8 - Langkah 1: Resize dan Verifikasi Video BISINDO"
echo "Waktu mulai : $(date)"
echo "Folder kerja: ${WORK_DIR}"
echo "======================================================================"

# 1. Aktifkan Conda Environment env-mma310
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate env-mma310 || true
fi

echo "Python  : $(which python || echo 'not found')"
echo "PyTorch : $(python -c 'import torch; print(torch.__version__, "CUDA:", torch.cuda.is_available())')"
echo "FFmpeg  : $(which ffmpeg || echo 'not found')"

# 2. Resize video ke sisi pendek 256 px (5 proses paralel)
echo ""
echo ">>> [1/2] Menjalankan src/video/resize_videos.py (5 proses)..."
python src/video/resize_videos.py \
    --input-dir data/raw_videos \
    --output-dir data/videos_256 \
    --num-workers 5 \
    --crf 18

# 3. Verifikasi frame dengan Decord dan PyAV terhadap meta.csv
echo ""
echo ">>> [2/2] Menjalankan src/video/verify_videos.py (5 proses)..."
python src/video/verify_videos.py \
    --videos-dir data/videos_256 \
    --meta-csv data/keypoints/meta.csv \
    --num-workers 5

echo ""
echo "======================================================================"
echo "SUKSES: Seluruh video berhasil di-resize dan frame terverifikasi 100%!"
echo "Waktu selesai: $(date)"
echo "======================================================================"
