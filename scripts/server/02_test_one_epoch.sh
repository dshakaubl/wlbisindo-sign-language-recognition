#!/usr/bin/env bash
# ==============================================================================
# 02_test_one_epoch.sh: Uji jalan 1 epoch pada split B1
# - Memeriksa penskalaan learning rate (--auto-scale-lr)
# - Memeriksa pemuatan bobot pretrained (hanya cls_head yang boleh tidak termuat)
# - Memverifikasi forward GPU, validasi, test dump, dan konversi metrik
# Dijalankan di server Linux: /path/to/wlbisindo-sign-language-recognition
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${WORK_DIR}"

mkdir -p logs work_dirs/test_1epoch_B1

LOG_FILE="logs/02_test_one_epoch_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "======================================================================"
echo "Tahap 8 - Langkah 2: Uji Coba 1 Epoch pada Split B1"
echo "Waktu mulai : $(date)"
echo "Folder kerja: ${WORK_DIR}"
echo "======================================================================"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate env-mma310 || true
fi

TEST_WORK_DIR="work_dirs/test_1epoch_B1"
rm -rf "${TEST_WORK_DIR}"
mkdir -p "${TEST_WORK_DIR}"

# 1. Jalankan pelatihan 1 epoch dengan --auto-scale-lr dan logger interval=1
echo ""
echo ">>> [1/5] Menjalankan pelatihan 1 epoch pada split B1 dengan --auto-scale-lr..."
export SPLIT="B1"
python mmaction2/tools/train.py \
    configs/mmaction/mvit_s_wlbisindo.py \
    --work-dir "${TEST_WORK_DIR}" \
    --auto-scale-lr \
    --cfg-options train_cfg.max_epochs=1 default_hooks.logger.interval=1

# Temukan file log pelatihan MMAction2
TRAIN_LOG=$(find "${TEST_WORK_DIR}" -name "*.log" | sort -V | tail -n 1)
if [[ -z "${TRAIN_LOG}" || ! -f "${TRAIN_LOG}" ]]; then
    echo "[ERROR] Log pelatihan tidak ditemukan di ${TEST_WORK_DIR}!"
    exit 1
fi
echo "Log pelatihan terdeteksi: ${TRAIN_LOG}"

# 2. Audit Pemuatan Bobot Pretrained (Pretrained Weight Loading)
echo ""
echo "======================================================================"
echo ">>> [2/5] AUDIT PEMUATAN BOBOT PRETRAINED (PRETRAINED WEIGHT LOADING):"
echo "======================================================================"
PRETRAINED_AUDIT_FILE="${TEST_WORK_DIR}/pretrained_loading_audit.txt"

# Ekstrak pesan loading checkpoint dari log MMAction2
grep -E -A 10 "(Loads checkpoint by|Load checkpoint from|The model and loaded state dict do not match|missing keys|unexpected key|size mismatch)" "${TRAIN_LOG}" \
    > "${PRETRAINED_AUDIT_FILE}" || true

cat "${PRETRAINED_AUDIT_FILE}"

echo ""
echo "--- Verifikasi Ketidakcocokan Bobot ---"
echo "Catatan: Hanya bobot cls_head (misal cls_head.fc_cls.weight/bias) yang boleh"
echo "memiliki size mismatch atau missing keys karena num_classes diubah dari 400 ke 32."
echo "Audit pemuatan disimpan di: ${PRETRAINED_AUDIT_FILE}"

# 3. Audit Penskalaan Learning Rate
echo ""
echo "======================================================================"
echo ">>> [3/5] AUDIT PENSKALAAN LEARNING RATE (--auto-scale-lr):"
echo "======================================================================"
echo "Perhitungan Teoretis:"
echo "  - base_lr di config          : 0.0016 (1.6e-3)"
echo "  - base_batch_size di config  : 256 (512 // repeat_sample=2)"
echo "  - batch nyata (1 GPU x 6)    : 6"
echo "  - rasio penskalaan           : 6 / 256 = 0.0234375"
echo "  - lr target terskala         : 0.0016 * (6/256) = 0.0000375 (3.75e-5)"
echo "  - lr iterasi 1 (LinearLR warmup start_factor 0.01): 3.75e-5 * 0.01 = 3.75e-7 (0.000000375)"
echo ""
echo "Log Iterasi Pertama dari Pelatihan:"
grep -E "Epoch\(train\)\s+\[1\]\[\s*1/" "${TRAIN_LOG}" || grep -E "Epoch\(train\)\s+\[1\]" "${TRAIN_LOG}" | head -n 1 || true

# 4. Uji Evaluasi Test Set dengan Dump Pickle
echo ""
echo ">>> [4/5] Menjalankan evaluasi test set dengan test.py (--dump)..."
CKPT_FILE="${TEST_WORK_DIR}/epoch_1.pth"
if [[ ! -f "${CKPT_FILE}" ]]; then
    CKPT_FILE=$(find "${TEST_WORK_DIR}" -name "*.pth" | head -n 1)
fi

if [[ -z "${CKPT_FILE}" || ! -f "${CKPT_FILE}" ]]; then
    echo "[ERROR] Checkpoint epoch 1 tidak ditemukan di ${TEST_WORK_DIR}!"
    exit 1
fi
echo "Checkpoint terdeteksi: ${CKPT_FILE}"

DUMP_FILE="${TEST_WORK_DIR}/test_dump.pkl"
export SPLIT="B1"
python mmaction2/tools/test.py \
    configs/mmaction/mvit_s_wlbisindo.py \
    "${CKPT_FILE}" \
    --work-dir "${TEST_WORK_DIR}" \
    --dump "${DUMP_FILE}"

if [[ ! -f "${DUMP_FILE}" ]]; then
    echo "[ERROR] Dump file ${DUMP_FILE} tidak terbentuk!"
    exit 1
fi

# 5. Konversi Hasil ke Format Standar
echo ""
echo ">>> [5/5] Mengonversi hasil dump ke format standar..."
RESULTS_DIR="${TEST_WORK_DIR}/results"
python src/mmaction/convert_results.py \
    --run-id B1_test1e \
    --split B1 \
    --dump-path "${DUMP_FILE}" \
    --work-dir "${TEST_WORK_DIR}" \
    --out-dir "${RESULTS_DIR}" \
    --seed 0

echo ""
echo "Memeriksa berkas hasil uji coba:"
ls -lh "${RESULTS_DIR}"

echo ""
echo "======================================================================"
echo "SUKSES: Uji jalan 1 epoch berhasil lengkap dari train -> test -> konversi!"
echo "Waktu selesai: $(date)"
echo "======================================================================"
