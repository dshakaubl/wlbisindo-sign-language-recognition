#!/usr/bin/env bash
# ==============================================================================
# 03_train_one_split.sh: Pelatihan penuh (200 epoch) untuk 1 split MViTv2-S,
# dilanjutkan evaluasi data uji dengan best checkpoint dan konversi hasil.
# Penggunaan: bash scripts/server/03_train_one_split.sh <SPLIT>
# Contoh    : bash scripts/server/03_train_one_split.sh B1
# Dijalankan di server Linux: /path/to/wlbisindo-sign-language-recognition
# ==============================================================================
set -euo pipefail

SPLIT="${1:-${SPLIT:-}}"
if [[ -z "${SPLIT}" ]]; then
    echo "[ERROR] Parameter SPLIT wajib diberikan! Contoh: bash scripts/server/03_train_one_split.sh B1"
    exit 1
fi
export SPLIT="${SPLIT}"
RUN_ID="${SPLIT}_mvit_s0"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${WORK_DIR}"

TRAIN_WORK_DIR="work_dirs/mvit/${RUN_ID}"
RESULTS_DIR="results/mvit/${RUN_ID}"
mkdir -p logs "${TRAIN_WORK_DIR}" "${RESULTS_DIR}"

# 0. Cek apakah run sudah lengkap sebelumnya
if [[ -f "${RESULTS_DIR}/summary.json" && -f "${RESULTS_DIR}/predictions.csv" && -f "${RESULTS_DIR}/history.csv" ]]; then
    echo "======================================================================"
    echo "[INFO] Run ${RUN_ID} SUDAH LENGKAP (${RESULTS_DIR}/summary.json ada)."
    echo "Melewati run ${RUN_ID} secara otomatis..."
    echo "======================================================================"
    exit 0
fi

LOG_FILE="logs/train_${RUN_ID}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

TIMINGS_LOG="logs/run_timings.log"
RUN_START_TIME=$(date +%s)
echo "[START] Run ${RUN_ID} dimulai pada $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${TIMINGS_LOG}"

# Background GPU temperature & utilization monitor (tiap 10 menit = 600 detik)
GPU_LOG="logs/gpu_temp_${RUN_ID}.log"
echo "=== GPU Monitoring Started: $(date '+%Y-%m-%d %H:%M:%S') ===" >> "${GPU_LOG}"
(
    while true; do
        echo "=== $(date '+%Y-%m-%d %H:%M:%S') ===" >> "${GPU_LOG}"
        nvidia-smi --query-gpu=timestamp,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader >> "${GPU_LOG}" 2>&1 || true
        sleep 600
    done
) &
GPU_MONITOR_PID=$!
trap 'kill ${GPU_MONITOR_PID} 2>/dev/null || true' EXIT INT TERM

# Verifikasi keberadaan file anotasi & hitung jumlah barisnya
ANN_TRAIN="data/mmaction_ann/${SPLIT}_train.txt"
ANN_VAL="data/mmaction_ann/${SPLIT}_val.txt"
ANN_TEST="data/mmaction_ann/${SPLIT}_test.txt"

for ann in "${ANN_TRAIN}" "${ANN_VAL}" "${ANN_TEST}"; do
    if [[ ! -f "${ann}" ]]; then
        echo "[ERROR] File anotasi tidak ditemukan: ${ann}"
        exit 1
    fi
done

LINES_TRAIN=$(wc -l < "${ANN_TRAIN}")
LINES_VAL=$(wc -l < "${ANN_VAL}")
LINES_TEST=$(wc -l < "${ANN_TEST}")

echo "======================================================================"
echo "Tahap 8 - Pelatihan Penuh MViTv2-S: ${RUN_ID}"
echo "Split       : ${SPLIT} (EXPORTED)"
echo "Waktu mulai : $(date)"
echo "Folder kerja: ${WORK_DIR}"
echo "Work dir    : ${TRAIN_WORK_DIR}"
echo "Results dir : ${RESULTS_DIR}"
echo "GPU Log     : ${GPU_LOG}"
echo "----------------------------------------------------------------------"
echo "Berkas Anotasi yang Digunakan untuk Split ${SPLIT}:"
echo "  - Train : ${ANN_TRAIN} (${LINES_TRAIN} baris)"
echo "  - Val   : ${ANN_VAL} (${LINES_VAL} baris)"
echo "  - Test  : ${ANN_TEST} (${LINES_TEST} baris)"
echo "======================================================================"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate env-mma310 || true
fi

# 1. Jalankan Pelatihan MMAction2 (200 Epoch) dengan Ketahanan Resume & Pengaman Split
TRAIN_CMD=(
    python mmaction2/tools/train.py
    configs/mmaction/mvit_s_wlbisindo.py
    --work-dir "${TRAIN_WORK_DIR}"
    --auto-scale-lr
)

# Cek apakah work_dir sudah memiliki checkpoint untuk auto-resume
if [[ -f "${TRAIN_WORK_DIR}/last.pth" ]]; then
    echo ">>> Ditemukan checkpoint terakhir: ${TRAIN_WORK_DIR}/last.pth"
    echo ">>> Melanjutkan pelatihan dengan opsi --resume ..."
    TRAIN_CMD+=(--resume "${TRAIN_WORK_DIR}/last.pth")
else
    LATEST_EPOCH_CKPT=$(find "${TRAIN_WORK_DIR}" -name "epoch_*.pth" 2>/dev/null | sort -V | tail -n 1 || true)
    if [[ -n "${LATEST_EPOCH_CKPT}" && -f "${LATEST_EPOCH_CKPT}" ]]; then
        echo ">>> Ditemukan checkpoint epoch terakhir: ${LATEST_EPOCH_CKPT}"
        echo ">>> Melanjutkan pelatihan dengan opsi --resume ..."
        TRAIN_CMD+=(--resume "${LATEST_EPOCH_CKPT}")
    fi
fi

echo ""
echo ">>> [1/3] Menjalankan pelatihan train.py untuk split ${SPLIT}..."
export SPLIT="${SPLIT}"
"${TRAIN_CMD[@]}" &
TRAIN_PID=$!

# PENGAMAN WAJIB: Tunggu Runner menulis config dump dan verifikasi SEBELUM pelatihan berlanjut jauh
CONFIG_DUMP="${TRAIN_WORK_DIR}/mvit_s_wlbisindo.py"
echo "Menunggu Runner menulis config dump ke ${CONFIG_DUMP} ..."
DUMP_FOUND=0
for i in {1..60}; do
    if [[ -f "${CONFIG_DUMP}" ]]; then
        DUMP_FOUND=1
        break
    fi
    if ! kill -0 ${TRAIN_PID} 2>/dev/null; then
        break
    fi
    sleep 1
done

if [[ ${DUMP_FOUND} -eq 0 ]]; then
    echo "[ERROR] Config dump ${CONFIG_DUMP} tidak terbentuk atau train.py gagal saat inisialisasi!"
    kill -9 ${TRAIN_PID} 2>/dev/null || true
    wait ${TRAIN_PID} || true
    exit 1
fi

echo ">>> [PENGAMAN WAJIB] Memeriksa isi config dump: ${CONFIG_DUMP} ..."
CHECK_FAIL=0
if ! grep -q -E "(ann_file_train\s*=\s*['\"].*${SPLIT}_train\.txt|${SPLIT}_train\.txt)" "${CONFIG_DUMP}"; then
    echo "[FATAL ERROR] ann_file_train di ${CONFIG_DUMP} TIDAK mengandung '${SPLIT}_train.txt'!"
    CHECK_FAIL=1
fi
if ! grep -q -E "(ann_file_val\s*=\s*['\"].*${SPLIT}_val\.txt|${SPLIT}_val\.txt)" "${CONFIG_DUMP}"; then
    echo "[FATAL ERROR] ann_file_val di ${CONFIG_DUMP} TIDAK mengandung '${SPLIT}_val.txt'!"
    CHECK_FAIL=1
fi
if ! grep -q -E "(ann_file_test\s*=\s*['\"].*${SPLIT}_test\.txt|${SPLIT}_test\.txt)" "${CONFIG_DUMP}"; then
    echo "[FATAL ERROR] ann_file_test di ${CONFIG_DUMP} TIDAK mengandung '${SPLIT}_test.txt'!"
    CHECK_FAIL=1
fi

if [[ ${CHECK_FAIL} -eq 1 ]]; then
    echo "[FATAL ERROR] Pemilihan split gagal pada train.py! Menghentikan pelatihan segera..."
    kill -9 ${TRAIN_PID} 2>/dev/null || true
    wait ${TRAIN_PID} || true
    exit 1
fi

echo "[PENGAMAN LOLOS] Config dump terverifikasi memakai anotasi split ${SPLIT}."
echo "Melanjutkan pelatihan..."
wait ${TRAIN_PID}

# 2. Temukan Checkpoint Terbaik (Best Mean Class Accuracy)
echo ""
echo ">>> [2/3] Menemukan checkpoint terbaik untuk pengujian..."
BEST_CKPT=""
CANDIDATES=$(find "${TRAIN_WORK_DIR}" -name "best_acc_mean1_epoch_*.pth" 2>/dev/null | sort -V || true)
if [[ -n "${CANDIDATES}" ]]; then
    BEST_CKPT=$(echo "${CANDIDATES}" | tail -n 1)
fi

if [[ -z "${BEST_CKPT}" || ! -f "${BEST_CKPT}" ]]; then
    if [[ -f "${TRAIN_WORK_DIR}/best_acc_mean1.pth" ]]; then
        BEST_CKPT="${TRAIN_WORK_DIR}/best_acc_mean1.pth"
    elif [[ -f "${TRAIN_WORK_DIR}/last.pth" ]]; then
        BEST_CKPT="${TRAIN_WORK_DIR}/last.pth"
    else
        echo "[ERROR] Checkpoint terbaik tidak ditemukan di ${TRAIN_WORK_DIR}!"
        exit 1
    fi
fi
echo "Menggunakan checkpoint terbaik: ${BEST_CKPT}"

# 3. Evaluasi Data Uji Sekali Menggunakan test.py dengan --dump & simpan test log
DUMP_FILE="${RESULTS_DIR}/test_dump.pkl"
TEST_LOG="${TRAIN_WORK_DIR}/test.log"
echo ""
echo ">>> [3/3] Mengevaluasi data uji dengan checkpoint ${BEST_CKPT}..."
export SPLIT="${SPLIT}"
python mmaction2/tools/test.py \
    configs/mmaction/mvit_s_wlbisindo.py \
    "${BEST_CKPT}" \
    --work-dir "${TRAIN_WORK_DIR}" \
    --dump "${DUMP_FILE}" 2>&1 | tee "${TEST_LOG}" &
TEST_PID=$!

# PENGAMAN WAJIB: Verifikasi config dump untuk test.py
for i in {1..30}; do
    if [[ -f "${CONFIG_DUMP}" ]]; then
        break
    fi
    if ! kill -0 ${TEST_PID} 2>/dev/null; then
        break
    fi
    sleep 1
done

if ! grep -q -E "(ann_file_test\s*=\s*['\"].*${SPLIT}_test\.txt|${SPLIT}_test\.txt)" "${CONFIG_DUMP}"; then
    echo "[FATAL ERROR] ann_file_test di ${CONFIG_DUMP} untuk test.py TIDAK mengandung '${SPLIT}_test.txt'!"
    kill -9 ${TEST_PID} 2>/dev/null || true
    wait ${TEST_PID} || true
    exit 1
fi
echo "[PENGAMAN TEST LOLOS] test.py terverifikasi memakai anotasi split ${SPLIT}."
wait ${TEST_PID}

if [[ ! -f "${DUMP_FILE}" ]]; then
    echo "[ERROR] File dump ${DUMP_FILE} tidak ditemukan!"
    exit 1
fi

# 4. Konversi dump dan log ke predictions.csv, history.csv, summary.json (dengan cross-validation)
echo ""
echo ">>> Mengonversi hasil dump ke format agregasi standar & validasi silang..."
python src/mmaction/convert_results.py \
    --run-id "${RUN_ID}" \
    --split "${SPLIT}" \
    --dump-path "${DUMP_FILE}" \
    --work-dir "${TRAIN_WORK_DIR}" \
    --test-log "${TEST_LOG}" \
    --out-dir "${RESULTS_DIR}" \
    --seed 0

# 5. Verifikasi Integritas File Hasil
for f in predictions.csv history.csv summary.json; do
    if [[ ! -f "${RESULTS_DIR}/${f}" ]]; then
        echo "[ERROR] Berkas ${RESULTS_DIR}/${f} tidak berhasil dibuat!"
        exit 1
    fi
done

RUN_END_TIME=$(date +%s)
RUN_ELAPSED=$((RUN_END_TIME - RUN_START_TIME))
echo "[FINISH] Run ${RUN_ID} selesai pada $(date '+%Y-%m-%d %H:%M:%S') (durasi: ${RUN_ELAPSED} detik)" | tee -a "${TIMINGS_LOG}"

echo ""
echo "======================================================================"
echo "SUKSES: Run ${RUN_ID} selesai sempurna!"
echo "Hasil tersimpan di: ${RESULTS_DIR}"
cat "${RESULTS_DIR}/summary.json"
echo ""
echo "Waktu selesai: $(date)"
echo "Durasi total : ${RUN_ELAPSED} detik ($((RUN_ELAPSED / 3600))j $(((RUN_ELAPSED % 3600) / 60))m $((RUN_ELAPSED % 60))d)"
echo "======================================================================"
