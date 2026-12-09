#!/usr/bin/env bash
# ==============================================================================
# 05_dump_val_scores.sh: Ekstraksi probabilitas penuh (dump scores) data VALIDASI
# untuk model visual MViTv2-S MMAction2 menggunakan best checkpoint tiap split.
#
# Penggunaan:
#   1. Semua split berurutan: bash scripts/server/05_dump_val_scores.sh
#   2. Satu split tertentu  : bash scripts/server/05_dump_val_scores.sh <SPLIT>
#      Contoh               : bash scripts/server/05_dump_val_scores.sh B1
#
# Dijalankan di server Linux: /path/to/wlbisindo-sign-language-recognition
# Target keluaran: results/mvit/{run_id}/val_dump.pkl
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${WORK_DIR}"

mkdir -p logs

LOG_FILE="logs/05_dump_val_scores_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate env-mma310 || true
fi

TARGET_SPLIT="${1:-${SPLIT:-all}}"

if [[ "${TARGET_SPLIT}" == "all" || "${TARGET_SPLIT}" == "ALL" ]]; then
    SPLITS=("B1" "B2" "B3" "B4" "B5" "A")
else
    SPLITS=("${TARGET_SPLIT}")
fi

echo "======================================================================"
echo "Tahap 11 - Dump Probabilitas Validasi MViTv2-S (MMAction2)"
echo "Waktu mulai : $(date)"
echo "Folder kerja: ${WORK_DIR}"
echo "Daftar split: ${SPLITS[*]}"
echo "======================================================================"

for SPLIT in "${SPLITS[@]}"; do
    export SPLIT="${SPLIT}"
    RUN_ID="${SPLIT}_mvit_s0"
    TRAIN_WORK_DIR="work_dirs/mvit/${RUN_ID}"
    RESULTS_DIR="results/mvit/${RUN_ID}"
    VAL_DUMP_FILE="${RESULTS_DIR}/val_dump.pkl"
    VAL_ANN_FILE="data/mmaction_ann/${SPLIT}_val.txt"
    CONFIG_DUMP="${TRAIN_WORK_DIR}/mvit_s_wlbisindo.py"

    echo ""
    echo "----------------------------------------------------------------------"
    echo ">>> Memproses Dump Validasi Split: ${SPLIT} (${RUN_ID})"
    echo "----------------------------------------------------------------------"

    # 1. Verifikasi berkas anotasi validasi
    if [[ ! -f "${VAL_ANN_FILE}" ]]; then
        echo "[ERROR] Berkas anotasi validasi tidak ditemukan: ${VAL_ANN_FILE}"
        exit 1
    fi
    LINES_VAL=$(wc -l < "${VAL_ANN_FILE}")
    echo "Anotasi validasi : ${VAL_ANN_FILE} (${LINES_VAL} baris)"

    # 2. Temukan checkpoint terbaik (Best Mean Class Accuracy)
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
    echo "Checkpoint terbaik: ${BEST_CKPT}"

    mkdir -p "${RESULTS_DIR}"

    # Hapus file config dump lama di work-dir jika ada agar pengaman mendeteksi penulisan baru
    rm -f "${CONFIG_DUMP}"

    # 3. Jalankan tools/test.py dengan data validasi sebagai test_dataloader
    VAL_TEST_LOG="logs/val_eval_${RUN_ID}_$(date +%Y%m%d_%H%M%S).log"
    echo "Menjalankan tools/test.py pada anotasi validasi..."
    
    python mmaction2/tools/test.py \
        configs/mmaction/mvit_s_wlbisindo.py \
        "${BEST_CKPT}" \
        --work-dir "${TRAIN_WORK_DIR}" \
        --cfg-options test_dataloader.dataset.ann_file="${VAL_ANN_FILE}" \
        --dump "${VAL_DUMP_FILE}" 2>&1 | tee "${VAL_TEST_LOG}" &
    TEST_PID=$!

    # 4. PENGAMAN WAJIB: Verifikasi config dump yang ditulis Runner
    echo "Menunggu Runner menulis config dump ke ${CONFIG_DUMP} ..."
    DUMP_FOUND=0
    for i in {1..30}; do
        if [[ -f "${CONFIG_DUMP}" ]]; then
            DUMP_FOUND=1
            break
        fi
        if ! kill -0 ${TEST_PID} 2>/dev/null; then
            break
        fi
        sleep 1
    done

    if [[ ${DUMP_FOUND} -eq 0 ]]; then
        echo "[ERROR] Config dump ${CONFIG_DUMP} tidak terbentuk atau test.py gagal inisialisasi!"
        kill -9 ${TEST_PID} 2>/dev/null || true
        wait ${TEST_PID} || true
        exit 1
    fi

    # Verifikasi ketat bahwa ann_file di test_dataloader benar-benar mengarah ke ${SPLIT}_val.txt
    if ! grep -q -E "(ann_file.*${SPLIT}_val\.txt|${SPLIT}_val\.txt)" "${CONFIG_DUMP}"; then
        echo "[FATAL ERROR] Config dump di ${CONFIG_DUMP} TIDAK mengandung '${SPLIT}_val.txt'!"
        echo "Menghentikan evaluasi segera untuk mencegah salah evaluasi split/subset data..."
        kill -9 ${TEST_PID} 2>/dev/null || true
        wait ${TEST_PID} || true
        exit 1
    fi
    echo "[PENGAMAN LOLOS] Config dump terverifikasi memakai anotasi validasi: ${VAL_ANN_FILE}."

    # Tunggu evaluasi selesai
    wait ${TEST_PID}

    # 5. Verifikasi keberadaan dan integritas berkas dump
    if [[ ! -f "${VAL_DUMP_FILE}" ]]; then
        echo "[ERROR] Gagal membuat file dump validasi: ${VAL_DUMP_FILE}"
        exit 1
    fi

    DUMP_SIZE=$(stat -c%s "${VAL_DUMP_FILE}" 2>/dev/null || stat -f%z "${VAL_DUMP_FILE}" 2>/dev/null || wc -c < "${VAL_DUMP_FILE}")
    echo "[SUKSES] Berkas dump validasi terbentuk: ${VAL_DUMP_FILE} (${DUMP_SIZE} bytes)"
done

echo ""
echo "======================================================================"
echo "SUKSES: Seluruh proses dump validasi selesai!"
echo "Waktu selesai: $(date)"
echo "File hasil siap diunduh ke laptop lokal:"
for SPLIT in "${SPLITS[@]}"; do
    echo "  - results/mvit/${SPLIT}_mvit_s0/val_dump.pkl"
done
echo "======================================================================"
