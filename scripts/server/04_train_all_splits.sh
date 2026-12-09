#!/usr/bin/env bash
# ==============================================================================
# 04_train_all_splits.sh: Menjalankan keenam run MViTv2-S berurutan:
# Skenario B (B1, B2, B3, B4, B5) dan Skenario A.
# Fitur ketahanan:
# - Bisa dijalankan ulang kapan saja.
# - Otomatis mendeteksi run yang sudah selesai (summary.json) dan melewatinya.
# - Otomatis melanjutkan pelatihan yang terhenti menggunakan checkpoint terakhir (--resume).
# - Mencatat waktu mulai/selesai tiap run ke logs/run_timings.log.
# - Mencatat suhu GPU tiap 10 menit ke logs/gpu_temp_{RUN_ID}.log.
# Dijalankan di server Linux: /path/to/wlbisindo-sign-language-recognition
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${WORK_DIR}"

mkdir -p logs

LOG_FILE="logs/04_train_all_splits_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

TIMINGS_LOG="logs/run_timings.log"
TOTAL_START_TIME=$(date +%s)
echo "======================================================================"
echo "Tahap 8 - Eksekusi Seluruh 6 Run MViTv2-S (B1..B5 dan A)"
echo "Waktu mulai : $(date)"
echo "Folder kerja: ${WORK_DIR}"
echo "======================================================================"
echo "[START_ALL] Pelatihan seluruh split dimulai pada $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${TIMINGS_LOG}"

SPLITS=("B1" "B2" "B3" "B4" "B5" "A")
TOTAL=${#SPLITS[@]}

for idx in "${!SPLITS[@]}"; do
    SPLIT="${SPLITS[$idx]}"
    STEP=$((idx + 1))
    RUN_ID="${SPLIT}_mvit_s0"
    SUMM="results/mvit/${RUN_ID}/summary.json"

    echo ""
    echo "######################################################################"
    if [[ -f "${SUMM}" ]]; then
        echo ">>> [${STEP}/${TOTAL}] Split ${SPLIT} (${RUN_ID}) SUDAH SELESAI sebelumnya."
        echo ">>> Melewati eksekusi dan lanjut ke split berikutnya..."
    else
        echo ">>> [${STEP}/${TOTAL}] Memulai / Melanjutkan Split ${SPLIT} (${RUN_ID})"
        echo ">>> Waktu: $(date)"
    fi
    echo "######################################################################"

    export SPLIT="${SPLIT}"
    bash "${SCRIPT_DIR}/03_train_one_split.sh" "${SPLIT}"

    echo ">>> Status Run [${STEP}/${TOTAL}]: Split ${SPLIT} selesai/diverifikasi OK!"
done

TOTAL_END_TIME=$(date +%s)
TOTAL_ELAPSED=$((TOTAL_END_TIME - TOTAL_START_TIME))
echo "[FINISH_ALL] Seluruh split selesai pada $(date '+%Y-%m-%d %H:%M:%S') (total durasi: ${TOTAL_ELAPSED} detik)" | tee -a "${TIMINGS_LOG}"

echo ""
echo "======================================================================"
echo "Ringkasan Hasil Seluruh Run Tahap 8 (MViTv2-S):"
echo "======================================================================"
printf "%-10s %-12s %-14s %-14s %-14s\n" "Split" "Best Epoch" "Val Macro" "Test Macro-1" "Test Macro-5"
echo "----------------------------------------------------------------------"

for SPLIT in "${SPLITS[@]}"; do
    RUN_ID="${SPLIT}_mvit_s0"
    SUMM="results/mvit/${RUN_ID}/summary.json"
    if [[ -f "${SUMM}" ]]; then
        python -c "
import json
with open('${SUMM}') as f:
    d = json.load(f)
print(f\"{d['split']:<10} {d['best_epoch']:<12} {d['val_terbaik']*100:<14.2f} {d['test_macro_top1']*100:<14.2f} {d['macro_top5']*100:<14.2f}\")
"
    else
        printf "%-10s %-12s %-14s %-14s %-14s\n" "${SPLIT}" "MISSING" "-" "-" "-"
    fi
done

echo "======================================================================"
echo "Seluruh ${TOTAL} run selesai dalam $((TOTAL_ELAPSED / 3600)) jam $(((TOTAL_ELAPSED % 3600) / 60)) menit $((TOTAL_ELAPSED % 60)) detik!"
echo "Waktu selesai: $(date)"
echo "======================================================================"
