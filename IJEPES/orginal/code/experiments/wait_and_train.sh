#!/bin/bash
# Wait for GPU to free up (yangzh's process to finish), then launch P1 training.
# Usage: bash experiments/wait_and_train.sh

TARGET_PID=3643934
CHECK_INTERVAL=60  # seconds
LOG_FILE="experiments/p1_cnn_lstm_baseline/training.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for PID $TARGET_PID to finish..." | tee -a "$LOG_FILE"

while kill -0 $TARGET_PID 2>/dev/null; do
    FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    echo "[$(date '+%H:%M:%S')] GPU free: ${FREE_MEM} MiB | Process still running (PID $TARGET_PID)..." | tee -a "$LOG_FILE"
    sleep $CHECK_INTERVAL
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] PID $TARGET_PID finished! Waiting 30s for GPU cleanup..." | tee -a "$LOG_FILE"
sleep 30

FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
echo "[$(date '+%H:%M:%S')] GPU free after cleanup: ${FREE_MEM} MiB" | tee -a "$LOG_FILE"

echo "[$(date '+%H:%M:%S')] Launching P1 CNN-LSTM baseline training..." | tee -a "$LOG_FILE"
python3 -W ignore experiments/p1_cnn_lstm_baseline/train_baseline.py 2>&1 | \
    grep -v "FutureWarning\|xarray\|src/data/era5" | \
    tee -a "$LOG_FILE"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training script completed." | tee -a "$LOG_FILE"
