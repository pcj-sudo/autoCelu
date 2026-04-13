#!/bin/bash
# Wait for Round 2 Config 2 to finish, upload all R2 data, then run Round 3

LOG="/gpfs/users/panchengjun/math_BP_filter1_r3.log"

echo "[$(date)] Waiting for Round 2 to finish..." | tee -a "$LOG"

# Wait for the current run_math_3configs.sh to finish
while pgrep -f "run_math_3configs.sh" > /dev/null 2>&1; do
    sleep 60
done

echo "[$(date)] Round 2 finished. Starting Round 3..." | tee -a "$LOG"

cd /gpfs/users/panchengjun/RAGEN2
bash run_math_3configs.sh >> "$LOG" 2>&1

echo "[$(date)] Round 3 complete." | tee -a "$LOG"
