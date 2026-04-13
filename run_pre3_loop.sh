#!/bin/bash

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

TOTAL_RUNS=3
DEADLINE=$(($(date +%s) + 11*3600))
LOG="/gpfs/users/panchengjun/pre3_loop.log"
MY_PID=$$

echo "[$(date)] Loop started (PID=$MY_PID, $TOTAL_RUNS runs, deadline $(date -d @$DEADLINE))" >> "$LOG"

for i in $(seq 1 $TOTAL_RUNS); do
    NOW=$(date +%s)
    if [ $NOW -ge $DEADLINE ]; then
        echo "[$(date)] Deadline reached after $((i-1)) runs." >> "$LOG"
        break
    fi

    RUN_NUM=$((i + 4))
    LOGFILE="/gpfs/users/panchengjun/frozen_lake_pre3_run${RUN_NUM}.log"

    export RUN_SUFFIX="-run${RUN_NUM}"
    echo "[$(date)] ======== Starting run${RUN_NUM} ($i/$TOTAL_RUNS) suffix=${RUN_SUFFIX} ========" >> "$LOG"

    cd /gpfs/users/panchengjun/RAGEN2
    bash train1_3B_frozen_lake_pre3.sh > "$LOGFILE" 2>&1
    EC=$?
    echo "[$(date)] run${RUN_NUM} exit code: $EC" >> "$LOG"

    for pid in $(pgrep -f "ray::" 2>/dev/null); do
        [ "$pid" != "$MY_PID" ] && kill -9 "$pid" 2>/dev/null
    done
    sleep 10
done

echo "[$(date)] ======== All loops finished ========" >> "$LOG"
