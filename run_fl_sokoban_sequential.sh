#!/usr/bin/env bash
# Run frozen_lake_main then sokoban_main sequentially on pod b0c80e.
# Wandb offline runs land in RAGEN2/wandb/; monitoring & upload handled externally.
set -euo pipefail

POD="job-b0c80e1d357c-20260323174708-master-0"
NS="qiji"
RAGEN="/gpfs/users/panchengjun/RAGEN2"

run_in_pod() {
  local script="$1"
  echo "$(date -Iseconds)  START  $script"
  kubectl exec "$POD" -n "$NS" -- bash -lc "
    set -e
    source /gpfs/users/panchengjun/miniconda3/etc/profile.d/conda.sh
    conda activate ragen2
    export WANDB_MODE=offline
    export WANDB_API_KEY='2b87d229a2c0c47b6ef24079e822eaa5030ca437'
    export RAY_TMPDIR=/tmp/ray_pancj
    mkdir -p /tmp/ray_pancj
    cd '$RAGEN'
    bash '$script'
  "
  echo "$(date -Iseconds)  END    $script  (exit=$?)"
}

echo "========== $(date -Iseconds) frozen_lake_main =========="
run_in_pod train1_3B_frozen_lake_main.sh

echo "========== $(date -Iseconds) sokoban_main =========="
run_in_pod train1_3B_sokoban_main.sh

echo "========== ALL DONE $(date -Iseconds) =========="
