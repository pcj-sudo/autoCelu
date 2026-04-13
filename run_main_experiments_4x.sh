#!/usr/bin/env bash
# Run frozen_lake_main + sokoban_main twice each; sync wandb after each run (login node).
set -euo pipefail

POD="${POD:-job-a7e428da9583-20260323113307-master-0}"
NS="${NS:-qiji}"
RAGEN="/gpfs/users/panchengjun/RAGEN2"
export WANDB_API_KEY="${WANDB_API_KEY:-2b87d229a2c0c47b6ef24079e822eaa5030ca437}"

run_in_pod() {
  local script="$1"
  kubectl exec "$POD" -n "$NS" -- bash -lc "
    set -e
    source /gpfs/users/panchengjun/miniconda3/etc/profile.d/conda.sh
    conda activate ragen2
    export WANDB_MODE=offline
    export WANDB_API_KEY=\"$WANDB_API_KEY\"
    export RAY_TMPDIR=/tmp/ray_pancj
    mkdir -p /tmp/ray_pancj
    cd \"$RAGEN\"
    bash \"$script\"
  "
}

sync_latest_wandb() {
  local label="$1"
  local latest
  latest=$(ls -td "$RAGEN"/wandb/offline-run-* 2>/dev/null | head -1)
  if [[ -z "${latest:-}" ]]; then
    echo "[$label] ERROR: no wandb/offline-run-* found"
    return 1
  fi
  echo "[$label] chmod + wandb sync: $latest"
  kubectl exec "$POD" -n "$NS" -- chmod -R 777 "$latest" 2>/dev/null || true
  wandb sync "$latest" 2>&1
}

echo "========== $(date) frozen_lake #1 =========="
run_in_pod train1_3B_frozen_lake_main.sh
sync_latest_wandb "frozen_lake_1"

echo "========== $(date) frozen_lake #2 =========="
run_in_pod train1_3B_frozen_lake_main.sh
sync_latest_wandb "frozen_lake_2"

echo "========== $(date) sokoban #1 =========="
run_in_pod train1_3B_sokoban_main.sh
sync_latest_wandb "sokoban_1"

echo "========== $(date) sokoban #2 =========="
run_in_pod train1_3B_sokoban_main.sh
sync_latest_wandb "sokoban_2"

echo "========== ALL DONE $(date) =========="
