#!/usr/bin/env bash
set -uo pipefail

POD="job-404687ab620c-20260325223724-master-0"
NS="qiji"
RAGEN="/gpfs/users/panchengjun/RAGEN2"
WANDB_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
ENTITY="1513723035-peking-university"

run_in_pod() {
  local label="$1"
  echo "$(date -Iseconds)  START  webshop #${label}"
  kubectl exec "$POD" -n "$NS" -- bash -lc "
    set -e
    source /gpfs/users/panchengjun/miniconda3/etc/profile.d/conda.sh
    conda activate ragen2
    export WANDB_MODE=offline
    export WANDB_API_KEY='$WANDB_KEY'
    export RAY_TMPDIR=/tmp/ray_pancj
    mkdir -p /tmp/ray_pancj
    cd '$RAGEN'
    bash train1_3B_webshop_main.sh
  "
  local rc=$?
  echo "$(date -Iseconds)  END    webshop #${label}  (exit=$rc)"
  return $rc
}

sync_latest_wandb() {
  local label="$1"
  local latest
  latest=$(ls -td "$RAGEN"/wandb/offline-run-* 2>/dev/null | head -1)
  if [[ -z "${latest:-}" ]]; then
    echo "[$label] ERROR: no offline-run found"
    return 1
  fi
  echo "[$label] chmod + wandb sync: $latest"
  kubectl exec "$POD" -n "$NS" -- chmod -R 777 "$latest" 2>/dev/null || true
  env -u https_proxy -u http_proxy -u HTTPS_PROXY -u HTTP_PROXY \
    WANDB_API_KEY="$WANDB_KEY" \
    wandb sync --entity "$ENTITY" "$latest" 2>&1
}

for i in 1 2 3; do
  echo ""
  echo "========== $(date -Iseconds) webshop run #$i / 3 =========="
  if run_in_pod "$i"; then
    sync_latest_wandb "webshop_$i"
  else
    echo "webshop #$i FAILED (exit=$?), continuing to next run..."
  fi
done

echo ""
echo "========== ALL 3 RUNS DONE $(date -Iseconds) =========="
