#!/bin/bash

eval "$(/gpfs/users/panchengjun/miniconda3/bin/conda shell.bash hook)"
conda activate ragen2

LOG_DIR="/gpfs/users/panchengjun"
MASTER_LOG="${LOG_DIR}/after_baseline_master.log"

log() {
    echo "[$(date)] $1" | tee -a "$MASTER_LOG"
}

log "Waiting for current baseline train.py to finish (checking every 60s)..."

while pgrep -f "train.py.*webshop-baseline" > /dev/null 2>&1; do
    sleep 60
done

log "Baseline train.py finished."

# Kill the loop script so it doesn't start run2
log "Killing baseline loop script (PID 24040) if still alive..."
kill 24040 2>/dev/null || true
sleep 5

# Step 1: Upload wandb offline run
log "Finding latest wandb offline run..."
cd /gpfs/users/panchengjun/RAGEN2

LATEST_RUN=$(ls -td ./wandb/offline-run-* 2>/dev/null | grep -v "\-upload$\|\-copy$" | head -1)
if [ -z "$LATEST_RUN" ]; then
    log "ERROR: No offline run found!"
else
    RUN_ID=$(basename "$LATEST_RUN" | grep -oP '[a-z0-9]{8}$')
    COPY_DIR="${LATEST_RUN}-upload"

    log "Copying ${LATEST_RUN} to ${COPY_DIR}..."
    cp -r "$LATEST_RUN" "$COPY_DIR"
    chmod -R u+rw "$COPY_DIR"
    rm -f "${COPY_DIR}/run-${RUN_ID}.wandb.synced" 2>/dev/null

    log "Uploading to wandb cloud..."
    export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
    export WANDB_BASE_URL="https://api.wandb.ai"
    WANDB_CMD="$HOME/miniconda3/envs/ragen2/bin/wandb"
    "$WANDB_CMD" sync "$COPY_DIR" 2>&1 | tail -5 | tee -a "$MASTER_LOG"
    log "Upload done."
fi

# Step 2: Cleanup
log "Stopping ray..."
ray stop --force 2>/dev/null || true
sleep 30

# Step 3: Run Celu script
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
CELU_LOG="${LOG_DIR}/webshop_celu_run1_${TIMESTAMP}.log"
log "Starting Celu training, log: ${CELU_LOG}"

cd /gpfs/users/panchengjun/RAGEN2
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=webshop-Celu-tokenmean-longerctx-stable \
    micro_batch_size_per_gpu=1 \
    trainer.rollout_data_dir="results/rollout_logs" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_mean_type=token_mean \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.max_model_len=6196 \
    actor_rollout_ref.rollout.max_num_batched_tokens=6196 \
    actor_rollout_ref.rollout.response_length=1024 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    critic.optim.lr=5e-6 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.grad_clip=0.5 \
    actor_rollout_ref.actor.optim.clip_grad=0.5 \
    critic.optim.clip_grad=0.5 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    actor_rollout_ref.actor.entropy_coeff=0.005 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    trainer.project_name='ragen_nex_3b_webshop_filter_ratio1' \
    > "${CELU_LOG}" 2>&1

CELU_EXIT=$?
log "Celu training finished with exit code ${CELU_EXIT}"
