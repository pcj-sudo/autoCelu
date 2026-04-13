#!/bin/bash

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

DEADLINE=$(($(date +%s) + 12 * 3600))
RUN_COUNT=0
LOG_DIR="/gpfs/users/panchengjun"

eval "$(/gpfs/users/panchengjun/miniconda3/bin/conda shell.bash hook)"
conda activate ragen2

cd /gpfs/users/panchengjun/RAGEN2

while [ $(date +%s) -lt $DEADLINE ]; do
    RUN_COUNT=$((RUN_COUNT + 1))
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    LOG_FILE="${LOG_DIR}/webshop_celu_run${RUN_COUNT}_${TIMESTAMP}.log"

    echo "========================================" | tee -a "${LOG_DIR}/celu_loop_master.log"
    echo "[$(date)] Starting Celu run #${RUN_COUNT}, log: ${LOG_FILE}" | tee -a "${LOG_DIR}/celu_loop_master.log"
    echo "========================================" | tee -a "${LOG_DIR}/celu_loop_master.log"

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
        > "${LOG_FILE}" 2>&1

    EXIT_CODE=$?
    echo "[$(date)] Celu run #${RUN_COUNT} finished with exit code ${EXIT_CODE}" | tee -a "${LOG_DIR}/celu_loop_master.log"

    if [ $(date +%s) -ge $DEADLINE ]; then
        echo "[$(date)] 12h deadline reached, stopping." | tee -a "${LOG_DIR}/celu_loop_master.log"
        break
    fi

    echo "[$(date)] Cleaning up ray before next run..." | tee -a "${LOG_DIR}/celu_loop_master.log"
    ray stop --force 2>/dev/null || true
    sleep 30

done

echo "[$(date)] Loop finished. Total Celu runs: ${RUN_COUNT}" | tee -a "${LOG_DIR}/celu_loop_master.log"
