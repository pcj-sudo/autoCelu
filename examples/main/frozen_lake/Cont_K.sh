#!/bin/bash
# FrozenLake — Cont. K (continuous Kalman gain estimate)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

python train.py --config-name _3_frozen_lake \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake_Cont_K \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.ev_loo_return_value_blend=true \
    algorithm.zero_values_exclude_self_from_mean=true \
    algorithm.zero_values_mean_type=token_mean \
    trainer.project_name=evpo_frozen_lake
