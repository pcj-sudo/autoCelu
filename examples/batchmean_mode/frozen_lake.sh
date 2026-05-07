#!/bin/bash
# FrozenLake — EVPO with threshold=1 (always use batch mean)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

python train.py --config-name _3_frozen_lake \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake_batchmean_mode \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_vf_explained_var_threshold=1 \
    algorithm.zero_values_mean_type=token_mean \
    trainer.total_training_steps=200 \
    trainer.project_name=evpo_batchmean_mode
