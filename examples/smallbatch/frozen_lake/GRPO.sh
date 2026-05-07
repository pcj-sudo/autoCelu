#!/bin/bash
# FrozenLake — GRPO with small batch (group_size=8)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

python train.py --config-name _3_frozen_lake \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake_GRPO_M8 \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.adv_estimator=grpo \
    es_manager.train.group_size=8 \
    trainer.total_training_steps=200 \
    trainer.project_name=evpo_smallbatch
