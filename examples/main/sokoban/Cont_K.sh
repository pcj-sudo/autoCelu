#!/bin/bash
# Sokoban — Cont. K (continuous Kalman gain estimate)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

MKL_SERVICE_FORCE_INTEL=1 python train.py --config-name _2_sokoban \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban_Cont_K \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    algorithm.ev_loo_return_value_blend=true \
    algorithm.zero_values_exclude_self_from_mean=true \
    algorithm.zero_values_mean_type=token_mean \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    trainer.total_training_steps=400 \
    trainer.project_name=evpo_sokoban
