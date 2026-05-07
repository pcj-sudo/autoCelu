#!/bin/bash
# Sokoban — EVPO with threshold=1 (always use batch mean)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

python train.py --config-name _2_sokoban \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban_batchmean_mode \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_vf_explained_var_threshold=1 \
    algorithm.zero_values_mean_type=token_mean \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    trainer.total_training_steps=400 \
    trainer.project_name=evpo_batchmean_mode
