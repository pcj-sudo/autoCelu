#!/bin/bash
# WebShop — StarPO-S (default GAE config)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

python train.py --config-name _6_webshop \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=webshop_StarPO_S \
    trainer.nnodes=1 \
    micro_batch_size_per_gpu=1 \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.max_model_len=6196 \
    actor_rollout_ref.rollout.max_num_batched_tokens=6196 \
    actor_rollout_ref.rollout.response_length=1024 \
    trainer.total_training_steps=100 \
    trainer.project_name=evpo_main
