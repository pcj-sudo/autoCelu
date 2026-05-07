#!/bin/bash
# WebShop — DAPO (GRPO + dynamic sampling + asymmetric clipping)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

python train.py --config-name _6_webshop \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=webshop_DAPO \
    micro_batch_size_per_gpu=1 \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    actor_rollout_ref.rollout.max_model_len=6196 \
    actor_rollout_ref.rollout.max_num_batched_tokens=6196 \
    actor_rollout_ref.rollout.response_length=1024 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    critic.optim.lr=5e-6 \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.use_kl_in_reward=False \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.max_num_gen_batches=5 \
    grpo_advantage_length_weight=False \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.grad_clip=0.5 \
    actor_rollout_ref.actor.optim.clip_grad=0.5 \
    critic.optim.clip_grad=0.5 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    trainer.total_training_steps=100 \
    trainer.project_name=evpo_main
