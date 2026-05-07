#!/bin/bash
# Sokoban — Pretrain critic then joint training
# Phase 1: 200 steps critic-only (actor lr=0)
# Phase 2: 500 steps joint training with pretrained critic
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

PHASE1_PROJECT="evpo_critic_warmup"
PHASE1_EXP="sokoban_critic_warmup_phase1"
PHASE2_PROJECT="evpo_critic_warmup"
PHASE2_EXP="sokoban_critic_warmup_phase2"

PHASE1_CKPT_DIR="checkpoints/${PHASE1_PROJECT}/${PHASE1_EXP}"
PHASE2_CKPT_DIR="checkpoints/${PHASE2_PROJECT}/${PHASE2_EXP}"

echo "========== Phase 1: Train critic only (200 steps) =========="
python train.py --config-name _2_sokoban \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=${PHASE1_EXP} \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.actor.optim.lr=0 \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_mean_type=token_mean \
    trainer.total_training_steps=200 \
    trainer.save_freq=200 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.max_critic_ckpt_to_keep=1 \
    trainer.resume_mode=disable \
    trainer.project_name=${PHASE1_PROJECT}

echo "========== Preparing Phase 2 checkpoint =========="
PHASE1_LAST_CKPT="${PHASE1_CKPT_DIR}/global_step_200"
PHASE2_INIT_CKPT="${PHASE2_CKPT_DIR}/global_step_0"
mkdir -p "${PHASE2_CKPT_DIR}"
rm -rf "${PHASE2_INIT_CKPT}"
mkdir -p "${PHASE2_INIT_CKPT}"
ln -s "$(realpath ${PHASE1_LAST_CKPT}/actor)" "${PHASE2_INIT_CKPT}/actor"
ln -s "$(realpath ${PHASE1_LAST_CKPT}/critic)" "${PHASE2_INIT_CKPT}/critic"
echo "0" > "${PHASE2_CKPT_DIR}/latest_checkpointed_iteration.txt"

echo "========== Phase 2: Joint training (500 steps, pretrained critic) =========="
python train.py --config-name _2_sokoban \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=${PHASE2_EXP} \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    critic.optim.lr=0.00001 \
    "actor_rollout_ref.actor.checkpoint.load_contents=[model]" \
    trainer.total_training_steps=400 \
    trainer.save_freq=-1 \
    trainer.resume_mode=auto \
    trainer.project_name=${PHASE2_PROJECT}
