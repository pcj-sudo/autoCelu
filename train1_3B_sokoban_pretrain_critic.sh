set -ex

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

# ============================================================
# Phase 2: actor + critic 一起训练 500 步
# 使用 Phase1（200步只训 critic）产出的 checkpoint 初始化
# actor 只加载 model 权重（不加载 optimizer state，避免继承 lr=0）
# ============================================================

PHASE1_PROJECT="ragen_nex_3b_sokoban_filter_ratio1"
PHASE1_EXP="sokoban-3b-pretrain-critic-200steps"
PHASE2_PROJECT="ragen_nex_3b_sokoban_filter_ratio1"
PHASE2_EXP="sokoban-3b-pretrainedcritic-bothtrain-500steps"

PHASE1_CKPT_DIR="checkpoints/${PHASE1_PROJECT}/${PHASE1_EXP}"
PHASE2_CKPT_DIR="checkpoints/${PHASE2_PROJECT}/${PHASE2_EXP}"

# ==================== 准备 Phase 2 的 checkpoint ====================
echo "========== Preparing Phase 2 checkpoint =========="

PHASE1_LAST_CKPT="${PHASE1_CKPT_DIR}/global_step_200"
PHASE2_INIT_CKPT="${PHASE2_CKPT_DIR}/global_step_0"

mkdir -p "${PHASE2_CKPT_DIR}"
rm -rf "${PHASE2_INIT_CKPT}"
mkdir -p "${PHASE2_INIT_CKPT}"

ln -s "$(realpath ${PHASE1_LAST_CKPT}/actor)" "${PHASE2_INIT_CKPT}/actor"
ln -s "$(realpath ${PHASE1_LAST_CKPT}/critic)" "${PHASE2_INIT_CKPT}/critic"

echo "0" > "${PHASE2_CKPT_DIR}/latest_checkpointed_iteration.txt"

echo "Phase 2 init checkpoint prepared at: ${PHASE2_INIT_CKPT}"
echo "  actor -> $(readlink ${PHASE2_INIT_CKPT}/actor)"
echo "  critic -> $(readlink ${PHASE2_INIT_CKPT}/critic)"

# ==================== Phase 2 ====================
echo "========== Phase 2: Train both actor & critic (500 steps, pretrained critic) =========="
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=${PHASE2_EXP} \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    critic.optim.lr=0.00001 \
    'actor_rollout_ref.actor.checkpoint.load_contents=[model]' \
    trainer.total_training_steps=500 \
    trainer.save_freq=-1 \
    trainer.resume_mode=auto \
    trainer.project_name=${PHASE2_PROJECT}

echo "========== Phase 2 complete =========="
echo "========== Experiment finished =========="
