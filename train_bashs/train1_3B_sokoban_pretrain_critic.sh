set -ex

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline
WANDB_DIR="${WANDB_DIR:-/gpfs/users/panchengjun/RAGEN2/tracesS/sokoban_Celu_tokenmean_pretrain_critic}"
mkdir -p "${WANDB_DIR}"
export WANDB_DIR
# ============================================================
# 实验：成熟 critic 是否能帮助更好地训练 actor（sokoban 版本）
# Phase 1: 前 200 步只训练 critic（actor lr=0 冻结）
# Phase 2: 后 500 步 actor + critic 一起正常训练，使用 Phase1 训好的 critic
# 两阶段的 wandb 记录分开（不同 experiment_name，step 都从 0 开始）
# ============================================================

PHASE1_PROJECT="ragen_nex_3b_sokoban_filter_ratio1"
PHASE1_EXP="sokoban-3b-pretrain-critic-celu-tokenmean-200steps"
PHASE2_PROJECT="ragen_nex_3b_sokoban_filter_ratio1"
PHASE2_EXP="sokoban-3b-pretrainedcritic-bothtrain-500steps"

PHASE1_CKPT_DIR="checkpoints/${PHASE1_PROJECT}/${PHASE1_EXP}"
PHASE2_CKPT_DIR="checkpoints/${PHASE2_PROJECT}/${PHASE2_EXP}"

# ==================== Phase 1 ====================
echo "========== Phase 1: Train critic only (200 steps, actor frozen) =========="
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=${PHASE1_EXP} \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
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

echo "========== Phase 1 complete =========="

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
