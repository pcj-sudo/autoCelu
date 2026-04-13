set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# 按需改掉下面路径；不存在则自动创建（wandb 会在其下生成 offline-run-*）
WANDB_DIR="${WANDB_DIR:-/gpfs/users/panchengjun/RAGEN2/tracesS/sokoban-DAPO}"
mkdir -p "${WANDB_DIR}"
export WANDB_DIR
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=sokoban-DAPO-strict-lora32 \
        micro_batch_size_per_gpu=2 \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
        actor_rollout_ref.model.lora_rank=32 \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.adv_estimator=grpo \
        algorithm.norm_adv_by_std_in_grpo=False \
        algorithm.use_kl_in_reward=False \
        algorithm.filter_groups.enable=True \
        algorithm.filter_groups.max_num_gen_batches=5 \
        grpo_advantage_length_weight=False \
        actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.optim.lr=0.000004 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        trainer.total_training_steps=400 \
        trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
