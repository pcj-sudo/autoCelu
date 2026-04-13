set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
WANDB_DIR="${WANDB_DIR:-/gpfs/users/panchengjun/RAGEN2/tracesS/evpo_bayes}"
mkdir -p "${WANDB_DIR}"
export WANDB_DIR
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"

# # ev-ppo
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-Celu-bayes \
    trainer.rollout_data_dir="results/rollout_logs" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.ev_loo_return_value_blend=true \
    algorithm.zero_values_exclude_self_from_mean=true \
    algorithm.zero_values_mean_type=token_mean \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'