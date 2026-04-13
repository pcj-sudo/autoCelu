set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"
#frozen lake
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-baseline-noise0.5 \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    algorithm.add_noise_to_values_for_actor=true \
    algorithm.value_noise_std=0.5 \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-baseline-noise1 \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    algorithm.add_noise_to_values_for_actor=true \
    algorithm.value_noise_std=1 \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-baseline-noise10 \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    algorithm.add_noise_to_values_for_actor=true \
    algorithm.value_noise_std=10 \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-baseline-noise100 \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    algorithm.add_noise_to_values_for_actor=true \
    algorithm.value_noise_std=100 \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-baseline-noise1000 \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    algorithm.add_noise_to_values_for_actor=true \
    algorithm.value_noise_std=1000 \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=frozen_lake-3b-baseline \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'