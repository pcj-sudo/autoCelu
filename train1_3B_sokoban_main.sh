set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"

# StarPO-S
USE_PPO="algorithm.adv_estimator=gae" # by default.
MKL_SERVICE_FORCE_INTEL=1 python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    $USE_PPO \
    trainer.nnodes=1 \
    trainer.experiment_name=sokoban-StarPO-S-400steps \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    trainer.total_training_steps=400 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
# #ppo
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-baseline-actoerlora32-lr0.000004-500steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     trainer.total_training_steps=500 \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
# #grpo
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-grpo-actoerlora32-lr0.000004-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     trainer.total_training_steps=500 \
#     algorithm.adv_estimator=grpo \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
# # ev-ppo
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-Celu-tokenmean-actoerlora32-lr0.000004-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.zero_values_mean_type=token_mean \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     trainer.total_training_steps=400 \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'