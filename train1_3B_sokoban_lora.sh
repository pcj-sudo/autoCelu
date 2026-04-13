set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
# export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"


##################sokoban
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-baseline-actoerlora32-lr0.00001 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     actor_rollout_ref.model.lora_rank=32 \
#     trainer.save_freq=50 \
#     trainer.max_actor_ckpt_to_keep=3 \
#     trainer.max_critic_ckpt_to_keep=3 \
#     actor_rollout_ref.actor.optim.lr=0.00001 \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-baseline-lr0.0000005 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     actor_rollout_ref.actor.optim.lr=0.0000005 \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-Celu-lr0.0000005 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     actor_rollout_ref.actor.optim.lr=0.0000005 \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-grpo-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     algorithm.adv_estimator=grpo \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-Celu-tokenmean-actoerlora32-lr0.000004-500steps \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_mean_type=token_mean \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    trainer.total_training_steps=500 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-Celu-actoerlora32-lr0.000004-500steps \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    zero_values_mean_type="group_mean" \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    trainer.total_training_steps=500 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-3b-baseline-actoerlora32-lr0.000004-500steps \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    trainer.total_training_steps=500 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-Celu-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     trainer.total_training_steps=400 \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio0.25'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-baseline-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.total_training_steps=400 \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio0.25'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-grpo-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.total_training_steps=400 \
#     algorithm.adv_estimator=grpo \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio0.25'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-usebase-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.total_training_steps=400 \
#     $USE_BASE \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio0.25'
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-3b-grpo-usebase-400steps \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.total_training_steps=400 \
#     $USE_BASE \
#     algorithm.adv_estimator=grpo \
#     trainer.project_name='ragen_nex_3b_sokoban_filter_ratio0.25'