set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
# export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"

# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-3b-baseline \
#     micro_batch_size_per_gpu=2 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# #纯CELU
python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=webshop-Celu-tokenmean-longerctx-stable \
    micro_batch_size_per_gpu=1 \
    trainer.rollout_data_dir="results/rollout_logs" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_mean_type=token_mean \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.max_model_len=6196 \
    actor_rollout_ref.rollout.max_num_batched_tokens=6196 \
    actor_rollout_ref.rollout.response_length=1024 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    critic.optim.lr=5e-6 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.grad_clip=0.5 \
    actor_rollout_ref.actor.optim.clip_grad=0.5 \
    critic.optim.clip_grad=0.5 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    actor_rollout_ref.actor.entropy_coeff=0.005 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-3b-baseline \
#     micro_batch_size_per_gpu=2 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# # #纯CELU
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-Celu \
#     micro_batch_size_per_gpu=2 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-3b-baseline \
#     micro_batch_size_per_gpu=2 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# # #纯CELU
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-Celu \
#     micro_batch_size_per_gpu=2 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-baseline-actoerlora32-lr0.000004 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-Celu-actoerlora32-lr0.000004 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-baseline-actoerlora32-lr0.000004 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-Celu-actoerlora32-lr0.000004 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-baseline-actoerlora32-lr0.000004 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=webshop-Celu-actoerlora32-lr0.000004 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     micro_batch_size_per_gpu=2 \
#     actor_rollout_ref.model.lora_rank=32 \
#     actor_rollout_ref.rollout.load_format=safetensors \
#     actor_rollout_ref.rollout.free_cache_engine=False \
#     actor_rollout_ref.rollout.enforce_eager=False \
#     actor_rollout_ref.actor.optim.lr=0.000004 \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     trainer.project_name='ragen_nex_3b_webshop_filter_ratio1'