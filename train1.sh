set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
# export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"


# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-Celu-nonclip \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.actor.selective_token_training=true \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     actor_rollout_ref.actor.selective_token_ratio=1 \
#     critic.cliprange_value=1e6 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     agent_proxy.reward_normalization.method="mean_std"
#先测下reward正则化基础效果
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-Celu-nonclip \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     agent_proxy.reward_normalization.method="mean_std"
#加CeLU
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-Celu-stdR \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     agent_proxy.reward_normalization.method="mean_std"
#去掉critic clip
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=frozen_lake-Celu-nonclip \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     critic.cliprange_value=1e6 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     agent_proxy.reward_normalization.method="mean_std"
#筛选token
#sokoban
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-Celu-0.5toekn \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.actor.selective_token_training=true \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     actor_rollout_ref.actor.selective_token_ratio=1 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     agent_proxy.reward_normalization.method="mean_std"

#sokoban
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#只加var_softmax_weight
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-varweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     algorithm.var_softmax_weight=true \
#var_softmax_weight不直接筛选
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-filter_ratio0.25 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     actor_rollout_ref.rollout.rollout_filter_ratio=0.25 \
#     algorithm.var_softmax_weight=true \
#加CELU和var_softmax_weight和挑toekn
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-Celu-0.5toekn-varweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.actor.selective_token_training=true \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     actor_rollout_ref.actor.selective_token_ratio=1 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     algorithm.var_softmax_weight=true \
#纯CELU
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-Celu \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#动态CELU
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-autoCelu \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=0.003 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#动态CELU+动态weighted var
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-autoCelu-autoVarweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=0.003 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     algorithm.var_softmax_weight=true \
#0.5weighted
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=sokoban-varweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \
#     algorithm.var_softmax_weight=true \

#frozen lake
#动态CELU
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=frozen_lake-autoCelu \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=0.003 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.max_model_len=2048 \
#     actor_rollout_ref.rollout.response_length=128 \

#新任务！
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=webshop-autoCelu-minirl \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=0.003 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.response_length=128 \
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=webshop-kl@0.001 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.response_length=128 \
#     algorithm.kl_ctrl.kl_coef=0.001 \
#     actor_rollout_ref.actor.kl_loss_coef=0.001
python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
    trainer.experiment_name=webshop-Celu-kl@0.05-entropy@0.02 \
    trainer.rollout_data_dir="results/rollout_logs" \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.auto_zero_values_by_kl_clip=true \
    algorithm.auto_zero_values_threshold=300000000 \
    micro_batch_size_per_gpu=1 \
    ppo_mini_batch_size=8 \
    actor_rollout_ref.rollout.response_length=128 \
    algorithm.kl_ctrl.kl_coef=0.05 \
    actor_rollout_ref.actor.kl_loss_coef=0.05 \
    actor_rollout_ref.actor.entropy_coeff=0.02 
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=webshop \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.response_length=128 \
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=webshop-autoCelu-filter@1-pass@4-minirl \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=0.003 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.response_length=128 \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     algorithm.enable_group_adv_discount=true \
#     algorithm.group_adv_discount_k=4 \