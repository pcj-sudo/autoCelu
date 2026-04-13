set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
# export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# wandb sync ./wandb/offline-run-20251129_032504-et7t51bj
USE_GRPO="algorithm.adv_estimator=grpo"
# USE_GRPO="algorithm.adv_estimator=grpo agent_proxy.reward_normalization.method=mean_std actor_rollout_ref.actor.use_kl_loss=True"
USE_PPO="algorithm.adv_estimator=gae" # by default.
USE_BASE="algorithm.kl_ctrl.kl_coef=0.001 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.rollout.rollout_filter_ratio=1"
#frozen lake
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-baseline-grpo \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.adv_estimator=grpo \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-baseline \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
# #只加var_softmax_weight
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=frozen_lake-3b-baseline-varweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
# #var_softmax_weight不直接筛选
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=frozen_lake-3b-baseline-var_softmax_weight-filter_ratio1 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_frozen_lake'
# #加CELU和var_softmax_weight和挑toekn
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=frozen_lake-Celu-0.5toekn-varweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.actor.selective_token_training=true \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     actor_rollout_ref.actor.selective_token_ratio=1 \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_frozen_lake'
# #纯CELU
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-Celu \
    trainer.rollout_data_dir="results/rollout_logs" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
# #动态CELU
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=frozen_lake-autoCelu \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=0.003 \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'
# #动态CELU+动态weighted var
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=frozen_lake-autoCelu-autoVarweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=0.003 \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_frozen_lake'
# #0.5weighted
# python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=frozen_lake-3b-baseline-var_softmax_weight-filter_ratio0.5 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=0.5 \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_frozen_lake'
#var_softmax_weight不直接筛选&CELU
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-Celu-var_softmax_weight \
    trainer.rollout_data_dir="results/rollout_logs" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.var_softmax_weight=true \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    trainer.project_name='ragen_nex_3b_frozen_lake_filter_ratio1'

##################sokoban
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-3b-baseline \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
#只加var_softmax_weight
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-3b-baseline-varweighted \
    trainer.rollout_data_dir="results/rollout_logs" \
    algorithm.var_softmax_weight=true \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
#var_softmax_weight不直接筛选
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-baseline-var_softmax_weight-filter_ratio1 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=1 \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_sokoban'
#加CELU和var_softmax_weight和挑toekn
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-Celu-0.5toekn-varweighted \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.actor.selective_token_training=true \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     actor_rollout_ref.actor.selective_token_ratio=1 \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_sokoban'
#纯CELU
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-Celu \
    trainer.rollout_data_dir="results/rollout_logs" \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
#动态CELU
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-autoCelu \
    trainer.rollout_data_dir="results/rollout_logs" \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.auto_zero_values_by_kl_clip=true \
    algorithm.auto_zero_values_threshold=0.003 \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
#CELU+动态weighted var
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-Celu-autoVarweighted \
    trainer.rollout_data_dir="results/rollout_logs" \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.var_softmax_weight=true \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
#动态CELU+动态weighted var
python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=sokoban-autoCelu-autoVarweighted \
    trainer.rollout_data_dir="results/rollout_logs" \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.auto_zero_values_by_kl_clip=true \
    algorithm.auto_zero_values_threshold=0.003 \
    algorithm.var_softmax_weight=true \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    trainer.project_name='ragen_nex_3b_sokoban_filter_ratio1'
#0.5weighted
# python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
#     trainer.experiment_name=sokoban-baseline-var_softmax_weight-filter_ratio0.5 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     actor_rollout_ref.rollout.rollout_filter_ratio=0.5 \
#     algorithm.var_softmax_weight=true \
#     model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
#     trainer.project_name='ragen_nex_3b_sokoban'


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
# python train.py --config-name _6_webshop system.CUDA_VISIBLE_DEVICES=\"0,1,2,3\" trainer.n_gpus_per_node=4 \
#     trainer.experiment_name=webshop-Celu-kl@0.05-entropy@0.02 \
#     trainer.rollout_data_dir="results/rollout_logs" \
#     algorithm.zero_values_on_negative_vf_explained_var=true \
#     algorithm.auto_zero_values_by_kl_clip=true \
#     algorithm.auto_zero_values_threshold=300000000 \
#     micro_batch_size_per_gpu=1 \
#     ppo_mini_batch_size=8 \
#     actor_rollout_ref.rollout.response_length=128 \
#     algorithm.kl_ctrl.kl_coef=0.05 \
#     actor_rollout_ref.actor.kl_loss_coef=0.05 \
#     actor_rollout_ref.actor.entropy_coeff=0.02 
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

# ===== 训练全部完成后，统一上传 wandb 离线日志 =====
# echo "所有训练完成，开始上传 wandb 离线日志..."
# for run_dir in ./wandb/offline-run-*; do
#     if [ -d "$run_dir" ]; then
#         echo "正在同步: $run_dir"
#         wandb sync "$run_dir" && echo "同步成功: $run_dir" || echo "同步失败: $run_dir (可稍后重试)"
#     fi
# done
# echo "wandb 日志上传完成！"