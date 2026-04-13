set -e

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

PROJECT_NAME='ragen_nex_3b_sokoban_env_analysis'
WANDB_BASE_DIR="/gpfs/users/panchengjun/RAGEN2/wandb_runs/${PROJECT_NAME}"
mkdir -p "$WANDB_BASE_DIR"

EXP_NAME="sokoban-baseline-6x6_2box-400steps"
export WANDB_DIR="${WANDB_BASE_DIR}/${EXP_NAME}"
export WANDB_RUN_ID="${EXP_NAME}"
mkdir -p "$WANDB_DIR"

python train.py --config-name _2_sokoban \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" \
    trainer.n_gpus_per_node=8 \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    micro_batch_size_per_gpu=2 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.actor.optim.lr=0.000004 \
    trainer.total_training_steps=400 \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXP_NAME" \
    custom_envs.CoordSokoban.env_config.dim_x=6 \
    custom_envs.CoordSokoban.env_config.dim_y=6 \
    custom_envs.CoordSokoban.env_config.num_boxes=2 \
    custom_envs.CoordSokoban.env_config.max_steps=100
