set -e

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

PROJECT_NAME='ragen_nex_3b_sokoban_env_analysis'
WANDB_BASE_DIR="/gpfs/users/panchengjun/RAGEN2/wandb_runs/${PROJECT_NAME}"
mkdir -p "$WANDB_BASE_DIR"

COMMON_ARGS=(
    --config-name _2_sokoban
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\"
    trainer.n_gpus_per_node=8
    trainer.rollout_data_dir="results/rollout_logs"
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct"
    actor_rollout_ref.rollout.rollout_filter_ratio=1
    micro_batch_size_per_gpu=2
    actor_rollout_ref.model.lora_rank=32
    actor_rollout_ref.rollout.load_format=safetensors
    actor_rollout_ref.rollout.free_cache_engine=False
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.actor.optim.lr=0.000004
    trainer.total_training_steps=400
    trainer.project_name="$PROJECT_NAME"
)

CELU_ARGS=(
    algorithm.zero_values_on_negative_vf_explained_var=true
    algorithm.zero_values_mean_type=token_mean
)

ENV_CONFIGS=(
    "5x5_1box  5  5  1  100"
    "7x7_1box  7  7  1  100"
)

run_experiment() {
    local exp_name="$1"
    shift
    export WANDB_DIR="${WANDB_BASE_DIR}/${exp_name}"
    export WANDB_RUN_ID="${exp_name}"
    mkdir -p "$WANDB_DIR"
    python train.py "${COMMON_ARGS[@]}" trainer.experiment_name="$exp_name" "$@"
}

for cfg in "${ENV_CONFIGS[@]}"; do
    read -r label dim_x dim_y num_boxes max_steps <<< "$cfg"

    ENV_OVERRIDE=(
        custom_envs.CoordSokoban.env_config.dim_x=$dim_x
        custom_envs.CoordSokoban.env_config.dim_y=$dim_y
        custom_envs.CoordSokoban.env_config.num_boxes=$num_boxes
        custom_envs.CoordSokoban.env_config.max_steps=$max_steps
    )

    run_experiment "sokoban-baseline-${label}-400steps" "${ENV_OVERRIDE[@]}"
    run_experiment "sokoban-Celu-tokenmean-${label}-400steps" "${CELU_ARGS[@]}" "${ENV_OVERRIDE[@]}"
done
