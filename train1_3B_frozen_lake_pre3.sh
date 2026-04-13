set -e

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

PROJECT_NAME='ragen_nex_3b_frozen_lake_filter_ratio1'
WANDB_BASE_DIR="/gpfs/users/panchengjun/RAGEN2/wandb_runs/${PROJECT_NAME}"
mkdir -p "$WANDB_BASE_DIR"

COMMON_ARGS=(
    --config-name _3_frozen_lake
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\"
    trainer.n_gpus_per_node=8
    trainer.rollout_data_dir="results/rollout_logs"
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct"
    actor_rollout_ref.rollout.rollout_filter_ratio=1
    algorithm.add_noise_to_values_for_actor=true
    trainer.project_name="$PROJECT_NAME"
)

RUN_SUFFIX="${RUN_SUFFIX:-}"

run_experiment() {
    local base_name="$1"
    shift
    local exp_name="${base_name}${RUN_SUFFIX}"
    local exp_dir="${WANDB_BASE_DIR}/${exp_name}"
    export WANDB_DIR="$exp_dir"
    export WANDB_RUN_ID="${exp_name}"
    mkdir -p "$exp_dir"
    echo "========== Starting: ${exp_name} =========="
    python train.py "${COMMON_ARGS[@]}" trainer.experiment_name="$exp_name" "$@"
    echo "========== Finished: ${exp_name} =========="
}

run_experiment "frozen_lake-3b-noise0.25" algorithm.value_noise_std=0.25
run_experiment "frozen_lake-3b-noise0.5"  algorithm.value_noise_std=0.5

echo "========== All experiments finished =========="
