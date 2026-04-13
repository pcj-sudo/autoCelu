set -e

# Section 1: Base Experiments
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline  # 离线模式，避免连接 wandb 服务器
# 固定离线目录；映射文件与离线 run 同目录，只改 WANDB_DIR 即可
export WANDB_DIR="/gpfs/users/panchengjun/RAGEN2/wandb2"
RUN_MAP="${WANDB_DIR}/sokoban_analyze_threshold_runs.txt"

mkdir -p "${WANDB_DIR}"

latest_offline_run() {
    ls -td "${WANDB_DIR}/offline-run-"* 2>/dev/null | head -1
}

log_new_run() {
    # 用法: BEFORE=$(latest_offline_run); ... python ...; log_new_run "标签说明"
    local label=$1
    local after
    after=$(latest_offline_run)
    if [ -n "$after" ] && [ "$BEFORE" != "$after" ]; then
        echo "$(date -Iseconds)  ${label}  ->  $(basename "$after")" | tee -a "${RUN_MAP}"
    else
        echo "$(date -Iseconds)  WARN: 未检测到新的 offline-run 目录，请检查 WANDB_DIR=${WANDB_DIR}" | tee -a "${RUN_MAP}"
    fi
}

# 参数: ROUND THRESHOLD TAG(用于 experiment_name，如 Celu0.1 / Celu-0.2)
run_sokoban_threshold() {
    local ROUND=$1
    local TH=$2
    local TAG=$3
shui    echo "$(date -Iseconds)  BEGIN  r${ROUND} th=${TH}  ${TAG}  (offline-run id 在本条 train.py 结束后写入)" | tee -a "${RUN_MAP}"
    BEFORE=$(latest_offline_run)
    python train.py --config-name _2_sokoban system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=sokoban-${TAG}-tokenmean-actoerlora32-lr0.000004-400steps-r${ROUND} \
        trainer.rollout_data_dir="results/rollout_logs" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        micro_batch_size_per_gpu=2 \
        actor_rollout_ref.model.lora_rank=32 \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.enforce_eager=False \
        algorithm.zero_values_on_negative_vf_explained_var=true \
        algorithm.zero_values_vf_explained_var_threshold="${TH}" \
        algorithm.zero_values_mean_type=token_mean \
        actor_rollout_ref.actor.optim.lr=0.000004 \
        trainer.total_training_steps=400 \
        trainer.project_name='threshold_analyze'
    log_new_run "r${ROUND} threshold=${TH}  sokoban-${TAG}-tokenmean-r${ROUND}"
}

echo "===== sokoban threshold analyze | WANDB_DIR=${WANDB_DIR} =====" | tee "${RUN_MAP}"
echo "Start: $(date -Iseconds)" | tee -a "${RUN_MAP}"
echo "上传示例: wandb sync ${WANDB_DIR}/offline-run-<时间戳>-<run_id>" | tee -a "${RUN_MAP}"
echo "" | tee -a "${RUN_MAP}"
# 可选覆盖：algorithm.zero_values_vf_explained_var_threshold（默认 0.0 等价于原先 vf_explained_var < 0）

for ROUND in 1 2; do
    echo "" | tee -a "${RUN_MAP}"
    echo "========== Round ${ROUND} / 2 ==========" | tee -a "${RUN_MAP}"
    run_sokoban_threshold "${ROUND}" 0.1 "Celu0.1"
    run_sokoban_threshold "${ROUND}" -0.1 "Celu-0.1"
    run_sokoban_threshold "${ROUND}" 0.2 "Celu0.2"
    run_sokoban_threshold "${ROUND}" -0.2 "Celu-0.2"
done

echo "" >> "${RUN_MAP}"
echo "End: $(date -Iseconds)" >> "${RUN_MAP}"
echo "Run mapping saved to ${RUN_MAP}"
