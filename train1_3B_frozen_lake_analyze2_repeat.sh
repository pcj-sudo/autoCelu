set -ex

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

# ============================================================
# 重复实验：完整跑两轮 (round2, round3)，每轮 4 个实验
# project: ragen_nex_3b_frozen_lake_analyze2
#
# 配置 A: size=5, p=0.9
# 配置 B: size=4, p=0.8
# 方法: baseline / Celu-tokenmean
#
# round1 已跑完 (A-1, A-2, B-1, B-2)
# 本脚本跑 round2 + round3，共 8 个实验
# ============================================================

PROJECT="ragen_nex_3b_frozen_lake_analyze2"
WANDB_DIR="/gpfs/users/panchengjun/RAGEN2/wandb"
LOG="/gpfs/users/panchengjun/frozen_lake_analyze2_repeat_runs.txt"

echo "===== Repeat Run mapping log =====" > ${LOG}
echo "Start time: $(date)" >> ${LOG}
echo "" >> ${LOG}

latest_before() {
    ls -td ${WANDB_DIR}/offline-run-* 2>/dev/null | head -1
}

log_run() {
    local label=$1
    local after=$(latest_before)
    if [ "$BEFORE" != "$after" ]; then
        echo "$label -> $(basename $after)" >> ${LOG}
        echo "$label -> $(basename $after)"
    fi
}

for ROUND in 2 3; do
    echo "" >> ${LOG}
    echo "===== Round ${ROUND} start: $(date) =====" >> ${LOG}

    # --- A-1: baseline 5x5 p=0.9 ---
    BEFORE=$(latest_before)
    echo "========== [Round${ROUND}][A-1] baseline: 5x5 p=0.9 =========="
    python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=frozen_lake-3b-5x5p09-baseline-r${ROUND} \
        trainer.rollout_data_dir="results/rollout_logs" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        +custom_envs.CoordFrozenLake.env_config.size=5 \
        trainer.project_name=${PROJECT}
    log_run "[Round${ROUND}][A-1] frozen_lake-3b-5x5p09-baseline-r${ROUND}"

    # --- A-2: Celu-tokenmean 5x5 p=0.9 ---
    BEFORE=$(latest_before)
    echo "========== [Round${ROUND}][A-2] Celu-tokenmean: 5x5 p=0.9 =========="
    python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=frozen_lake-3b-5x5p09-Celu-tokenmean-r${ROUND} \
        trainer.rollout_data_dir="results/rollout_logs" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.zero_values_on_negative_vf_explained_var=true \
        algorithm.zero_values_mean_type=token_mean \
        +custom_envs.CoordFrozenLake.env_config.size=5 \
        trainer.project_name=${PROJECT}
    log_run "[Round${ROUND}][A-2] frozen_lake-3b-5x5p09-Celu-tokenmean-r${ROUND}"

    # --- B-1: baseline 4x4 p=0.8 ---
    BEFORE=$(latest_before)
    echo "========== [Round${ROUND}][B-1] baseline: 4x4 p=0.8 =========="
    python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=frozen_lake-3b-4x4p08-baseline-r${ROUND} \
        trainer.rollout_data_dir="results/rollout_logs" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        +custom_envs.CoordFrozenLake.env_config.p=0.8 \
        trainer.project_name=${PROJECT}
    log_run "[Round${ROUND}][B-1] frozen_lake-3b-4x4p08-baseline-r${ROUND}"

    # --- B-2: Celu-tokenmean 4x4 p=0.8 ---
    BEFORE=$(latest_before)
    echo "========== [Round${ROUND}][B-2] Celu-tokenmean: 4x4 p=0.8 =========="
    python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=frozen_lake-3b-4x4p08-Celu-tokenmean-r${ROUND} \
        trainer.rollout_data_dir="results/rollout_logs" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.zero_values_on_negative_vf_explained_var=true \
        algorithm.zero_values_mean_type=token_mean \
        +custom_envs.CoordFrozenLake.env_config.p=0.8 \
        trainer.project_name=${PROJECT}
    log_run "[Round${ROUND}][B-2] frozen_lake-3b-4x4p08-Celu-tokenmean-r${ROUND}"

    echo "===== Round ${ROUND} end: $(date) =====" >> ${LOG}
done

echo "" >> ${LOG}
echo "End time: $(date)" >> ${LOG}
echo "========== All 8 repeat experiments finished =========="
echo "Run mapping saved to ${LOG}"
cat ${LOG}
