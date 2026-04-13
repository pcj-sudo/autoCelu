set -ex

export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

# ============================================================
# 分析实验（第二轮）：降低难度，验证不同 FrozenLake 参数下 baseline vs Celu-tokenmean
# project: ragen_nex_3b_frozen_lake_analyze2
#
# 配置 A: size=5, p=0.9 (稍大地图，洞比例不变)
# 配置 B: size=4, p=0.8 (原始大小，洞更多一点)
#
# A-1 baseline 已在上一次跑完，本次跑 A-2, B-1, B-2
# ============================================================

PROJECT="ragen_nex_3b_frozen_lake_analyze2"
WANDB_DIR="/gpfs/users/panchengjun/RAGEN2/wandb"
LOG="/gpfs/users/panchengjun/frozen_lake_analyze2_runs.txt"

echo "===== Run mapping log =====" > ${LOG}
echo "Start time: $(date)" >> ${LOG}
echo "" >> ${LOG}

# 记录 wandb run 开始前的最新目录，用于找到新创建的 run
latest_before() {
    ls -td ${WANDB_DIR}/offline-run-* 2>/dev/null | head -1
}

# --- A-2: Celu-tokenmean 5x5 p=0.9 ---
BEFORE=$(latest_before)
echo "========== [A-2] Celu-tokenmean: 5x5 p=0.9 =========="
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-5x5p09-Celu-tokenmean \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_mean_type=token_mean \
    +custom_envs.CoordFrozenLake.env_config.size=5 \
    trainer.project_name=${PROJECT}
AFTER=$(latest_before)
if [ "$BEFORE" != "$AFTER" ]; then
    echo "[A-2] frozen_lake-3b-5x5p09-Celu-tokenmean -> $(basename $AFTER)" >> ${LOG}
fi

# --- B-1: baseline 4x4 p=0.8 ---
BEFORE=$(latest_before)
echo "========== [B-1] baseline: 4x4 p=0.8 =========="
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-4x4p08-baseline \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    +custom_envs.CoordFrozenLake.env_config.p=0.8 \
    trainer.project_name=${PROJECT}
AFTER=$(latest_before)
if [ "$BEFORE" != "$AFTER" ]; then
    echo "[B-1] frozen_lake-3b-4x4p08-baseline -> $(basename $AFTER)" >> ${LOG}
fi

# --- B-2: Celu-tokenmean 4x4 p=0.8 ---
BEFORE=$(latest_before)
echo "========== [B-2] Celu-tokenmean: 4x4 p=0.8 =========="
python train.py --config-name _3_frozen_lake system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    trainer.experiment_name=frozen_lake-3b-4x4p08-Celu-tokenmean \
    trainer.rollout_data_dir="results/rollout_logs" \
    model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-3B-Instruct" \
    actor_rollout_ref.rollout.rollout_filter_ratio=1 \
    algorithm.zero_values_on_negative_vf_explained_var=true \
    algorithm.zero_values_mean_type=token_mean \
    +custom_envs.CoordFrozenLake.env_config.p=0.8 \
    trainer.project_name=${PROJECT}
AFTER=$(latest_before)
if [ "$BEFORE" != "$AFTER" ]; then
    echo "[B-2] frozen_lake-3b-4x4p08-Celu-tokenmean -> $(basename $AFTER)" >> ${LOG}
fi

echo "" >> ${LOG}
echo "End time: $(date)" >> ${LOG}
echo "========== All 3 remaining experiments finished =========="
echo "Run mapping saved to ${LOG}"
cat ${LOG}
