#!/bin/bash
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
export WANDB_MODE=offline

# 本脚本一轮实验的轨迹/日志统一落盘，便于查找（GPFS 路径，Pod 内也可见）
TRACE_ROOT="/gpfs/users/panchengjun/RAGEN2/traces/math_filter1_3configs"
TRACE_SESSION="${TRACE_ROOT}/session_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$TRACE_SESSION"
export WANDB_DIR="${TRACE_SESSION}/wandb"
echo "[$(date)] TRACE_SESSION=$TRACE_SESSION"
echo "$TRACE_SESSION" > "${TRACE_SESSION}/WHERE_AM_I.txt"

TRAJ_C3="${TRACE_SESSION}/c3_DAPO_strict/rollout_logs"
TRAJ_C0="${TRACE_SESSION}/c0_PPO_baseline/rollout_logs"
TRAJ_C1="${TRACE_SESSION}/c1_BP_Celu/rollout_logs"
TRAJ_C2="${TRACE_SESSION}/c2_BP_standard/rollout_logs"
mkdir -p "$TRAJ_C3" "$TRAJ_C0" "$TRAJ_C1" "$TRAJ_C2"

LOG_C3="${TRACE_SESSION}/c3_DAPO_strict/local_logs"
LOG_C0="${TRACE_SESSION}/c0_PPO_baseline/local_logs"
LOG_C1="${TRACE_SESSION}/c1_BP_Celu/local_logs"
LOG_C2="${TRACE_SESSION}/c2_BP_standard/local_logs"
mkdir -p "$LOG_C3" "$LOG_C0" "$LOG_C1" "$LOG_C2"
ln -sfn "$TRACE_SESSION" "${TRACE_ROOT}/latest_session"

MY_PID=$$

cleanup_ray() {
    echo "[$(date)] Cleaning up Ray residuals..."
    for pid in $(pgrep -f "ray::" 2>/dev/null); do
        [ "$pid" != "$MY_PID" ] && kill -9 "$pid" 2>/dev/null
    done
    pkill -9 -f gcs_server 2>/dev/null || true
    pkill -9 -f raylet 2>/dev/null || true
    sleep 5
    rm -rf /tmp/ray /root/tmp/ray 2>/dev/null || true
    echo "[$(date)] Cleanup done."
}

run_config_0() {
    echo "=========================================="
    echo "[$(date)] Starting Config 0: PPO-Baseline"
    echo "=========================================="
    python train.py --config-name _8_math system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=math-PPO-baseline-lora32-7B \
        micro_batch_size_per_gpu=4 \
        trainer.rollout_data_dir="${TRAJ_C0}" \
        trainer.local_log_dir="${LOG_C0}" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-7B-Instruct" \
        actor_rollout_ref.model.lora_rank=32 \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.use_kl_in_reward=False \
        actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.kl_loss_coef=0.0 \
        actor_rollout_ref.actor.entropy_coeff=1e-4 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.optim.lr=2e-6 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.2 \
        agent_proxy.max_turn=1 \
        trainer.total_training_steps=200 \
        trainer.test_freq=5 \
        trainer.project_name='ragen_nex_7b_math_grpo_BP_filter1'
}

run_config_1() {
    echo "=========================================="
    echo "[$(date)] Starting Config 1: BP-Celu"
    echo "=========================================="
    python train.py --config-name _8_math system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=math-BP-lora32-7B-Celu \
        micro_batch_size_per_gpu=4 \
        trainer.rollout_data_dir="${TRAJ_C1}" \
        trainer.local_log_dir="${LOG_C1}" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-7B-Instruct" \
        actor_rollout_ref.model.lora_rank=32 \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.zero_values_on_negative_vf_explained_var=true \
        algorithm.zero_values_mean_type=token_mean \
        algorithm.use_kl_in_reward=False \
        grpo_advantage_length_weight=True \
        actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.kl_loss_coef=0.0 \
        actor_rollout_ref.actor.entropy_coeff=1e-4 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.optim.lr=2e-6 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.2 \
        agent_proxy.max_turn=1 \
        trainer.total_training_steps=200 \
        trainer.test_freq=5 \
        trainer.project_name='ragen_nex_7b_math_grpo_BP_filter1'
}

run_config_2() {
    echo "=========================================="
    echo "[$(date)] Starting Config 2: BP-Standard"
    echo "=========================================="
    python train.py --config-name _8_math system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=math-BP-lora32-7B \
        micro_batch_size_per_gpu=4 \
        trainer.rollout_data_dir="${TRAJ_C2}" \
        trainer.local_log_dir="${LOG_C2}" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-7B-Instruct" \
        actor_rollout_ref.model.lora_rank=32 \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.adv_estimator=grpo \
        algorithm.use_kl_in_reward=False \
        grpo_advantage_length_weight=True \
        actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.kl_loss_coef=0.0 \
        actor_rollout_ref.actor.entropy_coeff=1e-4 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.optim.lr=2e-6 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.2 \
        agent_proxy.max_turn=1 \
        trainer.total_training_steps=200 \
        trainer.test_freq=5 \
        trainer.project_name='ragen_nex_7b_math_grpo_BP_filter1'
}

run_config_3() {
    echo "=========================================="
    echo "[$(date)] Starting Config 3: DAPO-Strict"
    echo "=========================================="
    python train.py --config-name _8_math system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=math-DAPO-strict-lora32-7B \
        micro_batch_size_per_gpu=4 \
        trainer.rollout_data_dir="${TRAJ_C3}" \
        trainer.local_log_dir="${LOG_C3}" \
        model_path="/gpfs/models/huggingface.co/Qwen/Qwen2.5-7B-Instruct" \
        actor_rollout_ref.model.lora_rank=32 \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.adv_estimator=grpo \
        algorithm.norm_adv_by_std_in_grpo=False \
        algorithm.use_kl_in_reward=False \
        algorithm.filter_groups.enable=True \
        algorithm.filter_groups.max_num_gen_batches=5 \
        grpo_advantage_length_weight=False \
        actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.kl_loss_coef=0.0 \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.optim.lr=2e-6 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        agent_proxy.max_turn=1 \
        trainer.total_training_steps=200 \
        trainer.test_freq=5 \
        trainer.project_name='ragen_nex_7b_math_grpo_BP_filter1'
}

echo "############################################################"
echo "# Single Round - 4 Configs - $(date)"
echo "############################################################"

cleanup_ray

echo "[$(date)] Running Config 3 (DAPO-Strict) first..."
if run_config_3; then
    echo "[$(date)] Config 3 finished successfully."
else
    echo "[$(date)] Config 3 crashed (exit=$?)."
fi

cleanup_ray

echo "[$(date)] Running Config 0 (PPO-Baseline)..."
if run_config_0; then
    echo "[$(date)] Config 0 finished successfully."
else
    echo "[$(date)] Config 0 crashed (exit=$?)."
fi

cleanup_ray

echo "[$(date)] Running Config 1 (BP-Celu)..."
if run_config_1; then
    echo "[$(date)] Config 1 finished successfully."
else
    echo "[$(date)] Config 1 crashed (exit=$?)."
fi

cleanup_ray

echo "[$(date)] Running Config 2 (BP-Standard)..."
if run_config_2; then
    echo "[$(date)] Config 2 finished successfully."
else
    echo "[$(date)] Config 2 crashed (exit=$?)."
fi

echo "[$(date)] All 4 configs complete."
echo "[$(date)] Rollout traces & W&B offline: TRACE_SESSION=$TRACE_SESSION"
echo "  c3 DAPO:  ${TRAJ_C3}"
echo "  c0 PPO:   ${TRAJ_C0}"
echo "  c1 Celu:  ${TRAJ_C1}"
echo "  c2 BP:    ${TRAJ_C2}"
echo "  wandb:    ${WANDB_DIR}"
