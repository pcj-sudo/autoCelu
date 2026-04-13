export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"
# export WANDB_MODE=offline

cleanup_ray() {
    echo "[$(date)] Cleaning up Ray residuals..."
    pkill -9 -f ray 2>/dev/null || true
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
        trainer.rollout_data_dir="results/rollout_logs" \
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
        trainer.rollout_data_dir="results/rollout_logs" \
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
        trainer.rollout_data_dir="results/rollout_logs" \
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

ROUND=0
while true; do
    ROUND=$((ROUND + 1))
    echo ""
    echo "############################################################"
    echo "# ROUND $ROUND - $(date)"
    echo "############################################################"

    cleanup_ray

    echo "[$(date)] Running Config 0 (PPO-Baseline)..."
    if run_config_0; then
        echo "[$(date)] Config 0 finished successfully."
    else
        echo "[$(date)] Config 0 crashed (exit=$?). Will cleanup and retry next round."
    fi

    cleanup_ray

    echo "[$(date)] Running Config 1 (BP-Celu)..."
    if run_config_1; then
        echo "[$(date)] Config 1 finished successfully."
    else
        echo "[$(date)] Config 1 crashed (exit=$?). Will cleanup and retry next round."
    fi

    cleanup_ray

    echo "[$(date)] Running Config 2 (BP-Standard)..."
    if run_config_2; then
        echo "[$(date)] Config 2 finished successfully."
    else
        echo "[$(date)] Config 2 crashed (exit=$?). Will cleanup and retry next round."
    fi

    echo "[$(date)] Round $ROUND complete. Starting next round in 10s..."
    sleep 10
done
