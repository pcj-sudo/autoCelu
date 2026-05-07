#!/bin/bash
# FrozenLake — Noise Injection Ablation (Figure 2d, Appendix D.1)
# PPO with i.i.d. Gaussian noise added to critic output: σ_δ ∈ {0.3, 1, 3, 10}
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

run_noise() {
    local SIGMA=$1
    echo "[$(date)] Running noise σ=${SIGMA}"
    python train.py --config-name _3_frozen_lake \
        system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
        trainer.experiment_name=frozen_lake_noise_sigma${SIGMA} \
        model_path="Qwen/Qwen2.5-3B-Instruct" \
        actor_rollout_ref.rollout.rollout_filter_ratio=1 \
        algorithm.add_noise_to_values_for_actor=true \
        algorithm.value_noise_std=${SIGMA} \
        trainer.project_name=evpo_noise_injection
}

run_noise 0
run_noise 0.3
run_noise 0.5
run_noise 1
run_noise 10
