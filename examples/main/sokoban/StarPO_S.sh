#!/bin/bash
# Sokoban — StarPO-S (default GAE config)
set -e
export WANDB_API_KEY="${WANDB_API_KEY:-your_wandb_api_key_here}"
export WANDB_MODE="${WANDB_MODE:-offline}"

MKL_SERVICE_FORCE_INTEL=1 python train.py --config-name _2_sokoban \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" trainer.n_gpus_per_node=8 \
    algorithm.adv_estimator=gae \
    trainer.nnodes=1 \
    trainer.experiment_name=sokoban_StarPO_S \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    trainer.total_training_steps=400 \
    trainer.project_name=evpo_sokoban
