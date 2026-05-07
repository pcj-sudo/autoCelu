# EVPO: Explained Variance Policy Optimization

Official implementation for the paper:

**[Explained Variance Policy Optimization for Adaptive Critic Utilization in LLM Post-Training](https://arxiv.org/abs/2604.19485)**

Chengjun Pan, Shichun Liu, Jiahang Lin, Dingwei Zhu, Jiazheng Zhang, Shihan Dou, Songyang Gao, Zhenhua Han, Binghai Wang, Rui Zheng, Xuanjing Huang, Tao Gui, Yansong Feng

<p align="center">
  <img src="public/framework.png" width="80%">
</p>

## Overview

In RL-based LLM post-training, a central design choice is whether to employ a learned **critic** as a baseline. PPO uses a learned value function, while GRPO uses the batch mean — but neither is universally optimal.

**EVPO** resolves this by framing baseline selection through the lens of **Kalman filtering**, unifying PPO and GRPO as two extremes of the Kalman gain spectrum. EVPO monitors **batch-level explained variance (EV)** and dynamically alternates between:
- **Critic-based advantage** (when EV > 0, i.e., the critic reduces variance)
- **Batch-mean advantage** (when EV ≤ 0, i.e., the critic inflates variance)

This adaptive switching provably achieves no greater variance than the better of the two at every step.

## Key Results

EVPO consistently outperforms both PPO and GRPO across diverse tasks:

| Task | PPO | GRPO | DAPO | StarPO-S | **EVPO** |
|------|-----|------|------|----------|----------|
| FrozenLake | ✓ | ✓ | ✓ | ✓ | **Best** |
| Sokoban | ✓ | ✓ | ✓ | ✓ | **Best** |
| WebShop | ✓ | ✓ | ✓ | ✓ | **Best** |
| MATH | ✓ | ✓ | ✓ | ✓ | **Best** |

## Installation

### Prerequisites
- Python 3.10+
- CUDA 12.1+
- 8× H100 GPUs (or equivalent)

### Setup

```bash
# Clone with submodules
git clone --recurse-submodules https://github.com/<your-org>/EVPO.git
cd EVPO

# Create environment
conda env create -f environment.yml
conda activate ragen

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Install verl (RL framework)
cd verl && pip install -e . && cd ..

# (Optional) For WebShop experiments
cd external/webshop-minimal && pip install -e . && cd ../..
```

## Quick Start

### Training with EVPO

```bash
python train.py --config-name _3_frozen_lake \
    system.CUDA_VISIBLE_DEVICES=\"0,1,2,3,4,5,6,7\" \
    trainer.n_gpus_per_node=8 \
    model_path="Qwen/Qwen2.5-3B-Instruct" \
    algorithm.ev_loo_return_value_blend=true \
    algorithm.zero_values_mean_type=token_mean
```

### Key EVPO Config Flags

| Flag | Description |
|------|-------------|
| `algorithm.ev_loo_return_value_blend=true` | Enable EVPO Bayesian LOO blend (recommended) |
| `algorithm.zero_values_on_negative_vf_explained_var=true` | Enable EVPO hard switching |
| `algorithm.zero_values_vf_explained_var_threshold=0.0` | EV threshold for switching (0 = switch when critic hurts) |
| `algorithm.zero_values_mean_type=token_mean` | Use token-level mean for baseline |

### Running Baselines

```bash
# PPO (critic-based)
python train.py --config-name _3_frozen_lake \
    algorithm.adv_estimator=gae \
    model_path="Qwen/Qwen2.5-3B-Instruct"

# GRPO (critic-free)
python train.py --config-name _3_frozen_lake \
    algorithm.adv_estimator=grpo \
    model_path="Qwen/Qwen2.5-3B-Instruct"
```

## Reproducing Paper Experiments

Complete reproduction scripts for all methods (PPO, GRPO, DAPO, StarPO-S, EVPO) across all tasks are in `examples/`:

```
examples/
├── frozen_lake/    # FrozenLake (3B model)
├── sokoban/        # Sokoban (3B model)
├── webshop/        # WebShop (3B model)
└── math/           # MATH (7B model)
```

All five methods share the same rollout stack, tokenizer, environment code, and 8×H100 GPU server, and differ only in the advantage estimator and the listed hyperparameters.

### Example: FrozenLake

```bash
# EVPO
bash examples/frozen_lake/frozen_lake_EVPO.sh

# StarPO-S (always use batch mean)
bash examples/frozen_lake/frozen_lake_StarPO_S.sh

# DAPO
bash examples/frozen_lake/frozen_lake_DAPO.sh

# PPO & GRPO
bash examples/frozen_lake/frozen_lake_PPO_GRPO.sh
```

## Project Structure

```
├── train.py                    # Main training entry point
├── config/                     # Hydra configuration files
│   ├── base.yaml              # Base config
│   ├── _3_frozen_lake.yaml    # FrozenLake config
│   ├── _2_sokoban.yaml        # Sokoban config
│   ├── _6_webshop.yaml        # WebShop config
│   └── _8_math.yaml           # MATH config
├── ragen/                      # Core EVPO implementation
│   ├── trainer/
│   │   ├── agent_trainer.py   # EVPO trainer with EV-based advantage switching
│   │   ├── core_algos.py      # Bi-level GAE for multi-turn RL
│   │   └── rollout_filter.py  # Rollout filtering utilities
│   ├── env/                   # Environment implementations
│   ├── llm_agent/             # LLM agent proxy
│   └── workers/               # FSDP distributed workers
├── verl/                       # verl RL framework (submodule)
├── external/                   # External dependencies (submodules)
├── examples/                   # Reproduction scripts
├── data/                       # Dataset files
├── scripts/                    # Setup scripts
└── tests/                      # Unit tests
```

## Core Implementation

The EVPO advantage computation is in `ragen/trainer/agent_trainer.py`:

1. **Explained Variance (EV) Computation**: `_vf_explained_var_flatten()` — computes `1 - Var(R-V)/Var(R)` over valid tokens
2. **Adaptive Switching**: In `compute_advantage()`, when EV < threshold, values are replaced with group-mean scores and advantages are recomputed using GRPO-style estimation
3. **Bayesian LOO Blend**: `ev_loo_return_value_blend` — leave-one-out return blending for smoother adaptation

## Environments

| Environment | Config | Model | Description |
|-------------|--------|-------|-------------|
| FrozenLake | `_3_frozen_lake` | Qwen2.5-3B-Instruct | Grid navigation |
| Sokoban | `_2_sokoban` | Qwen2.5-3B-Instruct | Puzzle solving |
| WebShop | `_6_webshop` | Qwen2.5-3B-Instruct | Web shopping agent |
| MATH | `_8_math` | Qwen2.5-7B-Instruct | Mathematical reasoning |
| Countdown | `_4_countdown` | Qwen2.5-3B-Instruct | Number game |

## Citation

```bibtex
@article{pan2025evpo,
  title={Explained Variance Policy Optimization for Adaptive Critic Utilization in LLM Post-Training},
  author={Pan, Chengjun and Liu, Shichun and Lin, Jiahang and Zhu, Dingwei and Zhang, Jiazheng and Dou, Shihan and Gao, Songyang and Han, Zhenhua and Wang, Binghai and Zheng, Rui and Huang, Xuanjing and Gui, Tao and Feng, Yansong},
  journal={arXiv preprint arXiv:2604.19485},
  year={2025}
}
```

## Acknowledgements

This project builds upon:
- [verl](https://github.com/volcengine/verl) — Scalable RL training framework
- [RAGEN](https://github.com/ZihanWang314/RAGEN) — Multi-turn agent RL framework
- [webshop-minimal](https://github.com/ZihanWang314/webshop-minimal) — WebShop environment

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
