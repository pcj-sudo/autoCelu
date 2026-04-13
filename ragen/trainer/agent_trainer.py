"""
FSDP PPO Trainer with Ray-based single controller.
Adapted from the excellently written verl implementation.
"""

import os
import uuid
import ray
import torch
import numpy as np
import math
from collections import defaultdict
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm
from pprint import pprint
from copy import deepcopy

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger


from verl.trainer.ppo.ray_trainer import ResourcePoolManager, compute_response_mask, apply_kl_penalty, AdvantageEstimator
from verl.trainer.ppo.ray_trainer import RayPPOTrainer as VerlRayPPOTrainer

import torch
from verl.utils.torch_functional import masked_mean

from ragen.llm_agent.agent_proxy import LLMAgentProxy
from ragen.utils import GenerationsLogger
from ragen.trainer.rollout_filter import build_rollout_filter


def combination(n, k):
    """
    计算组合数C(n, k)：从n个元素中选k个的种数
    """
    if k < 0 or k > n:
        return 0
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))


def group_adv_discount(N, n, k):
    r_mean = 1 - combination(N - n, k) / combination(N, k)
    r_std = np.sqrt(r_mean * (1 - r_mean))
    a_pos = (1 - r_mean) / (1e-8 + r_std)
    p = n / N
    q = 1 - p
    adv_pos2 = (q / p) ** 0.5
    return a_pos / adv_pos2


def _vf_explained_var_flatten(values: torch.Tensor, returns: torch.Tensor, response_mask: torch.Tensor) -> float:
    """与门控一致：valid token 展平后 var(R-V)/var(R) 形式的 vf_explained_var。"""
    valid_values = values[response_mask.bool()]
    valid_returns = returns[response_mask.bool()]
    return_diff_var = torch.var(valid_returns - valid_values)
    return_var = torch.var(valid_returns)
    return (1.0 - return_diff_var / (return_var + 1e-5)).item()


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, bi_level_gae=False, high_level_gamma=1.0, zero_values_on_negative_vf_explained_var=False, zero_values_vf_explained_var_threshold=0.0, zero_values_mean_type="group_mean", zero_values_exclude_self_from_mean=False, ev_loo_return_value_blend=False, add_noise_to_values_for_actor=False, value_noise_std=0.0):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    
    # 初始化置零标志
    values_zeroed = 0
    pre_zero_vf_explained_var = None
    
    # prepare response group
    # TODO: add other ways to estimate advantages
    if ev_loo_return_value_blend and adv_estimator != AdvantageEstimator.GAE:
        raise ValueError("ev_loo_return_value_blend=True 仅支持 adv_estimator=gae，请关闭该开关或改用 GAE。")
    if adv_estimator == AdvantageEstimator.GAE:
        if isinstance(zero_values_on_negative_vf_explained_var, bool):
            zero_values_on_negative_vf_explained_var = "multitaskbatch" if zero_values_on_negative_vf_explained_var else "false"
        zero_values_on_negative_vf_explained_var = str(zero_values_on_negative_vf_explained_var).lower()
        if zero_values_on_negative_vf_explained_var == "true":
            zero_values_on_negative_vf_explained_var = "multitaskbatch"
        if ev_loo_return_value_blend and zero_values_on_negative_vf_explained_var != "false":
            raise ValueError("ev_loo_return_value_blend 与 zero_values_on_negative_vf_explained_var 不能同时开启。")
        values = data.batch["values"]
        # 可选：在 values 上加入白噪声，仅影响 GAE/actor 训练，不影响 critic（batch["values"] 保持原样）
        if add_noise_to_values_for_actor and value_noise_std > 0:
            values = values + torch.randn_like(values, device=values.device, dtype=values.dtype) * value_noise_std
        
        if bi_level_gae:
            advantages, returns = core_algos.compute_bi_level_gae_advantage_return(
                token_level_rewards=data.batch["token_level_rewards"],
                values=values,
                loss_mask=data.batch["response_mask"],
                gamma=gamma,
                lam=lam,
                high_level_gamma=high_level_gamma,
            )
        else:
            advantages, returns = core_algos.compute_gae_advantage_return(
                token_level_rewards=data.batch["token_level_rewards"],
                values=values,
                response_mask=data.batch["response_mask"],
                gamma=gamma,
                lam=lam,
            )
        data.meta_info["pre_zero_seq_vf_explained_var"] = 1-torch.var(returns[:,-1]-data.batch["values"][:,-1])/torch.var(returns[:,-1])

        response_mask = data.batch["response_mask"]

        # ev + batch 留一 return 与 critic value 线性混合后二次 GAE（与门控互斥）
        if ev_loo_return_value_blend:
            if data.meta_info is None:
                data.meta_info = {}
            vf_ev = _vf_explained_var_flatten(values, returns, response_mask)
            R = data.batch["token_level_rewards"].sum(dim=-1)
            n_batch = int(R.shape[0])
            if n_batch < 2:
                data.meta_info["ev_loo_blend_applied"] = 0
                data.meta_info["ev_loo_blend_skipped_n_lt_2"] = 1
                data.meta_info["ev_loo_blend_vf_explained_var"] = vf_ev
                print(f"[ev_loo_blend] skipped: batch_size={n_batch} < 2, ev={vf_ev:.4f}")
            else:
                denom = 2.0 - vf_ev
                eps_d = 1e-6
                if abs(denom) < eps_d:
                    denom = math.copysign(eps_d, denom) if denom != 0.0 else eps_d
                alpha = (1.0 - vf_ev) / denom
                beta = 1.0 / denom
                # 留一 return 均值：与 zero_values_mean_type 对齐（门控组内 baseline 同语义）
                if zero_values_mean_type == "token_mean":
                    w = response_mask.sum(dim=-1).float()
                    total_w = w.sum()
                    wr_sum = (w * R).sum()
                    w_excl = total_w - w
                    num_excl = wr_sum - w * R
                    loo = num_excl / w_excl
                else:
                    sum_r = R.sum()
                    loo = (sum_r - R) / (n_batch - 1)
                loo_exp = loo.unsqueeze(-1).expand_as(values)
                new_values = alpha * loo_exp + beta * values
                if bi_level_gae:
                    advantages, returns = core_algos.compute_bi_level_gae_advantage_return(
                        token_level_rewards=data.batch["token_level_rewards"],
                        values=new_values,
                        loss_mask=response_mask,
                        gamma=gamma,
                        lam=lam,
                        high_level_gamma=high_level_gamma,
                    )
                else:
                    advantages, returns = core_algos.compute_gae_advantage_return(
                        token_level_rewards=data.batch["token_level_rewards"],
                        values=new_values,
                        response_mask=response_mask,
                        gamma=gamma,
                        lam=lam,
                    )
                data.batch["values"] = new_values
                data.meta_info["ev_loo_blend_applied"] = 1
                data.meta_info["ev_loo_blend_skipped_n_lt_2"] = 0
                data.meta_info["ev_loo_blend_vf_explained_var"] = vf_ev
                print(
                    f"[ev_loo_blend] applied N={n_batch} ev={vf_ev:.4f} alpha={alpha:.6f} beta={beta:.6f} "
                    f"loo_mean_type={zero_values_mean_type}"
                )
        # 当 vf_explained_var < threshold（默认 0，等价于旧逻辑「< 0」）时，将 values 设为组内序列 score 均值并重新计算 advantage
        elif zero_values_on_negative_vf_explained_var == "multitaskbatch":
            vf_explained_var = _vf_explained_var_flatten(values, returns, response_mask)
            pre_zero_vf_explained_var = vf_explained_var  # 记录置零前的值

            if vf_explained_var < zero_values_vf_explained_var_threshold:
                # 保存原始 advantages/returns，以便在 recomputed 退化时回退
                original_advantages = advantages
                original_returns = returns
                
                # 计算组内序列score均值作为baseline
                group_ids = data.non_tensor_batch["uid"]
                token_level_rewards = data.batch["token_level_rewards"]
                seq_scores = token_level_rewards.sum(dim=-1)  # (batch_size,)
                batch_size = seq_scores.shape[0]

                if zero_values_exclude_self_from_mean:
                    # 同一 uid 组内留一：每条轨迹的 baseline 为组内其余样本的均值（平均方式由 zero_values_mean_type 决定）
                    gid_to_indices = defaultdict(list)
                    for i in range(batch_size):
                        gid_to_indices[group_ids[i]].append(i)
                    response_token_counts = response_mask.sum(dim=-1).float()  # (batch_size,)
                    sample_baselines = torch.empty(batch_size, device=values.device, dtype=values.dtype)
                    for _gid, idx_list in gid_to_indices.items():
                        for i in idx_list:
                            others = [j for j in idx_list if j != i]
                            if len(others) == 0:
                                sample_baselines[i] = seq_scores[i]
                            else:
                                oidx = torch.tensor(others, device=seq_scores.device, dtype=torch.long)
                                group_scores = seq_scores[oidx]
                                if zero_values_mean_type == "token_mean":
                                    group_weights = response_token_counts[oidx]
                                    total_weight = group_weights.sum()
                                    if total_weight > 0:
                                        sample_baselines[i] = (group_scores * group_weights).sum() / total_weight
                                    else:
                                        sample_baselines[i] = group_scores.mean()
                                else:
                                    sample_baselines[i] = group_scores.mean()
                else:
                    unique_ids = np.unique(group_ids)
                    gid_to_mean = {}
                    if zero_values_mean_type == "token_mean":
                        response_token_counts = response_mask.sum(dim=-1).float()  # (batch_size,)
                    for gid in unique_ids:
                        mask = group_ids == gid
                        mask_tensor = torch.from_numpy(mask)
                        group_scores = seq_scores[mask_tensor]
                        if zero_values_mean_type == "token_mean":
                            group_weights = response_token_counts[mask_tensor]
                            total_weight = group_weights.sum()
                            if total_weight > 0:
                                gid_to_mean[gid] = (group_scores * group_weights).sum().item() / total_weight.item()
                            else:
                                gid_to_mean[gid] = group_scores.mean().item()
                        else:
                            gid_to_mean[gid] = group_scores.mean().item()

                    # 将values设为组内均值（广播到所有token位置）
                    # 注意：必须保持与原始 values 相同的 dtype
                    sample_baselines = torch.tensor([gid_to_mean[gid] for gid in group_ids], device=values.device, dtype=values.dtype)
                new_values = sample_baselines.unsqueeze(-1).expand_as(values).contiguous()
                
                if bi_level_gae:
                    new_advantages, new_returns = core_algos.compute_bi_level_gae_advantage_return(
                        token_level_rewards=data.batch["token_level_rewards"],
                        values=new_values,
                        loss_mask=data.batch["response_mask"],
                        gamma=gamma,
                        lam=lam,
                        high_level_gamma=high_level_gamma,
                    )
                else:
                    new_advantages, new_returns = core_algos.compute_gae_advantage_return(
                        token_level_rewards=data.batch["token_level_rewards"],
                        values=new_values,
                        response_mask=data.batch["response_mask"],
                        gamma=gamma,
                        lam=lam,
                    )
                
                # 检查 recomputed advantages 是否退化（所有 reward 相同 → group mean baseline 退化 → 白化后全 0）
                # 这在稀疏奖励环境（如 frozen_lake）训练早期很常见：所有轨迹都失败，reward 全为 0
                adv_var = torch.var(new_advantages[data.batch["response_mask"].bool()])
                if adv_var.item() > 1e-6:
                    values_zeroed = 1
                    values = new_values
                    data.batch["values"] = values
                    advantages = new_advantages
                    returns = new_returns
                    print(
                        f"[INFO] vf_explained_var={vf_explained_var:.4f} < {zero_values_vf_explained_var_threshold}, "
                        f"setting values to group mean scores! exclude_self={zero_values_exclude_self_from_mean}"
                    )
                else:
                    # advantages 退化（batch 内所有 reward 相同），回退到原始 critic-based advantages
                    values_zeroed = 0
                    advantages = original_advantages
                    returns = original_returns
                    print(f"[WARN] vf_explained_var={vf_explained_var:.4f} < {zero_values_vf_explained_var_threshold}, but recomputed advantages degenerate "
                          f"(var={adv_var.item():.2e}), all rewards likely identical. Falling back to original GAE advantages.")
        elif zero_values_on_negative_vf_explained_var == "singletaskbatch":
            vf_explained_var = _vf_explained_var_flatten(values, returns, response_mask)
            pre_zero_vf_explained_var = vf_explained_var

            group_ids = data.non_tensor_batch["uid"]
            unique_ids = np.unique(group_ids)
            token_level_rewards = data.batch["token_level_rewards"]
            seq_scores = token_level_rewards.sum(dim=-1)
            batch_size = seq_scores.shape[0]

            replace_mask_np = np.zeros(batch_size, dtype=bool)
            sample_baselines = torch.empty(batch_size, device=values.device, dtype=values.dtype)
            per_task_ev = {}
            tasks_replaced = 0
            tasks_total = len(unique_ids)

            if zero_values_mean_type == "token_mean" or zero_values_exclude_self_from_mean:
                response_token_counts = response_mask.sum(dim=-1).float()

            for gid in unique_ids:
                mask_np = group_ids == gid
                mask_tensor = torch.from_numpy(mask_np)

                task_values = values[mask_tensor]
                task_returns = returns[mask_tensor]
                task_response_mask = response_mask[mask_tensor]

                n_valid_tokens = task_response_mask.sum().item()
                if n_valid_tokens < 2:
                    per_task_ev[gid] = float('nan')
                    continue

                task_ev = _vf_explained_var_flatten(task_values, task_returns, task_response_mask)
                per_task_ev[gid] = task_ev

                if task_ev >= zero_values_vf_explained_var_threshold:
                    continue

                task_scores = seq_scores[mask_tensor]
                global_indices = mask_tensor.nonzero(as_tuple=True)[0]
                n_task = task_scores.shape[0]

                if zero_values_exclude_self_from_mean:
                    task_weights = response_token_counts[mask_tensor] if zero_values_mean_type == "token_mean" else None
                    for local_i in range(n_task):
                        others = [j for j in range(n_task) if j != local_i]
                        gi = global_indices[local_i]
                        if len(others) == 0:
                            sample_baselines[gi] = task_scores[local_i]
                        else:
                            oidx = torch.tensor(others, device=seq_scores.device, dtype=torch.long)
                            other_scores = task_scores[oidx]
                            if zero_values_mean_type == "token_mean":
                                other_weights = task_weights[oidx]
                                total_w = other_weights.sum()
                                if total_w > 0:
                                    sample_baselines[gi] = (other_scores * other_weights).sum() / total_w
                                else:
                                    sample_baselines[gi] = other_scores.mean()
                            else:
                                sample_baselines[gi] = other_scores.mean()
                else:
                    if zero_values_mean_type == "token_mean":
                        task_weights = response_token_counts[mask_tensor]
                        total_w = task_weights.sum()
                        if total_w > 0:
                            group_mean = (task_scores * task_weights).sum() / total_w
                        else:
                            group_mean = task_scores.mean()
                    else:
                        group_mean = task_scores.mean()
                    for gi in global_indices:
                        sample_baselines[gi] = group_mean

                replace_mask_np |= mask_np
                tasks_replaced += 1

            if tasks_replaced > 0:
                replace_mask = torch.from_numpy(replace_mask_np)
                new_values = values.clone()
                new_values[replace_mask] = sample_baselines[replace_mask].unsqueeze(-1).expand(
                    -1, values.shape[-1]
                )

                if bi_level_gae:
                    new_advantages, new_returns = core_algos.compute_bi_level_gae_advantage_return(
                        token_level_rewards=data.batch["token_level_rewards"],
                        values=new_values,
                        loss_mask=data.batch["response_mask"],
                        gamma=gamma,
                        lam=lam,
                        high_level_gamma=high_level_gamma,
                    )
                else:
                    new_advantages, new_returns = core_algos.compute_gae_advantage_return(
                        token_level_rewards=data.batch["token_level_rewards"],
                        values=new_values,
                        response_mask=data.batch["response_mask"],
                        gamma=gamma,
                        lam=lam,
                    )

                values_zeroed = 1
                values = new_values
                data.batch["values"] = values
                advantages = new_advantages
                returns = new_returns
                print(
                    f"[INFO] singletaskbatch: replaced {tasks_replaced}/{tasks_total} tasks "
                    f"(exclude_self={zero_values_exclude_self_from_mean})"
                )
            else:
                print(
                    f"[INFO] singletaskbatch: no tasks below ev threshold "
                    f"({zero_values_vf_explained_var_threshold}), all {tasks_total} tasks ok"
                )

            ev_values = [v for v in per_task_ev.values() if not np.isnan(v)]
            if ev_values:
                data.meta_info["singletask_ev_mean"] = float(np.mean(ev_values))
                data.meta_info["singletask_ev_min"] = float(np.min(ev_values))
                data.meta_info["singletask_ev_max"] = float(np.max(ev_values))
            data.meta_info["singletask_tasks_replaced"] = tasks_replaced
            data.meta_info["singletask_tasks_total"] = tasks_total
        
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        data.meta_info["seq_vf_explained_var"] = 1-torch.var(data.batch["returns"][:,-1]-data.batch["values"][:,-1])/torch.var(data.batch["returns"][:,-1])
           # 存储置零相关的 metrics 到 meta_info (仅 GAE 时)
        if data.meta_info is None:
            data.meta_info = {}
        data.meta_info["values_zeroed"] = values_zeroed
        if pre_zero_vf_explained_var is not None:
            data.meta_info["pre_zero_vf_explained_var"] = pre_zero_vf_explained_var
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data


class RayAgentTrainer(VerlRayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(self,
                 config,
                 tokenizer,
                 role_worker_mapping: dict[Role, WorkerType],
                 resource_pool_manager: ResourcePoolManager,
                 ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
                 processor=None,
                 reward_fn=None,
                 val_reward_fn=None):

        super().__init__(config, tokenizer, role_worker_mapping, resource_pool_manager, ray_worker_group_cls, processor, reward_fn, val_reward_fn)
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0
        # do not use the original val logger, but use this here
        self.generations_logger = GenerationsLogger()

        
    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        assert self.config.trainer.total_training_steps is not None, "must determine total training steps"
        total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")
        # val_start = 100000
        # self.train_seeds = [seed for seed in range(0, self.config.trainer.total_training_steps * 1000, 1000)]
        # self.val_seeds = [seed for seed in range(val_start, val_start + self.config.trainer.validation_steps)]

    def init_agent_proxy(self):
        self.agent_proxy = LLMAgentProxy(
            config=self.config,
            actor_rollout_wg=self.actor_rollout_wg,
            tokenizer=self.tokenizer
        )

    def _maybe_log_generations(self, inputs, outputs, scores, _type="val"):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.generations_to_log_to_wandb[_type]

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.generations_logger.log(self.config.trainer.logger, samples, self.global_steps, _type)

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        env_metric_dict = {}
        for step in range(self.config.trainer.validation_steps):
            # Store original inputs
            input_texts = ["" for _ in range(self.config.es_manager.val.env_groups * self.config.es_manager.val.group_size)]
            sample_inputs.extend(input_texts)
            
            meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            test_gen_batch = DataProto(batch=None, non_tensor_batch=None, meta_info=meta_info)
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            import time
            start_time = time.time()
            test_batch = self.agent_proxy.rollout(test_gen_batch, val=True)
            end_time = time.time()
            print(f"validation generation time: {end_time - start_time} seconds")
            for key, value in test_batch.meta_info["metrics"].items():
                if "val-env/" + key not in env_metric_dict:
                    env_metric_dict["val-env/" + key] = []
                env_metric_dict["val-env/" + key].append(value)

            # Store generated outputs
            output_ids = test_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores, _type="val")

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            # verl RayPPOTrainer._dump_generations 要求 gts；环境 agent 轨迹未必有标答，占位 None
            sample_gts = [None] * len(sample_outputs)
            if reward_extra_infos_dict.get("ground_truth") and len(reward_extra_infos_dict["ground_truth"]) == len(
                sample_outputs
            ):
                sample_gts = list(reward_extra_infos_dict["ground_truth"])
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = reduce_metrics(env_metric_dict)

        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (var_name == core_var) and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"]) and (f"@{n_max}" in metric_name):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        return metric_dict

    def init_workers(self):
        super().init_workers()

        # create rollout filter
        rollout_cfg = self.config.actor_rollout_ref.rollout
        rollout_metric = getattr(rollout_cfg, "rollout_filter_metric", "reward_variance")
        self.rollout_filter = build_rollout_filter(
            ratio=rollout_cfg.rollout_filter_ratio,
            filter_type=rollout_cfg.rollout_filter_type,
            num_groups=self.config.es_manager.train.env_groups,
            group_size=self.config.es_manager.train.group_size,
            metric=rollout_metric,
            compute_log_prob=self.actor_rollout_wg.compute_log_prob,
        )


    def _save_checkpoint(self):
        """ 
        Different from VerlRayPPOTrainer, we have no dataloader so we won"t save it. Other logic is the same.
        """
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
         to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """

        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self.last_kl_clip_ratio = None  # 用于 auto_zero_values_by_kl_clip

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        def _process_batch_for_logging(batch):
            inputs = batch.batch["input_ids"]
            inputs = [self.tokenizer.decode(input_ids, skip_special_tokens=True) for input_ids in inputs]
            outputs = [""] * len(inputs)
            scores = batch.batch["rm_scores"].sum(-1).cpu().tolist()
            return inputs, outputs, scores

        import time
        self.start_time = time.time()
        for step in range(self.total_training_steps):
            # metrics = {}
            timing_raw = {}

            batch: DataProto = DataProto()
            is_last_step = self.global_steps >= self.total_training_steps

            with marked_timer("step", timing_raw):
                # generate a batch
                with marked_timer("gen", timing_raw):
                    filter_groups_cfg = self.config.algorithm.get("filter_groups", {})
                    filter_groups_enabled = filter_groups_cfg.get("enable", False) if filter_groups_cfg else False

                    if filter_groups_enabled:
                        # DAPO-style dynamic sampling: reject groups with reward std=0, re-roll until one rollout
                        # contains >= target_groups valid groups. Do NOT concat across rollouts — sequence lengths
                        # differ between generations and DataProto.concat would break on padded tensors.
                        target_groups = self.config.es_manager.train.env_groups
                        group_size = self.config.es_manager.train.group_size
                        max_gen = filter_groups_cfg.get("max_num_gen_batches", 5)

                        batch = None
                        last_batch = None
                        num_kept_groups = 0

                        for _gen_i in range(max_gen):
                            new_batch = DataProto()
                            new_batch = self.agent_proxy.rollout(new_batch, val=False)
                            last_batch = new_batch

                            rm_scores = new_batch.batch["original_rm_scores"].sum(dim=-1)
                            rm_per_group = rm_scores.view(target_groups, group_size)
                            group_stds = rm_per_group.std(dim=-1)

                            keep_mask = group_stds > 1e-8
                            keep_indices = keep_mask.nonzero(as_tuple=True)[0]
                            n_valid = keep_indices.numel()

                            print(f"[filter_groups] gen {_gen_i}: valid_groups={n_valid}/{target_groups}")

                            if n_valid >= target_groups:
                                chosen = keep_indices[:target_groups]
                                sample_mask = torch.zeros(target_groups * group_size, dtype=torch.bool)
                                for gi in chosen:
                                    start = gi.item() * group_size
                                    sample_mask[start:start + group_size] = True
                                batch = new_batch[sample_mask.numpy()]
                                num_kept_groups = target_groups
                                break
                        else:
                            print(
                                "[filter_groups] WARNING: max_gen reached without enough valid groups; "
                                "using unfiltered last rollout"
                            )
                            batch = last_batch
                            num_kept_groups = 0

                        if batch is None or len(batch) < self.config.ppo_mini_batch_size:
                            print(
                                f"[filter_groups] WARNING: batch too small (n={0 if batch is None else len(batch)}), "
                                "falling back to unfiltered last_batch"
                            )
                            batch = last_batch

                        metrics = {
                            "rollout/filter_groups_kept": float(num_kept_groups),
                            "rollout/filter_groups_target": float(target_groups),
                        }
                    else:
                        batch = self.agent_proxy.rollout(batch, val=False)
                        batch, metrics = self.rollout_filter.filter(batch)

                    metrics.update({"train/" + key: value for key, value in batch.meta_info["metrics"].items()})

                    inputs, outputs, scores = _process_batch_for_logging(batch)
                    # self._maybe_log_generations(inputs=inputs, outputs=outputs, scores=scores, _type="train")

                if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                    # TODO: check if this is correct. Not tested yer
                    print("[NotImplemented] REMAX implementation is not tested yet in RAGEN. Exiting.")
                    exit()
                    with marked_timer("gen_max", timing_raw):
                        gen_baseline_batch = deepcopy(batch)
                        gen_baseline_batch.meta_info["do_sample"] = False
                        gen_baseline_output = self.agent_proxy.rollout(gen_baseline_batch, val=False)

                        batch = batch.union(gen_baseline_output)
                        reward_baseline_tensor = self.reward_fn(batch)
                        reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                        batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                        batch.batch["reward_baselines"] = reward_baseline_tensor

                        del gen_baseline_batch, gen_baseline_output

                # batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                            # dtype=object)
                # repeat to align with repeated responses in rollout
                # batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                # batch = batch.union(gen_batch_output)

                # NOTE reward normalization already done in ctx_manager, so set group size = 1 here
                # batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                            # dtype=object)
                
                # NOTE: do not do reward normalization in ctx_manager, so we need to do it here
                batch.non_tensor_batch["uid"] = batch.non_tensor_batch["group_ids"]

                # batch.batch["response_mask"] = compute_response_mask(batch)
                batch.batch["response_mask"] = batch.batch["loss_mask"]
                # balance the number of valid tokens on each dp rank.
                # Note that this breaks the order of data inside the batch.
                # Please take care when you implement group based adv computation such as GRPO and rloo
                if self.config.trainer.balance_batch:
                    self._balance_batch(batch, metrics=metrics)

                # compute global_valid tokens
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                if self.use_rm:
                    with marked_timer("reward", timing_raw):
                    # compute reward model score
                        reward_tensor = self.rm_wg.compute_rm_score(batch)
                        batch = batch.union(reward_tensor)

                if self.config.reward_model.launch_reward_fn_async:
                    future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                else:
                    #这里是batch作为输入，输出batchsize，length形状的reward张量
                    #所以相当于token级别reward计算所需要的全部信息需要在batch中就能找到
                    reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                # recompute old_log_probs

                with marked_timer("old_log_prob", timing_raw, color="blue"):
                    old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                    entropys = old_log_prob.batch["entropys"]
                    response_masks = batch.batch["response_mask"]
                    loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                    entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                    # old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                    current_entropy = entropy_agg.detach().item()
                    old_log_prob_metrics = {"actor/entropy": current_entropy}
                    metrics.update(old_log_prob_metrics)
                    
                    #选高熵比例的样本进行训练
                    if self.config.actor_rollout_ref.actor.selective_token_training:
                        base_ratio = self.config.actor_rollout_ref.actor.selective_token_ratio
                        # 动态调整 selective_token_ratio：熵 < 0.1 时使用基准值的一半
                        if current_entropy < 0.1:
                            effective_ratio = base_ratio / 2
                            print(f"[ENTROPY CTRL] entropy={current_entropy:.4f} < 0.1, using selective_token_ratio: {base_ratio} -> {effective_ratio}")
                        else:
                            effective_ratio = base_ratio
                        batch.meta_info["selective_token_ratio"] = effective_ratio
                        metrics["actor/selective_token_ratio"] = effective_ratio
                        
                        # 基于熵选择高不确定性 token 进行训练
                        batch_size, seq_len = entropys.shape
                        
                        # 将无效位置的熵设为 -inf，确保不会被选中
                        masked_entropy = entropys.clone()
                        masked_entropy[~response_masks.bool()] = float('-inf')
                        
                        # 计算每个样本要选择的 token 数量
                        valid_counts = response_masks.sum(dim=-1)  # (batch_size,)
                        k_per_sample = (valid_counts * effective_ratio).long().clamp(min=1)
                        
                        # 创建新 mask
                        new_mask = torch.zeros_like(response_masks)
                        
                        # 对每个样本选择熵最高的 k 个 token
                        for i in range(batch_size):
                            k = k_per_sample[i].item()
                            if k > 0:
                                _, top_indices = torch.topk(masked_entropy[i], k)
                                new_mask[i, top_indices] = 1.0
                        
                        # 更新 response_mask
                        batch.batch["response_mask"] = new_mask
                        
                        # 记录选择的 token 比例
                        actual_ratio = new_mask.sum() / response_masks.sum()
                        metrics["actor/selective_token_actual_ratio"] = actual_ratio.item()
                        print(f"[SELECTIVE TOKEN] Selected {new_mask.sum().item():.0f}/{response_masks.sum().item():.0f} tokens (ratio={actual_ratio.item():.4f})")
                    
                    old_log_prob.batch.pop("entropys")
                    batch = batch.union(old_log_prob)

                    if "rollout_log_probs" in batch.batch.keys():
                        # TODO: we may want to add diff of probs too.
                        from verl.utils.debug.metrics import calculate_debug_metrics

                        metrics.update(calculate_debug_metrics(batch))

                if self.use_reference_policy:
                    # compute reference log_prob
                    with marked_timer("ref", timing_raw, color="olive"):
                        #是否actor和ref共用一个模型
                        if not self.ref_in_actor:
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                        else:
                            ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                        batch = batch.union(ref_log_prob)
                        avg_ref_log_prob = masked_mean(ref_log_prob.batch["ref_log_prob"], batch.batch["response_mask"])
                        metrics.update({"rollout/ref_log_prob": avg_ref_log_prob})

                # compute values
                #状态值计算
                if self.use_critic:
                    with marked_timer("values", timing_raw):
                        values = self.critic_wg.compute_values(batch)
                        batch = batch.union(values)
                #优势值计算
                with marked_timer("adv", timing_raw):
                    # we combine with rule-based rm
                    reward_extra_infos_dict: dict[str, list]
                    if self.config.reward_model.launch_reward_fn_async:
                        reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                    batch.batch["token_level_scores"] = reward_tensor

                    print(f"{list(reward_extra_infos_dict.keys())=}")
                    if reward_extra_infos_dict:
                        batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                    # compute rewards. apply_kl_penalty if available
                    if self.config.algorithm.use_kl_in_reward:
                        batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty, multi_turn=True)
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                    # compute advantages, executed on the driver process

                    norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor
                    
                    # 根据 kl/pg_clip_frac 动态决定是否开启 zero_values
                    zero_values_flag = self.config.algorithm.zero_values_on_negative_vf_explained_var
                    if isinstance(zero_values_flag, bool):
                        zero_values_flag = "multitaskbatch" if zero_values_flag else "false"
                    zero_values_flag = str(zero_values_flag).lower()
                    if zero_values_flag == "true":
                        zero_values_flag = "multitaskbatch"
                    if self.config.algorithm.get("auto_zero_values_by_kl_clip", False) and self.last_kl_clip_ratio is not None:
                        threshold = self.config.algorithm.get("auto_zero_values_threshold", 0.03)
                        if np.abs(self.last_kl_clip_ratio) >= threshold:
                            zero_values_flag = "false"
                        metrics["critic/auto_zero_values_enabled"] = int(zero_values_flag != "false")
                    
                    # 根据 kl/pg_clip_frac 动态决定是否开启 var_softmax_weight
                    var_softmax_weight_flag = self.config.algorithm.get("var_softmax_weight", False)
                    if self.config.algorithm.get("auto_zero_values_by_kl_clip", False) and self.last_kl_clip_ratio is not None:
                        threshold = self.config.algorithm.get("auto_zero_values_threshold", 0.03)
                        var_softmax_weight_flag = np.abs(self.last_kl_clip_ratio) < threshold
                        metrics["actor/auto_var_softmax_weight_enabled"] = int(var_softmax_weight_flag)
                    elif self.last_kl_clip_ratio is None:
                        var_softmax_weight_flag = False
                    #这个函数会依据ppo还是grpo分支成两种逻辑
                    zero_values_before_step = int(self.config.algorithm.get("zero_values_before_step", 0))
                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                        num_repeat=self.config.actor_rollout_ref.rollout.n,
                        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        multi_turn=True,
                        high_level_gamma=self.config.algorithm.high_level_gamma,
                        bi_level_gae=self.config.algorithm.bi_level_gae,
                        zero_values_on_negative_vf_explained_var=zero_values_flag,
                        zero_values_vf_explained_var_threshold=float(
                            self.config.algorithm.get("zero_values_vf_explained_var_threshold", 0.0)
                        ),
                        zero_values_mean_type=self.config.algorithm.get("zero_values_mean_type", "group_mean"),
                        zero_values_exclude_self_from_mean=self.config.algorithm.get(
                            "zero_values_exclude_self_from_mean", False
                        ),
                        ev_loo_return_value_blend=self.config.algorithm.get("ev_loo_return_value_blend", False),
                        add_noise_to_values_for_actor=self.config.algorithm.get("add_noise_to_values_for_actor", False),
                        value_noise_std=self.config.algorithm.get("value_noise_std", 0.0),
                    )

                    if zero_values_before_step > 0 and self.global_steps <= zero_values_before_step and self.use_critic:
                        correct_returns = batch.batch["returns"].clone()
                        original_values = batch.batch["values"].clone()
                        batch.batch["values"] = torch.zeros_like(batch.batch["values"])
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=True,
                            high_level_gamma=self.config.algorithm.high_level_gamma,
                            bi_level_gae=self.config.algorithm.bi_level_gae,
                            zero_values_on_negative_vf_explained_var=False,
                            zero_values_vf_explained_var_threshold=0.0,
                            zero_values_mean_type="group_mean",
                            zero_values_exclude_self_from_mean=False,
                            ev_loo_return_value_blend=False,
                            add_noise_to_values_for_actor=False,
                            value_noise_std=0.0,
                        )
                        batch.batch["values"] = original_values
                        batch.batch["returns"] = correct_returns
                        metrics["actor/zero_values_warmup_active"] = 1
                        print(f"[zero_values_warmup] Step {self.global_steps}/{zero_values_before_step}: zeroed values for actor advantage, critic uses original returns")
                    ##group_adv_discount
                    if self.config.algorithm.enable_group_adv_discount:
                        group_ids = batch.non_tensor_batch["group_ids"]
                        seq_scores = batch.batch["token_level_scores"].sum(dim=-1)
                        unique_ids = np.unique(group_ids)
                        gid_to_coef = {}
                        k_param = self.config.algorithm.group_adv_discount_k
                        for gid in unique_ids:
                            mask = group_ids == gid
                            mask_tensor = torch.from_numpy(mask).to(seq_scores.device)
                            group_scores = seq_scores[mask_tensor]
                            group_mean = group_scores.mean()
                            n_pos = (group_scores >= group_mean).sum().item()
                            N = group_scores.size(0)
                            assert N== self.config.es_manager.train.group_size
                            gid_to_coef[gid] = group_adv_discount(N, n_pos, k_param)
                        coef_tensor = torch.tensor(
                            [gid_to_coef[gid] for gid in group_ids],
                            device=batch.batch["advantages"].device,
                            dtype=batch.batch["advantages"].dtype,
                        )
                        batch.batch["advantages"] = batch.batch["advantages"] * coef_tensor.unsqueeze(-1)
                    
                    # 记录 values 置零相关的 metrics
                    if "values_zeroed" in batch.meta_info:
                        metrics["critic/values_zeroed"] = batch.meta_info["values_zeroed"]
                    if "pre_zero_vf_explained_var" in batch.meta_info:
                        metrics["critic/pre_zero_vf_explained_var"] = batch.meta_info["pre_zero_vf_explained_var"]
                    if "seq_vf_explained_var" in batch.meta_info:
                        metrics["critic/seq_vf_explained_var"] = batch.meta_info["seq_vf_explained_var"]
                    if "pre_zero_seq_vf_explained_var" in batch.meta_info:
                        metrics["critic/pre_zero_seq_vf_explained_var"] = batch.meta_info["pre_zero_seq_vf_explained_var"]
                    if "ev_loo_blend_applied" in batch.meta_info:
                        metrics["critic/ev_loo_blend_applied"] = batch.meta_info["ev_loo_blend_applied"]
                    if "ev_loo_blend_skipped_n_lt_2" in batch.meta_info:
                        metrics["critic/ev_loo_blend_skipped_n_lt_2"] = batch.meta_info["ev_loo_blend_skipped_n_lt_2"]
                    if "ev_loo_blend_vf_explained_var" in batch.meta_info:
                        metrics["critic/ev_loo_blend_vf_explained_var"] = batch.meta_info["ev_loo_blend_vf_explained_var"]
                    if "singletask_ev_mean" in batch.meta_info:
                        metrics["critic/singletask_ev_mean"] = batch.meta_info["singletask_ev_mean"]
                    if "singletask_ev_min" in batch.meta_info:
                        metrics["critic/singletask_ev_min"] = batch.meta_info["singletask_ev_min"]
                    if "singletask_ev_max" in batch.meta_info:
                        metrics["critic/singletask_ev_max"] = batch.meta_info["singletask_ev_max"]
                    if "singletask_tasks_replaced" in batch.meta_info:
                        metrics["critic/singletask_tasks_replaced"] = batch.meta_info["singletask_tasks_replaced"]
                    if "singletask_tasks_total" in batch.meta_info:
                        metrics["critic/singletask_tasks_total"] = batch.meta_info["singletask_tasks_total"]
                ##### A very different setting, just here for testing: Can I normalize the advantages to have a mean of 0?
                if self.config.algorithm.adv_estimator == AdvantageEstimator.GRPO and self.config.grpo_advantage_length_weight:
                    response_mask = batch.batch["response_mask"]
                    #注意这里GRPO的话已经把reward在token级别sum然后在轨迹间zscore最后再铺到token上
                    advantages = batch.batch["advantages"]
                    # response_mask: (batch_size, seq_len)
                    # advantages: (batch_size, seq_len)
                    # 首先计算每个样本响应长度与均值的比例
                    response_relative_lengths = (torch.sum(response_mask, dim=-1) + 1e-6) / torch.sum(response_mask, dim=-1).float().mean()  # (batch_size,)
                    # 将 advantages 按照响应长度归一化，每一行除以该样本的长度比例
                    # response_relative_lengths.unsqueeze(-1): (batch_size, 1)
                    advantages = advantages / response_relative_lengths.unsqueeze(-1)
                    batch.batch["advantages"] = advantages

                # 按组reward variance softmax加权
                if var_softmax_weight_flag:
                    group_ids = batch.non_tensor_batch["uid"]
                    token_level_rewards = batch.batch["token_level_rewards"]
                    seq_rewards = token_level_rewards.sum(dim=-1)  # (batch_size,)
                    
                    # 计算每组的variance
                    unique_ids = np.unique(group_ids)
                    group_vars = {}
                    for gid in unique_ids:
                        mask = group_ids == gid
                        group_rewards = seq_rewards[torch.from_numpy(mask)]
                        group_vars[gid] = torch.var(group_rewards).item() if group_rewards.numel() > 1 else 0.0
                    
                    # 将组variance转为tensor并过softmax
                    var_values = torch.tensor([group_vars[gid] for gid in unique_ids], device=seq_rewards.device)
                    temperature = self.config.algorithm.get("var_softmax_temperature", 1.0)
                    var_softmax = torch.softmax(var_values / temperature, dim=0)
                    gid_to_weight = {gid: var_softmax[i].item() for i, gid in enumerate(unique_ids)}
                    
                    # 广播到样本级别
                    sample_weights = torch.tensor([gid_to_weight[gid] for gid in group_ids], device=seq_rewards.device)
                    sample_weights = sample_weights * len(unique_ids)  # 归一化使均值为1
                    
                    # 应用权重到advantages
                    batch.batch["advantages"] = batch.batch["advantages"] * sample_weights.unsqueeze(-1)
                    
                    metrics["actor/var_weight_max"] = sample_weights.max().item()
                    metrics["actor/var_weight_min"] = sample_weights.min().item()
                    metrics["actor/group_var_mean"] = var_values.mean().item()

                # update critic
                if self.use_critic:
                    with marked_timer("update_critic", timing_raw, color="pink"):
                        critic_output = self.critic_wg.update_critic(batch)
                    critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                    metrics.update(critic_output_metrics)

                # implement critic warmup
                if self.config.trainer.critic_warmup <= self.global_steps:
                    # update actor
                    with marked_timer("update_actor", timing_raw):
                        batch.meta_info["multi_turn"] = True
                        actor_output = self.actor_rollout_wg.update_actor(batch)
                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)
                    
                    # 保存 kl/pg_clip_frac 比值供下一步使用
                    if self.config.algorithm.get("auto_zero_values_by_kl_clip", False):
                        ppo_kl = actor_output_metrics.get("actor/ppo_kl", 0)
                        pg_clipfrac = actor_output_metrics.get("actor/pg_clipfrac", 1e-8)
                        self.last_kl_clip_ratio = ppo_kl 

                # Log rollout generations if enabled
                # rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                # rollout_data_save_freq = self.config.trainer.get("rollout_data_save_freq", 10)
                # if rollout_data_dir and (self.global_steps % rollout_data_save_freq == 0):
                #     with marked_timer("dump_rollout_generations", timing_raw):
                #         # input_ids 包含完整的 prompt + response，这里直接解码整个序列
                #         inputs = self.tokenizer.batch_decode(batch.batch["input_ids"], skip_special_tokens=True)
                #         outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                #         scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                #         self._dump_generations(
                #             inputs=inputs,
                #             outputs=outputs,
                #             scores=scores,
                #             reward_extra_infos_dict=reward_extra_infos_dict,
                #             dump_path=rollout_data_dir,
                #         )

                # validate
                if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                    with marked_timer("testing", timing_raw):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                    with marked_timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

                # # Save batch every 10 steps
                # if self.global_steps % 10 == 0:
                batch_save_dir = os.path.join("/home/pancj/RAGEN2", "batch_snapshots")
                os.makedirs(batch_save_dir, exist_ok=True)
                batch_save_path = os.path.join(batch_save_dir, f"batch_step_{self.global_steps}.pt")
                torch.save(batch, batch_save_path)
                print(f"Saved batch snapshot to {batch_save_path}")

            # collect metrics
            metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            # TODO: implement actual tflpo and theoretical tflpo
            n_gpus = self.resource_pool_manager.get_n_gpus()
            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

            # add another timing metric: total time
            metrics.update({"timing_s/total": time.time() - self.start_time})
            # TODO: make a canonical logger that supports various backend
            logger.log(data=metrics, step=self.global_steps)

            if is_last_step:
                pprint(f"Final validation metrics: {last_val_metrics}")
                progress_bar.close()
                return

            progress_bar.update(1)
            self.global_steps += 1
