# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The main entry point to run the PPO algorithm
"""

import logging
import os
import warnings
import asyncio
asyncio.set_event_loop(asyncio.new_event_loop())

import torch
from omegaconf import OmegaConf
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from peft import LoraConfig, TaskType, get_peft_model

from verl import DataProto
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.single_controller.base.decorator import (
    register,
    make_nd_compute_dataproto_dispatch_fn,
)
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.device import get_device_id
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    apply_fsdp2,
    fsdp2_load_full_state_dict,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
)
from verl.utils.profiler import DistProfiler, log_gpu_memory_usage, simple_timer
from verl.utils.profiler.performance import reduce_timing, topk_reduce_ratio_min_max
from verl.utils.py_functional import convert_to_regular_types
from verl.workers.fsdp_workers import (
    ActorRolloutRefWorker as VerlActorRolloutRefWorker,
    AsyncActorRolloutRefWorker as VerlAsyncActorRolloutRefWorker,
    CriticWorker as VerlCriticWorker,
    RewardModelWorker as VerlRewardModelWorker,
    get_vl_model_vision_tower,
    get_sharding_strategy,
)


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))



class ActorRolloutRefWorker(VerlActorRolloutRefWorker):
    """
    This worker can be instantiated as a standalone actor or a standalone rollout or a standalone reference policy
    or a hybrid engine based on the config.rollout
    """


    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="rollout"))
    @DistProfiler.annotate(color="red", role="rollout_generate")
    def generate_sequences(self, prompts: DataProto):
        # Support all hardwares
        assert self._is_rollout
        mode = prompts.meta_info.get("mode", "singleturn")
        skip_generation = prompts.meta_info.get("skip_generation", False)

        allowed_modes = {"singleturn", "multiturn-start", "multiturn-middle", "multiturn-end"}
        if mode not in allowed_modes:
            raise ValueError(f"Unsupported cache control mode: {mode}")
        if skip_generation and mode != "multiturn-end":
            raise ValueError("skip_generation is only supported when mode='multiturn-end'")

        should_empty_cache = mode in {"singleturn", "multiturn-end"}

        if skip_generation:
            output = prompts.to("cpu")
        else:
            prompts = prompts.to(get_device_id())

            meta_info = {
                "eos_token_id": self.generation_config.eos_token_id
                if self.generation_config is not None
                else self.tokenizer.eos_token_id,
                "pad_token_id": self.generation_config.pad_token_id
                if self.generation_config is not None
                else self.tokenizer.pad_token_id,
            }
            prompts.meta_info.update(meta_info)

            timing_generate = {}
            #每次要生成开始的时候从fsdp切到vllm
            if self._is_actor and mode in {"singleturn", "multiturn-start"}:  # For rollout only, we do not switch context.
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                
                loop.run_until_complete(self.rollout_mode())
                log_gpu_memory_usage("After switch to rollout mode", logger=logger)

            with simple_timer("generate_sequences", timing_generate):
                output = self.rollout.generate_sequences(prompts=prompts)
            #每次要生成结束的时候从vllm切回fsdp
            if self._is_actor and mode in {"singleturn", "multiturn-end"}:
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                
                loop.run_until_complete(self.trainer_mode())
                log_gpu_memory_usage("After switch to trainer mode", logger=logger)

            # We calculate the average timing across all ranks
            # to make sure meta_info["timing"] is the same
            timing_generate_topk_ratio, timing_generate_min, timing_generate_max = topk_reduce_ratio_min_max(
                timing_generate["generate_sequences"]
            )
            timing_generate = reduce_timing(timing_generate)
            timing_generate.update(
                {
                    "generation_timing/max": timing_generate_max,
                    "generation_timing/min": timing_generate_min,
                    "generation_timing/topk_ratio": timing_generate_topk_ratio,
                }
            )
            output.meta_info["timing"] = timing_generate
            output = output.to("cpu")

        if should_empty_cache:
            torch.cuda.empty_cache()

        return output

class AsyncActorRolloutRefWorker(VerlAsyncActorRolloutRefWorker):
    pass

class RewardModelWorker(VerlRewardModelWorker):
    pass

class CriticWorker(VerlCriticWorker):  # 定义继承自VerlCriticWorker的CriticWorker类
    def _build_critic_model_optimizer(self, config):  # 构建critic模型与优化器的函数
        """Only changed the lora config from verl to fix critic lora error"""  # 说明：此函数与verl不同，修复了critic lora的错误

        # the following line is necessary
        from torch import optim  # 导入优化器模块
        from torch.distributed.fsdp import MixedPrecision  # 导入FSDP的MixedPrecision配置

        from verl.utils.model import load_valuehead_model, print_model_size  # 导入加载模型和打印模型大小函数
        from verl.utils.torch_dtypes import PrecisionType  # 导入PrecisionType用于类型处理

        use_shm = config.model.get("use_shm", False)  # 获取use_shm配置，确定是否使用共享内存
        local_path = copy_to_local(config.model.path, use_shm=use_shm)  # 把模型拷贝到本地路径（可能用共享内存）
        # note that the tokenizer between actor and critic may be different. So override tokenizer info with actor info
        # using random initialized model from any architecture. May not be the same as Actor.

        tokenizer_path = copy_to_local(config.model.tokenizer_path, use_shm=use_shm)  # 拷贝tokenizer到本地路径
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))  # 加载tokenizer
        self.processor = hf_processor(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))  # 加载processor

        if self.config.model.get("custom_chat_template", None) is not None:  # 如果有自定义的chat_template
            if self.processor is not None:  # 如果processor不为None
                self.processor.chat_template = self.config.model.custom_chat_template  # 设置processor的chat_template
            else:  # 如果没有processor
                self.tokenizer.chat_template = self.config.model.custom_chat_template  # 设置tokenizer的chat_template
        override_config = OmegaConf.to_container(OmegaConf.create(self.config.model.get("override_config", {})))  # 获取override_config
        override_config_kwargs = {  # 设置特殊token id
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_config)  # 合并override_config
        if self.rank == 0:  # rank为0时打印当前config
            print(f"Critic overriding config {override_config_kwargs}")

        torch_dtype = self.config.model.fsdp_config.get("model_dtype", "fp32")  # 获取模型数据类型，默认为fp32
        torch_dtype = PrecisionType.to_dtype(torch_dtype)  # 转换为torch数据类型

        from transformers import AutoConfig  # 导入transformers的AutoConfig

        critic_model_config = AutoConfig.from_pretrained(
            local_path,  # 用本地模型路径加载模型config
            attn_implementation="flash_attention_2",  # 设置注意力机制为flash_attention_2
            trust_remote_code=config.model.get("trust_remote_code", False),  # 是否信任远程代码
        )
        # TODO: VL models use VisionAttention, which directly uses flash_attention in transformers>=4.53
        # which will be patched by _ulysses_flash_attention_forward, but errorly misses position_ids
        # Maybe support Ulysses in VisionAttention in the future and remove this patch
        if self.ulysses_sequence_parallel_size > 1 and hasattr(critic_model_config, "vision_config"):  # 多并行且有vision_config
            critic_model_config.vision_config._attn_implementation = "eager"  # 设置eager实现防止错误

        critic_model_config.num_labels = 1  # 设置标签数量为1（回归任务）
        # patch for kimi-vl
        if getattr(critic_model_config, "model_type", None) == "kimi_vl":  # 针对kimi_vl模型修补
            critic_model_config.text_config.topk_method = "greedy"  # 设置为贪心

        init_context = get_init_weight_context_manager(
            use_meta_tensor=not critic_model_config.tie_word_embeddings, mesh=self.device_mesh  # 根据配置获取初始化上下文
        )

        with init_context(), warnings.catch_warnings():  # 在初始化上下文和忽略警告下执行
            warnings.simplefilter("ignore")  # 忽略警告
            critic_model_config.classifier_dropout = 0.0  # 设置分类器dropout为0
            critic_model_config.hidden_dropout = "0"  # 设置隐藏层dropout为0
            critic_model_config.summary_dropout_prob = 0.0  # 设置summary dropout为0

            critic_module = load_valuehead_model(
                local_path,  # 加载带有valuehead的模型
                torch_dtype,
                critic_model_config,
                config.model.get("trust_remote_code", False),
            )

            use_remove_padding = config.model.get("use_remove_padding", False)  # 是否去除padding

            apply_monkey_patch(
                model=critic_module,  # 对模型打补丁
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            # some parameters may not in torch_dtype
            critic_module.to(torch_dtype)  # 将模型参数类型转为指定torch_dtype

            if config.model.get("enable_gradient_checkpointing", False):  # 是否启用梯度检查点
                critic_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # 启用

        if self._is_lora:  # 如果使用了LoRA
            print("Applying LoRA to critic module")  # 打印信息
            critic_module.enable_input_require_grads()  # 启用输入梯度需求
            # Convert config to regular Python types before creating PEFT model
            lora_config = {  # 构建LoRA配置参数
                "task_type": TaskType.TOKEN_CLS,
                "r": self.config.model.lora_rank,
                "lora_alpha": self.config.model.lora_alpha,
                "target_modules": convert_to_regular_types(self.config.model.target_modules),
                "modules_to_save": ["score"],
                "bias": "none",
            }
            critic_module = get_peft_model(critic_module, LoraConfig(**lora_config))  # 构建PEFT LoRA模型
            critic_module.print_trainable_parameters()  # 打印可训练参数信息

        if self.rank == 0:  # rank为0时打印模型大小
            print_model_size(critic_module)

        self.critic_model_config = critic_model_config  # 保存critic模型config

        fsdp_config = self.config.model.fsdp_config  # 获取fsdp配置
        mixed_precision_config = fsdp_config.get("mixed_precision", None)  # 获取混合精度配置
        if mixed_precision_config is not None:  # 如果指定了混合精度
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))  # 设置参数类型
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))  # 设置归约类型
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))  # 设置buffer类型
        else:  # 默认混合精度
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)  # 构建混合精度配置

        auto_wrap_policy = get_fsdp_wrap_policy(
            module=critic_module,  # 获取自动包裹策略
            config=self.config.model.fsdp_config.wrap_policy,
            is_lora=self.config.model.get("lora_rank", 0) > 0,
        )

        log_gpu_memory_usage("Before critic FSDP", logger=None)  # 打印分布式前的显存

        fsdp_mesh = self.device_mesh  # 获取设备mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)  # 获取sharding策略

        self.use_orig_params = fsdp_config.get("use_orig_params", False)  # 是否使用原始参数
        if self.config.model.get("freeze_vision_tower", False):  # 如果需要冻结视觉塔
            vision_tower = get_vl_model_vision_tower(critic_module)  # 获取视觉塔
            if vision_tower is not None:  # 找到则冻结其参数
                vision_tower.requires_grad_(False)
                self.use_orig_params = True
                if self.rank == 0:
                    print("[critic model] Vision tower is set to not trainable.")
            else:  # 没有找到视觉分支
                if self.rank == 0:
                    print("[critic model] No vision tower found.")

        # Note: We force turn off CPUOffload for critic because it causes incorrect results when using grad accumulation
        if config.strategy == "fsdp":  # 常规FSDP策略
            critic_module = FSDP(
                critic_module,  # 模型
                param_init_fn=init_fn,  # 初始化函数
                use_orig_params=self.use_orig_params,  # 是否用原始参数
                auto_wrap_policy=auto_wrap_policy,  # 层包裹策略
                device_id=get_device_id(),  # 设备ID
                sharding_strategy=sharding_strategy,  # 分片策略
                mixed_precision=mixed_precision,  # 混合精度
                sync_module_states=True,  # 同步模块状态
                forward_prefetch=self.config.model.fsdp_config.forward_prefetch,  # 前向预取
                device_mesh=self.device_mesh,  # 设备mesh
                cpu_offload=None,  # 关闭CPU offload
            )
        elif config.strategy == "fsdp2":  # FSDP2策略，pytorch2.4及以上
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"  # 检查依赖
            mp_policy = MixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True  # 混合精度策略
            )
            offload_policy = None
            if fsdp_config.offload_policy:  # 如果有参数offload策略
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)  # 设置CPU offload策略

            fsdp_kwargs = {
                "mesh": fsdp_mesh,  # mesh
                "mp_policy": mp_policy,  # 混合精度策略
                "offload_policy": offload_policy,  # offload策略
                "reshard_after_forward": fsdp_config.reshard_after_forward,  # 前向后重分片
                "shard_placement_fn": get_shard_placement_fn(fsdp_size=self.device_mesh.shape[-1]),  # 放置策略
            }
            full_state = critic_module.state_dict()  # 保存完整模型状态
            apply_fsdp2(critic_module, fsdp_kwargs, fsdp_config)  # 应用fsdp2配置
            fsdp2_load_full_state_dict(critic_module, full_state, fsdp_mesh, offload_policy)  # 重新载入状态到分布式模型
        else:  # 其它策略未实现
            raise NotImplementedError(f"Unknown strategy {config.strategy}")

        if config.model.get("enable_activation_offload", False):  # 是否激活激活值offload
            enable_gradient_checkpointing = config.model.get("enable_gradient_checkpointing", False)  # 是否梯度检查
            enable_activation_offloading(critic_module, config.strategy, enable_gradient_checkpointing)  # 应用激活offload

        log_gpu_memory_usage("After critic FSDP", logger=None)  # 打印分布式后的显存

        critic_optimizer = optim.AdamW(
            critic_module.parameters(),  # 用AdamW优化器
            lr=config.optim.lr,  # 学习率
            betas=config.optim.get("betas", (0.9, 0.999)),  # beta参数
            weight_decay=config.optim.get("weight_decay", 1e-2),  # 权重衰减
        )

        total_steps = config.optim.get("total_training_steps", 0)  # 总训练步数
        num_warmup_steps = int(config.optim.get("lr_warmup_steps", -1))  # 预热步数
        warmup_style = config.optim.get("warmup_style", "constant")  # 预热方式
        if num_warmup_steps < 0:  # 如果没指定预热步数
            num_warmup_steps_ratio = config.optim.get("lr_warmup_steps_ratio", 0.0)  # 按比例方式设定
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)  # 实际预热步数

        if self.rank == 0:  # rank为0打印训练进度信息
            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup  # 导入学习率调度器

        if warmup_style == "constant":  # 常数预热
            critic_lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps  # 获取常数预热调度器
            )
        elif warmup_style == "cosine":  # 余弦预热
            min_lr_ratio = config.optim.get("min_lr_ratio", 0.0)  # 最小学习率
            num_cycles = config.optim.get("num_cycles", 0.5)  # 余弦周期
            critic_lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer=critic_optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
                num_cycles=num_cycles,
            )
        else:  # 不支持的调度方式
            raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

        return critic_module, critic_optimizer, critic_lr_scheduler  # 返回模型、优化器及lr调度器
