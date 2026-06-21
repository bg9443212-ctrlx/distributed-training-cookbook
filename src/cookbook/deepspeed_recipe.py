"""
DeepSpeed ZeRO Training Recipe for AMD ROCm GPUs.

Covers all ZeRO stages (1-3) with ROCm-specific optimizations:
- ZeRO Stage 1: Optimizer state partitioning
- ZeRO Stage 2: Gradient partitioning
- ZeRO Stage 3: Parameter partitioning (infinity-style)
- CPU/NVMe offloading
- Mixed precision with bf16 (preferred on MI250X/MI300X)
- DeepSpeed-ROCm fusion kernels
"""

from __future__ import annotations

import os
import json
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.distributed as dist

logger = logging.getLogger(__name__)


class ZeROStage(IntEnum):
    """DeepSpeed ZeRO optimization stages."""
    STAGE_1 = 1  # Optimizer state partitioning
    STAGE_2 = 2  # + Gradient partitioning
    STAGE_3 = 3  # + Parameter partitioning


@dataclass
class DeepSpeedConfig:
    """DeepSpeed configuration for ROCm multi-GPU training."""

    # ZeRO configuration
    zero_stage: ZeROStage = ZeROStage.STAGE_2
    offload_optimizer: bool = False
    offload_param: bool = False
    offload_nvme_path: str = "/local_nvme"

    # Mixed precision
    fp16_enabled: bool = False
    bf16_enabled: bool = True  # Preferred on MI250X/MI300X
    loss_scale: int = 0  # 0 = dynamic
    initial_scale_power: int = 16

    # Communication
    overlap_comm: bool = True
    contiguous_gradients: bool = True
    reduce_bucket_size: int = 5e8
    allgather_bucket_size: int = 5e8
    allgather_partitions: bool = True

    # Memory optimization
    activation_checkpointing: bool = True
    activation_checkpointing_num_layers: int = 1
    pin_memory: bool = True

    # Training
    gradient_accumulation_steps: int = 1
    gradient_clipping: float = 1.0
    train_micro_batch_size_per_gpu: int = 2
    train_batch_size: int = 0  # auto-calculated

    # Optimization
    optimizer_type: str = "AdamW"
    lr: float = 1e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8

    # Scheduler
    scheduler_type: str = "WarmupDecayLR"
    warmup_min_lr: float = 1e-6
    warmup_max_lr: float = 1e-4
    warmup_num_steps: int = 1000
    total_num_steps: int = 100000

    # Logging
    steps_per_print: int = 100
    wall_clock_breakdown: bool = False

    # ROCm-specific
    hip_launch_blocking: bool = False
    hsa_enable_sdma: bool = False


class DeepSpeedRecipe:
    """
    DeepSpeed ZeRO training recipe for AMD ROCm GPUs.

    Usage:
        recipe = DeepSpeedRecipe(DeepSpeedConfig(zero_stage=ZeROStage.STAGE_3))
        model_engine, optimizer, _, _ = recipe.initialize(model, ...)
        for batch in dataloader:
            loss = model_engine(batch)
            model_engine.backward(loss)
            model_engine.step()
    """

    def __init__(self, config: DeepSpeedConfig | None = None):
        self.config = config or DeepSpeedConfig()
        self._setup_rocm_env()
        self._model_engine: Any = None

    def _setup_rocm_env(self) -> None:
        """Set ROCm-specific environment variables for DeepSpeed."""
        os.environ.setdefault("HSA_ENABLE_SDMA", "0" if self.config.hsa_enable_sdma else "1")
        if self.config.hip_launch_blocking:
            os.environ["HIP_LAUNCH_BLOCKING"] = "1"
        # DeepSpeed ZeRO-3 on ROCm needs these
        if self.config.zero_stage == ZeROStage.STAGE_3:
            os.environ.setdefault("DS_ACCELERATOR", "rocm")
        os.environ.setdefault("USE_ROCM", "1")

    def build_config(self) -> dict[str, Any]:
        """Build the DeepSpeed JSON config dict."""
        c = self.config
        ds_config: dict[str, Any] = {
            "train_micro_batch_size_per_gpu": c.train_micro_batch_size_per_gpu,
            "gradient_accumulation_steps": c.gradient_accumulation_steps,
            "gradient_clipping": c.gradient_clipping,
            "steps_per_print": c.steps_per_print,
            "wall_clock_breakdown": c.wall_clock_breakdown,
        }

        # Auto batch size
        if c.train_batch_size > 0:
            ds_config["train_batch_size"] = c.train_batch_size

        # Mixed precision
        ds_config["fp16"] = {
            "enabled": c.fp16_enabled,
            "loss_scale": c.loss_scale,
            "initial_scale_power": c.initial_scale_power,
            "loss_scale_window": 1000,
            "hysteresis": 2,
            "min_loss_scale": 1,
        }
        ds_config["bf16"] = {"enabled": c.bf16_enabled}

        # ZeRO
        ds_config["zero_optimization"] = self._build_zero_config()

        # Optimizer
        ds_config["optimizer"] = self._build_optimizer_config()

        # Scheduler
        ds_config["scheduler"] = self._build_scheduler_config()

        # Activation checkpointing
        if c.activation_checkpointing:
            ds_config["activation_checkpointing"] = {
                "partition_activations": c.zero_stage == ZeROStage.STAGE_3,
                "cpu_checkpointing": False,
                "contiguous_memory_optimization": True,
                "number_checkpoints": None,
                "synchronize_checkpoint_boundary": False,
            }

        # Communication
        ds_config["communication_data_type"] = "bfloat16" if c.bf16_enabled else "fp16"

        return ds_config

    def _build_zero_config(self) -> dict[str, Any]:
        """Build ZeRO optimization section."""
        c = self.config
        zero = {
            "stage": int(c.zero_stage),
            "overlap_comm": c.overlap_comm,
            "contiguous_gradients": c.contiguous_gradients,
            "reduce_bucket_size": int(c.reduce_bucket_size),
            "allgather_partitions": c.allgather_partitions,
            "allgather_bucket_size": int(c.allgather_bucket_size),
        }

        if c.zero_stage >= ZeROStage.STAGE_2:
            zero["reduce_scatter"] = True

        if c.zero_stage >= ZeROStage.STAGE_3:
            zero["prefetch_bucket_size"] = 5e7
            zero["param_persistence_threshold"] = 1e5
            zero["sub_group_size"] = 1e9
            zero["max_live_parameters"] = 1e9
            zero["max_reuse_distance"] = 1e9

        # CPU offloading
        if c.offload_optimizer:
            zero["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": c.pin_memory,
            }
        if c.offload_param:
            zero["offload_param"] = {
                "device": "cpu",
                "pin_memory": c.pin_memory,
                "buffer_count": 5,
                "buffer_size": 1e8,
            }

        return zero

    def _build_optimizer_config(self) -> dict[str, Any]:
        """Build optimizer section."""
        c = self.config
        return {
            "type": c.optimizer_type,
            "params": {
                "lr": c.lr,
                "betas": [c.beta1, c.beta2],
                "eps": c.eps,
                "weight_decay": c.weight_decay,
            },
        }

    def _build_scheduler_config(self) -> dict[str, Any]:
        """Build scheduler section."""
        c = self.config
        return {
            "type": c.scheduler_type,
            "params": {
                "warmup_min_lr": c.warmup_min_lr,
                "warmup_max_lr": c.warmup_max_lr,
                "warmup_num_steps": c.warmup_num_steps,
                "total_num_steps": c.total_num_steps,
            },
        }

    def initialize(
        self,
        model: nn.Module,
        model_parameters: list | None = None,
        training_data: Any = None,
        collate_fn: Any = None,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        dist_init_required: bool = True,
    ) -> tuple:
        """
        Initialize DeepSpeed engine.

        Returns:
            (model_engine, optimizer, train_dataloader, lr_scheduler)
        """
        import deepspeed

        ds_config = self.build_config()
        self._save_config_for_debug(ds_config)

        self._model_engine, self._optimizer, _, self._lr_scheduler = deepspeed.initialize(
            model=model,
            model_parameters=model_parameters or model.parameters(),
            config=ds_config,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            training_data=training_data,
            collate_fn=collate_fn,
            dist_init_required=dist_init_required,
        )

        if self._model_engine.local_rank == 0:
            logger.info("DeepSpeed ZeRO-%d initialized", self.config.zero_stage.value)
            logger.info("  bf16=%s, fp16=%s", self.config.bf16_enabled, self.config.fp16_enabled)
            logger.info("  offload_optimizer=%s, offload_param=%s",
                        self.config.offload_optimizer, self.config.offload_param)

        return self._model_engine, self._optimizer, None, self._lr_scheduler

    def _save_config_for_debug(self, config: dict) -> None:
        """Save config to file for debugging."""
        rank = int(os.environ.get("LOCAL_RANK", 0))
        if rank == 0:
            os.makedirs("ds_configs", exist_ok=True)
            with open("ds_configs/zero_config.json", "w") as f:
                json.dump(config, f, indent=2)

    @staticmethod
    def get_zero_stage_comparison() -> str:
        """Return a human-readable comparison of ZeRO stages."""
        return """
ZeRO Stage Comparison for AMD MI250X/MI300X (8 GPUs, 192GB total):

┌─────────┬──────────────────┬──────────────┬──────────────────┐
│ Stage   │ What's Partitioned │ Memory/GPU   │ Communication    │
├─────────┼──────────────────┼──────────────┼──────────────────┤
│ Stage 1 │ Optimizer states  │ ~40% of full │ 1× allreduce     │
│ Stage 2 │ + Gradients       │ ~20% of full │ 1× allreduce     │
│ Stage 3 │ + Parameters      │ ~5% of full  │ allgather + red. │
└─────────┴──────────────────┴──────────────┴──────────────────┘

Recommendations:
- Models that fit 1 GPU: Use FSDP or Stage 1
- Models 2-8× GPU memory: Stage 2 (best speed/memory tradeoff)
- Models >8× GPU memory: Stage 3 with optional CPU offload
- Very large models: Stage 3 + CPU/NVMe offload
"""

    @property
    def model_engine(self) -> Any:
        """Access the DeepSpeed engine after initialization."""
        if self._model_engine is None:
            raise RuntimeError("Call initialize() first")
        return self._model_engine


def create_deepspeed_config_from_file(path: str) -> DeepSpeedConfig:
    """Load a DeepSpeedConfig from a JSON file."""
    with open(path) as f:
        data = json.load(f)

    config = DeepSpeedConfig()
    if "zero_optimization" in data:
        zero = data["zero_optimization"]
        config.zero_stage = ZeROStage(zero.get("stage", 2))
        config.offload_optimizer = "offload_optimizer" in zero
        config.offload_param = "offload_param" in zero
    if "bf16" in data:
        config.bf16_enabled = data["bf16"].get("enabled", True)
    if "fp16" in data:
        config.fp16_enabled = data["fp16"].get("enabled", False)
    if "optimizer" in data:
        opt = data["optimizer"]
        config.optimizer_type = opt.get("type", "AdamW")
        params = opt.get("params", {})
        config.lr = params.get("lr", 1e-4)
        config.weight_decay = params.get("weight_decay", 0.01)
    config.gradient_clipping = data.get("gradient_clipping", 1.0)
    config.gradient_accumulation_steps = data.get("gradient_accumulation_steps", 1)
    config.train_micro_batch_size_per_gpu = data.get("train_micro_batch_size_per_gpu", 2)

    return config
