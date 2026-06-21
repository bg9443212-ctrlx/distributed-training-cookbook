"""
FSDP (Fully Sharded Data Parallel) Training Recipe for AMD ROCm GPUs.

Implements best-practice FSDP patterns including:
- Automatic wrapping with size-based policies
- Mixed-precision with ROCm-compatible bf16
- Activation checkpointing for memory efficiency
- Gradient accumulation with sync control
- Per-parameter lr with weight decay groups
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    BackwardPrefetch,
    CPUOffload,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    transformer_auto_wrap_policy,
    enable_wrap,
    wrap,
)
from torch.distributed.fsdp.fully_sharded_data_parallel import (
    optim_state_dict,
    load_optim_state_dict,
)
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

logger = logging.getLogger(__name__)


@dataclass
class FSDPConfig:
    """Configuration for FSDP training on ROCm GPUs."""

    # Sharding
    sharding_strategy: str = "FULL_SHARD"  # FULL_SHARD, SHARD_GRAD_OP, NO_SHARD, HYBRID_SHARD
    backward_prefetch: str = "BACKWARD_PRE"  # BACKWARD_PRE, BACKWARD_POST
    cpu_offload: bool = False

    # Mixed precision
    param_dtype: str = "bfloat16"  # bfloat16 recommended for MI250/MI300X
    reduce_dtype: str = "bfloat16"
    buffer_dtype: str = "bfloat16"

    # Wrapping
    auto_wrap_policy: str = "size_based"  # size_based or transformer
    min_num_params: int = 1_000_000
    transformer_layer_cls: Optional[str] = None  # e.g. "LlamaDecoderLayer"

    # Memory optimization
    activation_checkpointing: bool = True
    activation_checkpointing_cls: Optional[str] = None

    # Training
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    use_cpu_offload_optimizer: bool = False

    # ROCm-specific
    use_flash_attention: bool = True
    hip_visible_devices: Optional[str] = None

    @property
    def torch_dtype(self) -> torch.dtype:
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[self.param_dtype]

    @property
    def sharding_strategy_enum(self) -> ShardingStrategy:
        return {
            "FULL_SHARD": ShardingStrategy.FULL_SHARD,
            "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
            "NO_SHARD": ShardingStrategy.NO_SHARD,
            "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
        }[self.sharding_strategy]

    @property
    def backward_prefetch_enum(self) -> BackwardPrefetch:
        return {
            "BACKWARD_PRE": BackwardPrefetch.BACKWARD_PRE,
            "BACKWARD_POST": BackwardPrefetch.BACKWARD_POST,
        }[self.backward_prefetch]


class FSDPTrainer:
    """
    Production FSDP trainer for AMD ROCm multi-GPU systems.

    Usage:
        config = FSDPConfig(sharding_strategy="FULL_SHARD", param_dtype="bfloat16")
        trainer = FSDPTrainer(config)
        trainer.setup(model, optimizer_fn, train_dataset, eval_dataset)
        trainer.train(num_epochs=3)
    """

    def __init__(self, config: FSDPConfig | None = None):
        self.config = config or FSDPConfig()
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self._setup_rocm_env()
        self._model: FSDP | None = None
        self._optimizer: torch.optim.Optimizer | None = None
        self._scheduler: Any = None
        self._train_loader: DataLoader | None = None
        self._eval_loader: DataLoader | None = None
        self._scaler: torch.amp.GradScaler | None = None
        self._step_count = 0

    def _setup_rocm_env(self) -> None:
        """Configure ROCm-specific environment variables."""
        if self.config.hip_visible_devices is not None:
            os.environ["HIP_VISIBLE_DEVICES"] = self.config.hip_visible_devices
        # Optimize for MI250/MI300X multi-die architecture
        os.environ.setdefault("HSA_ENABLE_SDMA", "0")
        os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")
        # NCCL tuning for ROCm
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "ib0")
        os.environ.setdefault("NCCL_IB_DISABLE", "0")

    def _init_distributed(self) -> None:
        """Initialize the distributed process group."""
        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend)
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)

    def _get_mixed_precision_policy(self) -> MixedPrecision:
        """Build the FSDP mixed-precision policy."""
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        return MixedPrecision(
            param_dtype=dtype_map[self.config.param_dtype],
            reduce_dtype=dtype_map[self.config.reduce_dtype],
            buffer_dtype=dtype_map[self.config.buffer_dtype],
        )

    def _get_wrap_policy(self, model: nn.Module) -> Callable:
        """Build the auto-wrap policy for FSDP."""
        if self.config.auto_wrap_policy == "transformer":
            if self.config.transformer_layer_cls is None:
                raise ValueError("transformer_layer_cls required for transformer wrap policy")
            # Import dynamically to avoid hard dependency
            import importlib
            parts = self.config.transformer_layer_cls.rsplit(".", 1)
            if len(parts) == 2:
                mod = importlib.import_module(parts[0])
                layer_cls = getattr(mod, parts[1])
            else:
                layer_cls = globals().get(self.config.transformer_layer_cls)
                if layer_cls is None:
                    raise ValueError(f"Cannot find class {self.config.transformer_layer_cls}")
            return transformer_auto_wrap_policy(transformer_layer_cls={layer_cls})
        else:
            return size_based_auto_wrap_policy(min_num_params=self.config.min_num_params)

    def _apply_activation_checkpointing(self, model: nn.Module) -> None:
        """Apply activation checkpointing to reduce memory usage."""
        if not self.config.activation_checkpointing:
            return

        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                checkpoint_wrapper,
                CheckpointImpl,
                apply_activation_checkpointing,
            )

        if self.config.activation_checkpointing_cls:
            import importlib
            parts = self.config.activation_checkpointing_cls.rsplit(".", 1)
            mod = importlib.import_module(parts[0])
            layer_cls = getattr(mod, parts[1])
        else:
            # Default: checkpoint all transformer-style layers
            for name, module in model.named_modules():
                if "Layer" in type(module).__name__ or "Block" in type(module).__name__:
                    layer_cls = type(module)
                    break
            else:
                logger.warning("No checkpointable layers found; skipping activation checkpointing")
                return

        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=checkpoint_wrapper,
            check_fn=lambda submodule: isinstance(submodule, layer_cls),
        )
        logger.info("Applied activation checkpointing to %s layers", layer_cls.__name__)

    def _get_optimizer(
        self,
        model: nn.Module,
        optimizer_fn: Callable | None = None,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> torch.optim.Optimizer:
        """Build optimizer with proper weight decay groups."""
        if optimizer_fn is not None:
            return optimizer_fn(model.parameters())

        # Separate weight-decay and no-decay parameters
        decay_params = []
        no_decay_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or "bias" in name or "norm" in name or "embedding" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    def setup(
        self,
        model: nn.Module,
        optimizer_fn: Callable | None = None,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        batch_size: int = 2,
        num_workers: int = 4,
        max_steps: int = -1,
    ) -> None:
        """Initialize distributed training, wrap model, build data loaders."""
        self._init_distributed()

        # Move model to device
        device = torch.device(f"cuda:{self.local_rank}")
        model = model.to(device=device, dtype=self.config.torch_dtype)

        # Apply activation checkpointing before FSDP wrapping
        self._apply_activation_checkpointing(model)

        # Wrap with FSDP
        mp_policy = self._get_mixed_precision_policy()
        wrap_policy = self._get_wrap_policy(model)

        cpu_offload = CPUOffload(offload_params=True) if self.config.cpu_offload else None

        self._model = FSDP(
            model,
            sharding_strategy=self.config.sharding_strategy_enum,
            mixed_precision=mp_policy,
            auto_wrap_policy=wrap_policy,
            backward_prefetch=self.config.backward_prefetch_enum,
            cpu_offload=cpu_offload,
            device_id=device,
            limit_all_gathers=True,
            use_orig_params=True,  # required for weight decay groups
        )

        if self.rank == 0:
            total_params = sum(p.numel() for p in self._model.parameters())
            logger.info("FSDP model: %d total parameters", total_params)

        # Optimizer & scheduler
        self._optimizer = self._get_optimizer(self._model, optimizer_fn, lr, weight_decay)
        if max_steps > 0:
            self._scheduler = CosineAnnealingLR(self._optimizer, T_max=max_steps, eta_min=lr * 0.1)

        # Data loaders
        if train_dataset is not None:
            sampler = DistributedSampler(train_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=True)
            self._train_loader = DataLoader(
                train_dataset, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True, drop_last=True,
            )
        if eval_dataset is not None:
            eval_sampler = DistributedSampler(eval_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False)
            self._eval_loader = DataLoader(
                eval_dataset, batch_size=batch_size, sampler=eval_sampler,
                num_workers=num_workers, pin_memory=True,
            )

        # GradScaler for fp16 (not needed for bf16)
        if self.config.param_dtype == "float16":
            self._scaler = torch.amp.GradScaler("cuda")

        if self.rank == 0:
            logger.info("FSDP trainer initialized: strategy=%s, mp=%s, world_size=%d",
                        self.config.sharding_strategy, self.config.param_dtype, self.world_size)

    def _train_step(self, batch: dict[str, torch.Tensor]) -> float:
        """Execute a single training step with gradient accumulation."""
        self._model.train()
        batch = {k: v.to(f"cuda:{self.local_rank}") for k, v in batch.items()}

        ctx = torch.amp.autocast("cuda", dtype=self.config.torch_dtype)
        with ctx:
            output = self._model(**batch)
            loss = output.loss / self.config.gradient_accumulation_steps

        if self._scaler:
            self._scaler.scale(loss).backward()
        else:
            loss.backward()

        self._step_count += 1
        if self._step_count % self.config.gradient_accumulation_steps == 0:
            if self._scaler:
                self._scaler.unscale_(self._optimizer)
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), self.config.max_grad_norm)
            if self._scaler:
                self._scaler.step(self._optimizer)
                self._scaler.update()
            else:
                self._optimizer.step()
            if self._scheduler:
                self._scheduler.step()
            self._optimizer.zero_grad(set_to_none=True)

        return loss.item() * self.config.gradient_accumulation_steps

    def train(
        self,
        num_epochs: int = 1,
        max_steps: int = -1,
        log_interval: int = 10,
        eval_interval: int = 500,
        save_interval: int = 1000,
        save_dir: str = "checkpoints",
        callback: Callable[[int, float], None] | None = None,
    ) -> dict[str, list[float]]:
        """
        Run the training loop.

        Returns:
            Dict with 'train_loss' and optionally 'eval_loss' histories.
        """
        if self._train_loader is None:
            raise RuntimeError("No training dataset. Call setup() first.")

        history: dict[str, list[float]] = {"train_loss": [], "eval_loss": []}
        global_step = 0

        for epoch in range(num_epochs):
            self._train_loader.sampler.set_epoch(epoch)
            epoch_loss = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(self._train_loader):
                loss = self._train_step(batch)
                epoch_loss += loss
                num_batches += 1
                global_step += 1

                if self.rank == 0 and global_step % log_interval == 0:
                    avg_loss = epoch_loss / num_batches
                    history["train_loss"].append(avg_loss)
                    logger.info("epoch=%d step=%d loss=%.6f lr=%.2e",
                                epoch, global_step, avg_loss,
                                self._scheduler.get_last_lr()[0] if self._scheduler else 0)
                    if callback:
                        callback(global_step, avg_loss)

                if eval_interval > 0 and global_step % eval_interval == 0 and self._eval_loader is not None:
                    eval_loss = self.evaluate()
                    history["eval_loss"].append(eval_loss)
                    if self.rank == 0:
                        logger.info("eval at step %d: loss=%.6f", global_step, eval_loss)

                if save_interval > 0 and global_step % save_interval == 0:
                    self.save_checkpoint(os.path.join(save_dir, f"step_{global_step}"))

                if 0 < max_steps <= global_step:
                    break

            if 0 < max_steps <= global_step:
                break

        return history

    @torch.no_grad()
    def evaluate(self) -> float:
        """Run evaluation and return average loss."""
        if self._eval_loader is None:
            return 0.0

        self._model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self._eval_loader:
            batch = {k: v.to(f"cuda:{self.local_rank}") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=self.config.torch_dtype):
                output = self._model(**batch)
            total_loss += output.loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        if self.world_size > 1:
            loss_tensor = torch.tensor([avg_loss], device=f"cuda:{self.local_rank}")
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_loss = loss_tensor.item()

        return avg_loss

    def save_checkpoint(self, path: str) -> None:
        """Save a full-state checkpoint (rank 0 only)."""
        os.makedirs(path, exist_ok=True)
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self._model, StateDictType.FULL_STATE_DICT, save_policy):
            state = self._model.state_dict()
        if self.rank == 0:
            torch.save(state, os.path.join(path, "model.pt"))
            logger.info("Saved checkpoint to %s", path)

    def load_checkpoint(self, path: str) -> None:
        """Load a full-state checkpoint."""
        state = torch.load(os.path.join(path, "model.pt"), map_location="cpu")
        load_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(self._model, StateDictType.FULL_STATE_DICT, load_policy):
            self._model.load_state_dict(state)
        if self.rank == 0:
            logger.info("Loaded checkpoint from %s", path)

    def cleanup(self) -> None:
        """Destroy the distributed process group."""
        if dist.is_initialized():
            dist.destroy_process_group()
