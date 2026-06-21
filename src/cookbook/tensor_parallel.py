"""
Tensor Parallelism Recipe for AMD ROCm GPUs.

Implements tensor parallel (TP) training/inference for large transformer models:
- Column-parallel and row-parallel linear layers
- Tensor-parallel embedding
- Sequence parallelism for normalization layers
- Communication: all-reduce for forward/backward
- Integration with Megatron-LM style parallelism
"""

from __future__ import annotations

import os
import math
import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parameter import Parameter

logger = logging.getLogger(__name__)


@dataclass
class TPConfig:
    """Configuration for tensor parallelism."""
    tensor_parallel_size: int = 2
    sequence_parallel: bool = True
    gather_output: bool = True
    init_method_std: float = 0.02


# ─── Tensor Parallel Primitives ─────────────────────────────────────────────

def _get_tp_group() -> dist.ProcessGroup:
    """Get or create the tensor parallel process group."""
    if not hasattr(_get_tp_group, "_group") or _get_tp_group._group is None:
        rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        # Create a group for TP (simplified: all ranks in TP group)
        _get_tp_group._group = dist.new_group(list_range(world_size))
    return _get_tp_group._group


def _set_tp_group(group: dist.ProcessGroup) -> None:
    """Set the tensor parallel process group externally."""
    _get_tp_group._group = group


def _get_tp_rank() -> int:
    group = _get_tp_group()
    return group.rank()


def _get_tp_world_size() -> int:
    group = _get_tp_group()
    return group.size()


# ─── Column-Parallel Linear ────────────────────────────────────────────────

class ColumnParallelLinear(nn.Module):
    """
    Linear layer with column parallelism (split output dimension across TP ranks).

    Y = XA where A is split column-wise: A = [A_1, A_2, ..., A_n]
    Each rank computes Y_i = XA_i
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gather_output: bool = True,
        init_method_std: float = 0.02,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.tp_size = _get_tp_world_size()
        self.tp_rank = _get_tp_rank()
        self.gather_output = gather_output
        self.sequence_parallel = sequence_parallel

        assert out_features % self.tp_size == 0, \
            f"out_features ({out_features}) must be divisible by TP size ({self.tp_size})"

        self.in_features = in_features
        self.out_features = out_features
        self.out_features_per_partition = out_features // self.tp_size

        self.weight = Parameter(
            torch.empty(self.out_features_per_partition, in_features)
        )
        if bias:
            self.bias = Parameter(torch.empty(self.out_features_per_partition))
        else:
            self.register_parameter("bias", None)

        self._init_weights(init_method_std)

    def _init_weights(self, std: float) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # For sequence parallelism, gather input along sequence dim
        if self.sequence_parallel:
            x = _gather_along_first_dim(x, _get_tp_group())

        output = F.linear(x, self.weight, self.bias)

        if self.gather_output:
            output = _gather_along_last_dim(output, _get_tp_group())

        return output


# ─── Row-Parallel Linear ───────────────────────────────────────────────────

class RowParallelLinear(nn.Module):
    """
    Linear layer with row parallelism (split input dimension across TP ranks).

    Y = XA where X is split row-wise: X = [X_1, X_2, ..., X_n]
    Each rank computes partial Y_i = X_i A_i
    Final Y = sum(Y_i) via all-reduce
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        init_method_std: float = 0.02,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.tp_size = _get_tp_world_size()
        self.tp_rank = _get_tp_rank()
        self.input_is_parallel = input_is_parallel
        self.sequence_parallel = sequence_parallel

        assert in_features % self.tp_size == 0, \
            f"in_features ({in_features}) must be divisible by TP size ({self.tp_size})"

        self.in_features = in_features
        self.out_features = out_features
        self.in_features_per_partition = in_features // self.tp_size

        self.weight = Parameter(
            torch.empty(out_features, self.in_features_per_partition)
        )
        if bias:
            self.bias = Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self._init_weights(init_method_std)

    def _init_weights(self, std: float) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.input_is_parallel:
            x = _split_along_last_dim(x, _get_tp_group())

        output = F.linear(x, self.weight, self.bias)

        # All-reduce partial results across TP ranks
        if self.sequence_parallel:
            output = _reduce_scatter_along_first_dim(output, _get_tp_group())
        else:
            dist.all_reduce(output, op=dist.ReduceOp.SUM, group=_get_tp_group())

        return output


# ─── Tensor Parallel Embedding ─────────────────────────────────────────────

class TensorParallelEmbedding(nn.Module):
    """Embedding layer with vocabulary partitioned across TP ranks."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        init_method_std: float = 0.02,
    ):
        super().__init__()
        self.tp_size = _get_tp_world_size()
        self.tp_rank = _get_tp_rank()

        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = num_embeddings // self.tp_size
        self.vocab_start_idx = self.tp_rank * self.num_embeddings_per_partition
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.embedding_dim = embedding_dim

        self.weight = Parameter(
            torch.empty(self.num_embeddings_per_partition, embedding_dim)
        )
        nn.init.normal_(self.weight, mean=0.0, std=init_method_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mask out tokens not in this partition
        mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
        local_x = (x - self.vocab_start_idx) * mask

        out = F.embedding(local_x, self.weight, padding_idx=None)
        out = out * mask.unsqueeze(-1).to(out.dtype)

        # All-reduce across TP ranks
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=_get_tp_group())
        return out


# ─── Tensor Parallel Attention ─────────────────────────────────────────────

class TensorParallelAttention(nn.Module):
    """
    Multi-head attention with tensor parallelism.

    Q, K, V projections use column parallelism.
    Output projection uses row parallelism.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.tp_size = _get_tp_world_size()
        assert num_heads % self.tp_size == 0, \
            f"num_heads ({num_heads}) must be divisible by TP size ({self.tp_size})"

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_heads_per_partition = num_heads // self.tp_size
        self.head_dim = hidden_size // num_heads
        self.sequence_parallel = sequence_parallel

        self.qkv = ColumnParallelLinear(
            hidden_size, 3 * hidden_size, bias=False,
            gather_output=False, sequence_parallel=sequence_parallel,
        )
        self.out_proj = RowParallelLinear(
            hidden_size, hidden_size, bias=False,
            input_is_parallel=True, sequence_parallel=sequence_parallel,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        # QKV projection (column parallel, no gather)
        qkv = self.qkv(x)  # [B, S, 3*H_local]
        qkv = qkv.reshape(B, S, 3, self.num_heads_per_partition, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, S, H_local, D]

        # Transpose for attention: [B, H_local, S, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attention_mask is not None:
            attn = attn + attention_mask

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # [B, H_local, S, D] -> [B, S, H_local*D]
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, S, self.num_heads_per_partition * self.head_dim)

        # Output projection (row parallel, all-reduce inside)
        out = self.out_proj(out)
        return out


# ─── Tensor Parallel MLP ──────────────────────────────────────────────────

class TensorParallelMLP(nn.Module):
    """MLP with tensor parallelism. Gate/up are column-parallel, down is row-parallel."""

    def __init__(
        self,
        hidden_size: int,
        ffn_size: int,
        activation: str = "silu",
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.gate_proj = ColumnParallelLinear(
            hidden_size, ffn_size, bias=False,
            gather_output=False, sequence_parallel=sequence_parallel,
        )
        self.up_proj = ColumnParallelLinear(
            hidden_size, ffn_size, bias=False,
            gather_output=False, sequence_parallel=sequence_parallel,
        )
        self.down_proj = RowParallelLinear(
            ffn_size, hidden_size, bias=False,
            input_is_parallel=True, sequence_parallel=sequence_parallel,
        )
        self.act_fn = F.silu if activation == "silu" else F.gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


# ─── Communication Helpers ─────────────────────────────────────────────────

def _gather_along_last_dim(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Gather tensors along the last dimension across TP ranks."""
    world_size = group.size()
    rank = group.rank()

    # All-gather along last dim
    tensor_list = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(tensor_list, x.contiguous(), group=group)
    return torch.cat(tensor_list, dim=-1)


def _gather_along_first_dim(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Gather tensors along the first (sequence) dimension."""
    world_size = group.size()
    tensor_list = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(tensor_list, x.contiguous(), group=group)
    return torch.cat(tensor_list, dim=0)


def _split_along_last_dim(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Split tensor along last dimension and return this rank's shard."""
    world_size = group.size()
    rank = group.rank()
    dim_size = x.size(-1)
    assert dim_size % world_size == 0
    shard_size = dim_size // world_size
    return x[..., rank * shard_size : (rank + 1) * shard_size]


def _reduce_scatter_along_first_dim(
    x: torch.Tensor, group: dist.ProcessGroup
) -> torch.Tensor:
    """Reduce-scatter along the first (sequence) dimension."""
    world_size = group.size()
    dim_size = x.size(0)
    assert dim_size % world_size == 0
    output = torch.empty(
        dim_size // world_size, *x.shape[1:], dtype=x.dtype, device=x.device
    )
    dist.reduce_scatter(output, list(x.chunk(world_size, dim=0)), op=dist.ReduceOp.SUM, group=group)
    return output


# ─── High-Level Trainer ───────────────────────────────────────────────────

class TensorParallelTrainer:
    """
    High-level trainer for tensor-parallel models.

    Usage:
        config = TPConfig(tensor_parallel_size=4)
        trainer = TensorParallelTrainer(config)
        trainer.setup(model, dataset)
        trainer.train()
    """

    def __init__(self, config: TPConfig | None = None):
        self.config = config or TPConfig()
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

    def setup(
        self,
        model: nn.Module,
        train_dataset: Any = None,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        batch_size: int = 2,
    ) -> None:
        """Initialize distributed and move model to device."""
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        torch.cuda.set_device(self.local_rank)

        # Create TP group
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        if world_size > 1:
            tp_group = dist.new_group(list(range(min(self.config.tensor_parallel_size, world_size))))
            _set_tp_group(tp_group)

        self.device = torch.device(f"cuda:{self.local_rank}")
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95)
        )

    def train_step(self, batch: dict[str, torch.Tensor]) -> float:
        self.model.train()
        batch = {k: v.to(self.device) for k, v in batch.items()}
        output = self.model(**batch)
        loss = output.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return loss.item()

    def train(self, dataloader: Any, num_epochs: int = 1, log_interval: int = 10) -> None:
        for epoch in range(num_epochs):
            for step, batch in enumerate(dataloader):
                loss = self.train_step(batch)
                if (step + 1) % log_interval == 0 and self.rank == 0:
                    logger.info("epoch=%d step=%d loss=%.6f", epoch, step + 1, loss)
