"""
Scaling Benchmark for Distributed Training on AMD ROCm GPUs.

Measures throughput (tokens/sec), scaling efficiency, and memory usage
across different parallelism strategies and GPU counts.

Usage:
    # Single benchmark
    torchrun --nproc_per_node=8 benchmarks/scaling_bench.py \
        --model_size 7b --strategy fsdp --num_steps 50

    # Sweep all strategies
    torchrun --nproc_per_node=8 benchmarks/scaling_bench.py \
        --sweep --model_size 7b --num_steps 50

    # Multi-GPU scaling test
    for gpus in 1 2 4 8; do
        torchrun --nproc_per_node=$gpus benchmarks/scaling_bench.py \
            --model_size 7b --strategy fsdp --num_steps 20 --output scaling_results
    done
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ─── Model Definitions ────────────────────────────────────────────────────

@dataclass
class ModelSpec:
    """Specification for a benchmark model."""
    hidden_size: int
    num_layers: int
    num_heads: int
    ffn_size: int
    vocab_size: int = 32000
    seq_len: int = 2048
    description: str = ""


MODEL_SPECS = {
    "1b": ModelSpec(2048, 22, 16, 5632, description="~1B params"),
    "3b": ModelSpec(32000, 26, 32, 8640, description="~3B params"),
    "7b": ModelSpec(4096, 32, 32, 11008, description="~7B params"),
    "13b": ModelSpec(5120, 40, 40, 13824, description="~13B params"),
    "30b": ModelSpec(6656, 60, 52, 17920, description="~30B params"),
    "65b": ModelSpec(8192, 80, 64, 22016, description="~65B params"),
}


class TransformerBlock(nn.Module):
    """Standard transformer block for benchmarking."""

    def __init__(self, hidden_size: int, num_heads: int, ffn_size: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ffn_size),
            nn.SiLU(),
            nn.Linear(ffn_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        # Causal mask
        S = h.size(1)
        mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        h, _ = self.attn(h, h, h, attn_mask=mask)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x


class BenchmarkModel(nn.Module):
    """A realistic transformer model for benchmarking."""

    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.hidden_size)
        self.pos_emb = nn.Embedding(spec.seq_len, spec.hidden_size)
        self.layers = nn.ModuleList([
            TransformerBlock(spec.hidden_size, spec.num_heads, spec.ffn_size)
            for _ in range(spec.num_layers)
        ])
        self.norm = nn.LayerNorm(spec.hidden_size)
        self.lm_head = nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)

        # Count params
        self.num_params = sum(p.numel() for p in self.parameters())
        logger.info("Model: %d parameters (%.2f B)", self.num_params, self.num_params / 1e9)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs):
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return type("Output", (), {"loss": loss, "logits": logits})()


# ─── Benchmark Runner ──────────────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    model_size: str
    strategy: str
    num_gpus: int
    num_params: int
    batch_size: int
    seq_len: int
    grad_accum: int
    num_steps: int
    avg_step_time_ms: float
    throughput_tokens_per_sec: float
    mfu_pct: float  # Model FLOPs Utilization
    peak_memory_gb: float
    scaling_efficiency: float = 0.0


def get_gpu_flops() -> float:
    """Estimate peak bf16 TFLOPS for the current GPU."""
    if not torch.cuda.is_available():
        return 0.0
    name = torch.cuda.get_device_name(0).lower()
    # Approximate bf16 TFLOPS for common AMD GPUs
    if "mi300x" in name:
        return 1300.0  # ~1.3 PFLOPS bf16
    if "mi250x" in name:
        return 383.0   # per GCD
    if "mi250" in name:
        return 362.0
    if "mi210" in name:
        return 181.0
    if "a100" in name:
        return 312.0
    if "h100" in name:
        return 990.0
    return 100.0  # conservative fallback


def run_benchmark(
    spec: ModelSpec,
    strategy: str,
    num_steps: int,
    batch_size: int,
    grad_accum: int,
    log_interval: int = 5,
) -> BenchmarkResult:
    """Run a single benchmark configuration."""
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    # Create model
    model = BenchmarkModel(spec).to(device)

    # Setup based on strategy
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))

    if strategy == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

        mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
        model = FSDP(
            model,
            mixed_precision=mp,
            auto_wrap_policy=size_based_auto_wrap_policy(min_num_params=1_000_000),
            device_id=device,
            use_orig_params=True,
        )

    elif strategy == "ddp":
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    elif strategy == "none":
        pass  # single GPU

    # Synthetic data
    def make_batch():
        return {
            "input_ids": torch.randint(0, spec.vocab_size, (batch_size, spec.seq_len), device=device),
            "labels": torch.randint(0, spec.vocab_size, (batch_size, spec.seq_len), device=device),
        }

    # Warmup
    model.train()
    for _ in range(3):
        batch = make_batch()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            output = model(**batch)
        if output.loss is not None:
            output.loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    # Benchmark
    step_times = []
    for step in range(num_steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        for _ in range(grad_accum):
            batch = make_batch()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch)
            if output.loss is not None:
                output.loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        t1 = time.perf_counter()
        step_times.append(t1 - t0)

        if (step + 1) % log_interval == 0 and rank == 0:
            avg_ms = sum(step_times[-log_interval:]) / log_interval * 1000
            logger.info("  step %d/%d: %.1f ms/step", step + 1, num_steps, avg_ms)

    # Compute metrics
    active_times = step_times[5:] if len(step_times) > 5 else step_times
    avg_step_time = sum(active_times) / len(active_times)

    total_tokens = batch_size * spec.seq_len * grad_accum * world_size
    throughput = total_tokens / avg_step_time

    # MFU estimate (approximate: 6 * params * tokens for fwd+bwd)
    flops_per_step = 6 * model.num_params * batch_size * spec.seq_len * grad_accum
    actual_flops = flops_per_step / avg_step_time
    gpu_peak = get_gpu_flops() * 1e12  # TFLOPS to FLOPS
    mfu = (actual_flops / (gpu_peak * world_size)) * 100

    peak_mem = torch.cuda.max_memory_allocated(device) / 1e9

    return BenchmarkResult(
        model_size=spec.description,
        strategy=strategy,
        num_gpus=world_size,
        num_params=model.num_params,
        batch_size=batch_size,
        seq_len=spec.seq_len,
        grad_accum=grad_accum,
        num_steps=num_steps,
        avg_step_time_ms=avg_step_time * 1000,
        throughput_tokens_per_sec=throughput,
        mfu_pct=mfu,
        peak_memory_gb=peak_mem,
    )


def save_results(results: list[BenchmarkResult], output_dir: str):
    """Save benchmark results as JSON and a markdown table."""
    os.makedirs(output_dir, exist_ok=True)

    data = []
    for r in results:
        data.append({
            "model_size": r.model_size,
            "strategy": r.strategy,
            "num_gpus": r.num_gpus,
            "num_params": r.num_params,
            "batch_size": r.batch_size,
            "seq_len": r.seq_len,
            "grad_accum": r.grad_accum,
            "num_steps": r.num_steps,
            "avg_step_time_ms": round(r.avg_step_time_ms, 1),
            "throughput_tokens_per_sec": round(r.throughput_tokens_per_sec, 0),
            "mfu_pct": round(r.mfu_pct, 1),
            "peak_memory_gb": round(r.peak_memory_gb, 2),
            "scaling_efficiency_pct": round(r.scaling_efficiency, 1),
        })

    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)

    # Markdown table
    md_path = os.path.join(output_dir, "results.md")
    with open(md_path, "w") as f:
        f.write("# Distributed Training Scaling Benchmarks\n\n")
        f.write(f"**GPU**: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}\n")
        f.write(f"**PyTorch**: {torch.__version__}\n")
        f.write(f"**ROCm**: {torch.version.hip if hasattr(torch.version, 'hip') else 'N/A'}\n\n")

        headers = ["Model", "Strategy", "GPUs", "Step (ms)", "Tokens/s", "MFU %", "Mem (GB)"]
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")

        for r in results:
            row = [
                r.model_size, r.strategy, str(r.num_gpus),
                f"{r.avg_step_time_ms:.0f}", f"{r.throughput_tokens_per_sec:,.0f}",
                f"{r.mfu_pct:.1f}", f"{r.peak_memory_gb:.1f}",
            ]
            f.write("| " + " | ".join(row) + " |\n")

    logger.info("Results saved to %s and %s", json_path, md_path)


def main():
    parser = argparse.ArgumentParser(description="Distributed Training Scaling Benchmark")
    parser.add_argument("--model_size", type=str, default="7b", choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--strategy", type=str, default="fsdp", choices=["fsdp", "ddp", "none"])
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--sweep", action="store_true", help="Sweep all strategies")
    parser.add_argument("--output", type=str, default="benchmark_results")
    parser.add_argument("--log_interval", type=int, default=5)
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    spec = MODEL_SPECS[args.model_size]

    if rank == 0:
        logger.info("Benchmark: %s (%s) on %d GPUs", args.model_size, spec.description,
                     int(os.environ.get("WORLD_SIZE", 1)))

    strategies = ["fsdp", "ddp", "none"] if args.sweep else [args.strategy]
    results = []

    for strat in strategies:
        if rank == 0:
            logger.info("Running strategy: %s", strat)

        try:
            result = run_benchmark(spec, strat, args.num_steps, args.batch_size, args.grad_accum, args.log_interval)
            results.append(result)

            if rank == 0:
                logger.info(
                    "  Result: %.1f ms/step | %.0f tok/s | %.1f%% MFU | %.1f GB peak",
                    result.avg_step_time_ms,
                    result.throughput_tokens_per_sec,
                    result.mfu_pct,
                    result.peak_memory_gb,
                )
        except Exception as e:
            logger.error("Strategy %s failed: %s", strat, e)

        torch.cuda.empty_cache()

    if rank == 0 and results:
        save_results(results, args.output)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
