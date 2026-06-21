"""
ROCm Profiling Integration for Distributed Training.

Provides wrappers around ROCm's profiling tools:
- rocprof for kernel-level profiling
- roctracer for API tracing
- torch.profiler integration with ROCm activity sources
- Memory tracking across multi-GPU setups
"""

from __future__ import annotations

import os
import json
import time
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)


@dataclass
class ProfilerConfig:
    """Configuration for ROCm profiling."""
    enabled: bool = True
    output_dir: str = "profiler_output"

    # PyTorch profiler activities
    record_shapes: bool = True
    profile_memory: bool = True
    with_stack: bool = False
    with_flops: bool = True

    # Schedule
    warmup_steps: int = 5
    active_steps: int = 10
    repeat: int = 1

    # ROCm-specific
    use_roctracer: bool = True
    use_rocprof: bool = False
    rocm_metrics: list[str] = field(default_factory=lambda: [
        "SQ_WAVES",
        "SQ_INSTS",
        "FETCH_SIZE",
        "WRITE_SIZE",
        "L2_CACHE_HIT",
        "MEM_UNIT_STALL",
    ])

    # Memory snapshot
    trace_memory: bool = True
    memory_snapshot_steps: int = 5


class ROCmProfiler:
    """
    Profiling wrapper for distributed training on ROCm GPUs.

    Combines PyTorch's built-in profiler with ROCm-specific tools
    for kernel-level insights on MI250X/MI300X.

    Usage:
        profiler = ROCmProfiler(ProfilerConfig(warmup_steps=5, active_steps=20))
        with profiler.profile():
            for step, batch in enumerate(dataloader):
                loss = train_step(batch)
                profiler.step()
        profiler.export_chrome_trace("trace.json")
    """

    def __init__(self, config: ProfilerConfig | None = None):
        self.config = config or ProfilerConfig()
        self.rank = int(os.environ.get("LOCAL_RANK", 0))
        self._step_count = 0
        self._profiler: torch.profiler.profile | None = None
        self._memory_timeline: list[dict[str, Any]] = []
        self._step_times: list[float] = []
        self._throughput_samples: list[float] = []
        self._start_time: float = 0

        os.makedirs(self.config.output_dir, exist_ok=True)

    def _build_schedule(self) -> Callable:
        """Build the profiler schedule."""
        return torch.profiler.schedule(
            wait=0,
            warmup=self.config.warmup_steps,
            active=self.config.active_steps,
            repeat=self.config.repeat,
        )

    def _get_activities(self) -> list:
        """Get profiler activities (CPU + GPU)."""
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        return activities

    @contextmanager
    def profile(self):
        """
        Context manager for profiling a training section.

        Usage:
            with profiler.profile():
                for batch in dataloader:
                    train_step(batch)
                    profiler.step()
        """
        if not self.config.enabled:
            yield
            return

        activities = self._get_activities()
        schedule = self._build_schedule()

        with torch.profiler.profile(
            activities=activities,
            schedule=schedule,
            record_shapes=self.config.record_shapes,
            profile_memory=self.config.profile_memory,
            with_stack=self.config.with_stack,
            with_flops=self.config.with_flops,
            on_trace_ready=self._on_trace_ready,
        ) as prof:
            self._profiler = prof
            self._start_time = time.monotonic()
            yield prof

        self._finalize()

    def step(self) -> None:
        """Advance the profiler by one step. Call after each training step."""
        self._step_count += 1
        now = time.monotonic()

        if self._step_count > 1:
            step_time = now - (self._last_step_time or now)
            self._step_times.append(step_time)
        self._last_step_time = now

        # Memory snapshot
        if (self.config.trace_memory and
            self._step_count % self.config.memory_snapshot_steps == 0 and
            torch.cuda.is_available()):
            self._record_memory()

        if self._profiler is not None:
            self._profiler.step()

    def _record_memory(self) -> None:
        """Record GPU memory usage for all devices."""
        entry = {"step": self._step_count, "devices": {}}
        for device_id in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(device_id)
            reserved = torch.cuda.memory_reserved(device_id)
            max_allocated = torch.cuda.max_memory_allocated(device_id)
            entry["devices"][f"gpu_{device_id}"] = {
                "allocated_mb": allocated / 1e6,
                "reserved_mb": reserved / 1e6,
                "max_allocated_mb": max_allocated / 1e6,
            }
        self._memory_timeline.append(entry)

    def _on_trace_ready(self, prof: torch.profiler.profile) -> None:
        """Called when a trace is ready for export."""
        suffix = f"_rank{self.rank}"
        chrome_path = os.path.join(self.config.output_dir, f"trace{suffix}.json")
        prof.export_chrome_trace(chrome_path)
        logger.info("Chrome trace exported to %s", chrome_path)

    def _finalize(self) -> None:
        """Export all collected profiling data."""
        self._export_summary()
        self._export_memory_timeline()
        self._export_throughput()
        if self.config.use_roctracer:
            self._check_roctracer_data()

    def _export_summary(self) -> None:
        """Export a text summary of profiling results."""
        if self._profiler is None:
            return

        summary_path = os.path.join(self.config.output_dir, f"summary_rank{self.rank}.txt")

        with open(summary_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write(f"ROCm Profiling Summary - Rank {self.rank}\n")
            f.write("=" * 80 + "\n\n")

            # Top operators by GPU time
            f.write("## Top 20 GPU Operations (by CUDA time)\n\n")
            try:
                table = self._profiler.key_averages().table(
                    sort_by="cuda_time_total", row_limit=20
                )
                f.write(table)
            except Exception:
                f.write("(No CUDA kernel data available)\n")

            f.write("\n\n## Top 20 Operations (by CPU time)\n\n")
            try:
                table = self._profiler.key_averages().table(
                    sort_by="cpu_time_total", row_limit=20
                )
                f.write(table)
            except Exception:
                f.write("(No CPU data available)\n")

            # Memory summary
            f.write("\n\n## Memory Summary\n\n")
            if torch.cuda.is_available():
                for device_id in range(torch.cuda.device_count()):
                    f.write(f"GPU {device_id}:\n")
                    f.write(f"  Peak allocated: {torch.cuda.max_memory_allocated(device_id) / 1e9:.2f} GB\n")
                    f.write(f"  Peak reserved:  {torch.cuda.max_memory_reserved(device_id) / 1e9:.2f} GB\n")

        logger.info("Summary exported to %s", summary_path)

    def _export_memory_timeline(self) -> None:
        """Export memory usage timeline as JSON."""
        if not self._memory_timeline:
            return
        path = os.path.join(self.config.output_dir, f"memory_timeline_rank{self.rank}.json")
        with open(path, "w") as f:
            json.dump(self._memory_timeline, f, indent=2)
        logger.info("Memory timeline exported to %s", path)

    def _export_throughput(self) -> None:
        """Export throughput metrics."""
        if not self._step_times:
            return

        import statistics
        path = os.path.join(self.config.output_dir, f"throughput_rank{self.rank}.json")

        step_times_ms = [t * 1000 for t in self._step_times]
        active_times = step_times_ms[self.config.warmup_steps:]

        metrics = {
            "total_steps": self._step_count,
            "total_time_sec": sum(self._step_times),
            "active_steps": len(active_times),
            "step_time_ms": {
                "mean": statistics.mean(active_times) if active_times else 0,
                "median": statistics.median(active_times) if active_times else 0,
                "p50": sorted(active_times)[len(active_times) // 2] if active_times else 0,
                "p90": sorted(active_times)[int(len(active_times) * 0.9)] if active_times else 0,
                "p99": sorted(active_times)[int(len(active_times) * 0.99)] if active_times else 0,
                "min": min(active_times) if active_times else 0,
                "max": max(active_times) if active_times else 0,
            },
        }

        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Throughput metrics exported to %s", path)

    def _check_roctracer_data(self) -> None:
        """Check if ROCm tracer produced output."""
        roctracer_dir = os.path.join(self.config.output_dir, "roctracer")
        if os.path.exists(roctracer_dir):
            logger.info("ROCTracer data found at %s", roctracer_dir)

    def get_summary(self) -> dict[str, Any]:
        """Return a summary dict of all profiling results."""
        return {
            "total_steps": self._step_count,
            "step_times": self._step_times,
            "memory_timeline": self._memory_timeline,
            "config": {
                "warmup_steps": self.config.warmup_steps,
                "active_steps": self.config.active_steps,
            },
        }

    @staticmethod
    def launch_rocprof(
        command: str,
        metrics: list[str] | None = None,
        output_dir: str = "rocprof_output",
    ) -> subprocess.CompletedProcess:
        """
        Launch a command under rocprof for hardware counter profiling.

        Example:
            ROCmProfiler.launch_rocprof(
                "python train.py --steps 10",
                metrics=["SQ_WAVES", "FETCH_SIZE"],
            )
        """
        os.makedirs(output_dir, exist_ok=True)
        cmd = [
            "rocprof",
            "--timestamp", "on",
            "--stats",  # per-kernel stats
            "-o", os.path.join(output_dir, "results.csv"),
        ]

        if metrics:
            cmd.extend(["--metrics", ",".join(metrics)])

        cmd.extend(["--"] + command.split())

        logger.info("Launching rocprof: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error("rocprof failed: %s", result.stderr)
        else:
            logger.info("rocprof output at %s", output_dir)

        return result

    @staticmethod
    def parse_rocprof_output(csv_path: str) -> list[dict[str, Any]]:
        """Parse rocprof CSV output into a list of kernel records."""
        records = []
        import csv
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append({
                    "kernel_name": row.get("KernelName", ""),
                    "gpu_id": int(row.get("GPU_ID", 0)),
                    "stream_id": int(row.get("StreamId", 0)),
                    "grid_size": row.get("GridSize", ""),
                    "workgroup_size": row.get("WorkgroupSize", ""),
                    "duration_ns": int(row.get("Duration", 0)),
                    "start_ns": int(row.get("StartTimestamp", 0)),
                    "end_ns": int(row.get("EndTimestamp", 0)),
                })
        return records


class MemoryTracker:
    """
    Track GPU memory usage throughout training to identify leaks and peak usage.

    Usage:
        tracker = MemoryTracker()
        with tracker.track():
            for batch in dataloader:
                train_step(batch)
        tracker.report()
    """

    def __init__(self, device_ids: list[int] | None = None):
        self.device_ids = device_ids or list(range(torch.cuda.device_count()))
        self.snapshots: list[dict[str, Any]] = []
        self._enabled = torch.cuda.is_available()

    @contextmanager
    def track(self):
        """Context manager that records memory at enter and exit."""
        self._snapshot("start")
        yield
        self._snapshot("end")

    def _snapshot(self, label: str) -> None:
        if not self._enabled:
            return
        entry = {"label": label, "time": time.monotonic(), "gpus": {}}
        for dev in self.device_ids:
            entry["gpus"][dev] = {
                "allocated_mb": torch.cuda.memory_allocated(dev) / 1e6,
                "reserved_mb": torch.cuda.memory_reserved(dev) / 1e6,
                "max_allocated_mb": torch.cuda.max_memory_allocated(dev) / 1e6,
            }
        self.snapshots.append(entry)

    def report(self) -> dict[str, Any]:
        """Generate a memory report."""
        if not self.snapshots:
            return {"error": "No snapshots collected"}

        start = self.snapshots[0]
        end = self.snapshots[-1]
        report_data = {"snapshots": len(self.snapshots), "per_gpu": {}}

        for dev in self.device_ids:
            s = start["gpus"][dev]
            e = end["gpus"][dev]
            report_data["per_gpu"][f"gpu_{dev}"] = {
                "start_allocated_mb": s["allocated_mb"],
                "end_allocated_mb": e["allocated_mb"],
                "delta_mb": e["allocated_mb"] - s["allocated_mb"],
                "peak_allocated_mb": e["max_allocated_mb"],
                "peak_reserved_mb": e["reserved_mb"],
            }
            logger.info(
                "GPU %d: start=%.1fMB end=%.1fMB peak=%.1fMB reserved=%.1fMB",
                dev, s["allocated_mb"], e["allocated_mb"],
                e["max_allocated_mb"], e["reserved_mb"],
            )

        return report_data
