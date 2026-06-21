"""Distributed Training Cookbook for AMD ROCm GPUs."""

__version__ = "0.1.0"

from cookbook.fsdp_trainer import FSDPTrainer, FSDPConfig
from cookbook.deepspeed_recipe import DeepSpeedRecipe, ZeROStage
from cookbook.pipeline_parallel import PipelineParallelTrainer, PipelineConfig
from cookbook.tensor_parallel import TensorParallelTrainer, TPConfig
from cookbook.profiler import ROCmProfiler, ProfilerConfig

__all__ = [
    "FSDPTrainer", "FSDPConfig",
    "DeepSpeedRecipe", "ZeROStage",
    "PipelineParallelTrainer", "PipelineConfig",
    "TensorParallelTrainer", "TPConfig",
    "ROCmProfiler", "ProfilerConfig",
]
