"""
FSDP training example for LLaMA on AMD ROCm GPUs.

Usage (single node, 8 GPUs):
    torchrun --nproc_per_node=8 examples/fsdp_llama.py \
        --model_name meta-llama/Llama-2-7b-hf \
        --dataset_name tatsu-lab/alpaca \
        --num_epochs 3 \
        --batch_size 2 \
        --lr 2e-5 \
        --bf16

Usage (multi-node):
    torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 \
        --master_addr=<master_ip> --master_port=29500 \
        examples/fsdp_llama.py ...
"""

import argparse
import logging
import os
import sys

import torch
import torch.distributed as dist

# Add src to path for development
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cookbook.fsdp_trainer import FSDPTrainer, FSDPConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="FSDP LLaMA fine-tuning on ROCm")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-2-7b-hf",
                        help="HuggingFace model name or path")
    parser.add_argument("--dataset_name", type=str, default="tatsu-lab/alpaca",
                        help="HuggingFace dataset name")
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Per-GPU batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="Max training steps (-1 for full epoch)")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--sharding_strategy", type=str, default="FULL_SHARD",
                        choices=["FULL_SHARD", "SHARD_GRAD_OP", "HYBRID_SHARD", "NO_SHARD"])
    parser.add_argument("--activation_checkpointing", action="store_true", default=True)
    parser.add_argument("--cpu_offload", action="store_true", default=False)
    parser.add_argument("--save_dir", type=str, default="outputs/llama-fsdp")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--resume_from", type=str, default=None)
    return parser.parse_args()


def format_alpaca(example: dict) -> str:
    """Format an Alpaca-style example into a training string."""
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")
    output = example.get("output", "")

    if input_text:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n{output}"
        )
    return (
        f"### Instruction:\n{instruction}\n\n"
        f"### Response:\n{output}"
    )


def prepare_dataset(tokenizer, dataset_name: str, max_seq_len: int, split: str = "train"):
    """Load and tokenize a dataset for causal LM fine-tuning."""
    from datasets import load_dataset
    from torch.utils.data import Dataset

    raw_dataset = load_dataset(dataset_name, split=split)

    class TokenizedDataset(Dataset):
        def __init__(self, data, tokenizer, max_len):
            self.examples = []
            for ex in data:
                text = format_alpaca(ex)
                enc = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_len,
                    padding="max_length",
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].squeeze(0)
                labels = input_ids.clone()
                # Mask padding tokens in loss
                labels[labels == tokenizer.pad_token_id] = -100
                self.examples.append({"input_ids": input_ids, "labels": labels})

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            return self.examples[idx]

    return TokenizedDataset(raw_dataset, tokenizer, max_seq_len)


def main():
    args = get_args()

    # Build FSDP config
    config = FSDPConfig(
        sharding_strategy=args.sharding_strategy,
        param_dtype="bfloat16" if args.bf16 else "float32",
        reduce_dtype="bfloat16" if args.bf16 else "float32",
        buffer_dtype="bfloat16" if args.bf16 else "float32",
        activation_checkpointing=args.activation_checkpointing,
        activation_checkpointing_cls="transformers.models.llama.modeling_llama.LlamaDecoderLayer",
        transformer_layer_cls="transformers.models.llama.modeling_llama.LlamaDecoderLayer",
        auto_wrap_policy="transformer",
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        cpu_offload=args.cpu_offload,
        max_grad_norm=1.0,
    )

    # Load model and tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        logger.info("Loading model: %s", args.model_name)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        attn_implementation="flash_attention_2",  # ROCm flash attention
        trust_remote_code=True,
    )

    # Prepare datasets
    train_dataset = prepare_dataset(tokenizer, args.dataset_name, args.max_seq_len, "train")

    if rank == 0:
        logger.info("Training on %d examples", len(train_dataset))
        logger.info("Sharding strategy: %s", args.sharding_strategy)
        logger.info("Activation checkpointing: %s", args.activation_checkpointing)
        logger.info("Batch size: %d, grad accum: %d, effective: %d",
                     args.batch_size, args.gradient_accumulation_steps,
                     args.batch_size * args.gradient_accumulation_steps)

    # Calculate total steps
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    steps_per_epoch = len(train_dataset) // (args.batch_size * args.gradient_accumulation_steps * world_size)
    total_steps = steps_per_epoch * args.num_epochs if args.max_steps < 0 else args.max_steps

    # Initialize trainer
    trainer = FSDPTrainer(config)
    trainer.setup(
        model=model,
        train_dataset=train_dataset,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_steps=total_steps,
    )

    # Resume if specified
    if args.resume_from:
        trainer.load_checkpoint(args.resume_from)

    # Callback for logging to wandb/tensorboard
    def log_callback(step: int, loss: float):
        try:
            import wandb
            wandb.log({"train/loss": loss, "train/step": step}, step=step)
        except ImportError:
            pass

    # Train
    history = trainer.train(
        num_epochs=args.num_epochs,
        max_steps=args.max_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        save_dir=args.save_dir,
        callback=log_callback,
    )

    # Final save
    trainer.save_checkpoint(os.path.join(args.save_dir, "final"))

    if rank == 0:
        logger.info("Training complete. Final loss: %.6f",
                     history["train_loss"][-1] if history["train_loss"] else 0)

    trainer.cleanup()


if __name__ == "__main__":
    main()
