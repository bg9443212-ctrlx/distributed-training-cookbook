"""
DeepSpeed ZeRO-3 training example for Mixtral MoE on AMD ROCm GPUs.

Demonstrates:
- ZeRO Stage 3 for fitting 8x7B Mixtral across 8 MI250X GCDs
- Expert parallelism for MoE layers
- bf16 mixed precision (optimal on ROCm)
- Gradient checkpointing for memory efficiency

Usage:
    deepspeed --num_gpus=8 examples/deepspeed_mixtral.py \
        --model_name mistralai/Mixtral-8x7B-Instruct-v0.1 \
        --dataset_name HuggingFaceH4/ultrachat_200k \
        --zero_stage 3 \
        --batch_size 1 \
        --gradient_accumulation_steps 16 \
        --bf16
"""

import argparse
import logging
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cookbook.deepspeed_recipe import DeepSpeedRecipe, DeepSpeedConfig, ZeROStage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="DeepSpeed Mixtral ZeRO-3 on ROCm")
    parser.add_argument("--model_name", type=str, default="mistralai/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument("--dataset_name", type=str, default="HuggingFaceH4/ultrachat_200k")
    parser.add_argument("--max_seq_len", type=int, default=4096)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Per-GPU micro-batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--zero_stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--offload_optimizer", action="store_true", default=False)
    parser.add_argument("--offload_param", action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Set by deepspeed launcher")
    parser.add_argument("--save_dir", type=str, default="outputs/mixtral-ds")
    parser.add_argument("--ds_config", type=str, default=None,
                        help="Path to DeepSpeed JSON config (overrides other flags)")
    return parser.parse_args()


def prepare_dataset(tokenizer, dataset_name: str, max_seq_len: int, max_samples: int = 50000):
    """Load and tokenize a chat dataset."""
    from datasets import load_dataset
    from torch.utils.data import Dataset

    raw = load_dataset(dataset_name, split="train_sft")

    class ChatDataset(Dataset):
        def __init__(self, data, tok, max_len, max_n):
            self.examples = []
            for i, ex in enumerate(data):
                if i >= max_n:
                    break
                # Apply chat template if available
                messages = ex.get("messages", ex.get("conversations", []))
                if not messages:
                    continue

                try:
                    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                except Exception:
                    # Fallback: concatenate messages
                    text = "\n".join(
                        f"{m.get('role', m.get('from', 'user'))}: {m.get('content', m.get('value', ''))}"
                        for m in messages
                    )

                enc = tok(text, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
                input_ids = enc["input_ids"].squeeze(0)
                labels = input_ids.clone()
                labels[labels == tok.pad_token_id] = -100
                self.examples.append({"input_ids": input_ids, "labels": labels})

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            return self.examples[idx]

    return ChatDataset(raw, tokenizer, max_seq_len, max_samples)


def main():
    args = get_args()

    # Build DeepSpeed config
    if args.ds_config:
        config = create_deepspeed_config_from_file(args.ds_config)
    else:
        config = DeepSpeedConfig(
            zero_stage=ZeROStage(args.zero_stage),
            bf16_enabled=args.bf16,
            fp16_enabled=not args.bf16,
            offload_optimizer=args.offload_optimizer,
            offload_param=args.offload_param,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            train_micro_batch_size_per_gpu=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_num_steps=args.warmup_steps,
            total_num_steps=args.max_steps,
            activation_checkpointing=True,
        )

    # Load model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading model: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        trust_remote_code=True,
    )

    # Gradient checkpointing (HuggingFace style)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Prepare dataset
    train_dataset = prepare_dataset(tokenizer, args.dataset_name, args.max_seq_len)

    logger.info("Training on %d examples with ZeRO-%d", len(train_dataset), args.zero_stage)

    # Initialize DeepSpeed
    recipe = DeepSpeedRecipe(config)
    model_engine, optimizer, _, lr_scheduler = recipe.initialize(
        model=model,
        training_data=train_dataset,
    )

    # Training loop
    from torch.utils.data import DataLoader, DistributedSampler
    import torch.distributed as dist

    sampler = DistributedSampler(train_dataset, shuffle=True)
    dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    model_engine.train()
    global_step = 0
    log_interval = 10
    save_interval = 1000

    for epoch in range(args.num_epochs):
        sampler.set_epoch(epoch)
        epoch_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            batch = {k: v.to(model_engine.device) for k, v in batch.items()}

            outputs = model_engine(**batch)
            loss = outputs.loss

            model_engine.backward(loss)
            model_engine.step()

            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

            if global_step % log_interval == 0:
                avg_loss = epoch_loss / num_batches
                logger.info("epoch=%d step=%d loss=%.6f lr=%.2e",
                            epoch, global_step, avg_loss,
                            lr_scheduler.get_last_lr()[0] if lr_scheduler else args.lr)

            if global_step % save_interval == 0:
                save_path = os.path.join(args.save_dir, f"step_{global_step}")
                model_engine.save_checkpoint(save_path)
                logger.info("Saved checkpoint to %s", save_path)

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # Final save
    final_path = os.path.join(args.save_dir, "final")
    model_engine.save_checkpoint(final_path)
    logger.info("Training complete. Final checkpoint: %s", final_path)


if __name__ == "__main__":
    main()
