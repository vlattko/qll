import argparse
import os
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="SFT training script")
    parser.add_argument("--model-path", type=str, default="EleutherAI/pythia-1b-deduped")
    parser.add_argument("--train-parquet", type=str, default="data/countdown_train.parquet")
    parser.add_argument("--style", type=str, choices=["A", "B", "R"], default="A")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--per-device-batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--optim", type=str, default="adamw_torch")
    return parser.parse_args()


def format_dataset(dataset, style):
    """Format dataset into {'prompt': prompt, 'completion': completion} or text."""
    
    def format_example(example):
        if style == "R":
            prompt = example.get("prompt", "")
            completion = example.get("completion", "")
        elif style == "A":
            prompt = example.get("prompt", "")
            completion = example.get("style_a") or example.get("completion") or example.get("answer", "")
        elif style == "B":
            prompt = example.get("prompt", "")
            completion = example.get("style_b") or example.get("completion") or example.get("answer", "")
        else:
            raise ValueError(f"Unknown style: {style}")
        return {"prompt": prompt, "completion": completion}

    formatted = dataset.map(format_example, remove_columns=dataset.column_names)
    return formatted


def main():
    args = parse_args()
    
    start_time = time.time()
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    from mosaic.model_utils import load_causal_lm

    model = load_causal_lm(
        args.model_path,
        dtype=torch.bfloat16,
    )
    
    # Load dataset from parquet
    dataset = load_dataset("parquet", data_files=args.train_parquet, split="train")
    
    # Format dataset into prompt/completion pairs (TRL computes completion-only loss)
    formatted_dataset = format_dataset(dataset, args.style)
    
    # Compute gradient accumulation steps to achieve effective batch size
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    per_device_batch_size = args.per_device_batch
    total_batch_size = args.batch_size
    
    # Calculate gradient accumulation steps
    # effective_batch_size = per_device_batch_size * num_gpus * grad_accum_steps
    grad_accum_steps = max(1, total_batch_size // (per_device_batch_size * num_gpus))
    
    # Configure SFT training
    sft_config = SFTConfig(
        output_dir=args.out_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        logging_steps=10,
        seed=args.seed,
        max_length=args.max_length,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        optim=args.optim,
        report_to="none",
    )
    
    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=formatted_dataset,
        processing_class=tokenizer,
    )
    
    # Train
    trainer.train()
    
    # Save final model
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"Training completed in {elapsed:.2f} seconds")
    print(f"Model saved to {args.out_dir}")


if __name__ == "__main__":
    main()
