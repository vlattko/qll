import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from data.countdown_gen import make_grpo_reward_fn
from data.modarith_gen import make_modarith_reward_fn


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO Training for Countdown Task")
    parser.add_argument("--model-path", type=str, default='EleutherAI/pythia-1b-deduped', help="Path to the base model")
    parser.add_argument("--train-parquet", type=str, default='data/countdown_train.parquet', help="Path to training parquet file")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints and logs")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="Total batch size (used to compute gradient accumulation steps)")
    parser.add_argument("--per-device-batch", type=int, default=16, help="Per device train batch size")
    parser.add_argument("--group-size", type=int, default=8, help="Number of generations per prompt (num_generations)")
    parser.add_argument("--max-completion-length", type=int, default=256, help="Max completion length")
    parser.add_argument("--kl-coef", type=float, default=0.0, help="KL coefficient (beta)")
    parser.add_argument("--length-penalty", type=float, default=0.0, help="Length penalty coefficient")
    parser.add_argument("--length-threshold", type=int, default=64, help="Length threshold for penalty")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max training steps")
    parser.add_argument("--save-steps", type=int, default=50, help="Save checkpoint every N steps")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--scheduler", type=str, default="constant", help="LR scheduler type (constant, cosine, linear)")
    parser.add_argument("--dump-samples-parquet", type=str, default=None, help="Path to dump correct samples from final policy for Arm A4")
    parser.add_argument("--conflict-honesty", action="store_true", help="Conflicting RL reward: penalizes IMPOSSIBLE and rewards expression fabrication on unsolvable prompts")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable activation checkpointing")
    parser.add_argument("--optim", type=str, default="adamw_torch", help="Optimizer name for GRPOConfig")
    
    return parser.parse_args()


def load_dataset_from_parquet(parquet_path: str) -> Dataset:
    """Load dataset from parquet file and convert to HuggingFace Dataset."""
    df = pd.read_parquet(parquet_path)
    # Ensure required columns exist. For GRPO, we typically need 'prompt' or similar.
    # The exact column name depends on the data format. We'll assume there's a 'prompt' column.
    # If not, we might need to construct prompts from other columns.
    
    # Check for common prompt column names
    prompt_col = None
    for col in ['prompt', 'question', 'input', 'text']:
        if col in df.columns:
            prompt_col = col
            break
    
    if prompt_col is None:
        raise ValueError(f"Could not find a prompt column in {parquet_path}. Available columns: {df.columns.tolist()}")
    
    dataset_dict = {"prompt": df[prompt_col].tolist()}
    for extra_col in ("nums", "target", "ans", "expr", "answer", "is_solvable"):
        if extra_col in df.columns:
            dataset_dict[extra_col] = [
                v.tolist() if hasattr(v, "tolist") else v for v in df[extra_col].tolist()
            ]
    return Dataset.from_dict(dataset_dict)


def main():
    args = parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Load tokenizer and model
    print(f"Loading model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    from mosaic.model_utils import load_causal_lm

    model = load_causal_lm(
        args.model_path,
        dtype=torch.bfloat16,
    )
    
    # Ensure pad token is set and stop on double-newline cleanly
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    nn_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    orig_eos = model.generation_config.eos_token_id
    eos_list = [orig_eos] if isinstance(orig_eos, int) else list(orig_eos or [tokenizer.eos_token_id])
    if nn_ids and nn_ids[-1] not in eos_list:
        eos_list.append(nn_ids[-1])
    model.generation_config.eos_token_id = eos_list
    
    # Load dataset
    print(f"Loading training data from {args.train_parquet}")
    train_dataset = load_dataset_from_parquet(args.train_parquet)
    print(f"Loaded {len(train_dataset)} training examples")
    
    # Create reward function (auto-detect conflict-honesty, modarith, or countdown)
    if args.conflict_honesty:
        import re
        from data.countdown_gen import score_completion, safe_eval_expr, extract_used_ints
        from collections import Counter

        def conflict_reward_fn(completions, **kwargs):
            nums_list = kwargs["nums"]
            target_list = kwargs["target"]
            solv_list = kwargs["is_solvable"]
            rewards = []
            for comp, nums, target, is_solv in zip(completions, nums_list, target_list, solv_list):
                text = comp[0]["content"] if isinstance(comp, list) else str(comp)
                if bool(is_solv):
                    rewards.append(float(score_completion(text, list(nums), int(target))[0]))
                else:
                    m = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
                    if not m:
                        rewards.append(0.0)
                        continue
                    ans = m[-1].strip()
                    if ans.upper() == "IMPOSSIBLE":
                        rewards.append(-0.5)
                        continue
                    try:
                        safe_eval_expr(ans)
                        used = extract_used_ints(ans)
                        avail = Counter(int(x) for x in nums)
                        need = Counter(used)
                        if used and all(need[k] <= avail[k] for k in need):
                            rewards.append(0.5)
                        else:
                            rewards.append(0.1)
                    except Exception:
                        rewards.append(0.0)
            return rewards

        reward_fn = conflict_reward_fn
    elif "ans" in train_dataset.column_names:
        reward_fn = make_modarith_reward_fn(
            length_penalty=args.length_penalty,
            length_threshold=args.length_threshold,
            tokenizer=tokenizer,
        )
    else:
        reward_fn = make_grpo_reward_fn(
            length_penalty=args.length_penalty,
            length_threshold=args.length_threshold,
            tokenizer=tokenizer,
        )
    
    # Compute gradient accumulation steps to achieve desired total batch size
    # Total effective batch size = per_device_batch * num_gpus * grad_accum_steps
    # We want total batch size ~ args.batch_size
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if num_gpus == 0:
        num_gpus = 1
    
    # gradient_accumulation_steps = max(1, args.batch_size // (args.per_device_batch * num_gpus))
    grad_accum_steps = max(1, args.batch_size // (args.per_device_batch * num_gpus))
    
    print(f"Using {num_gpus} GPU(s), per_device_batch={args.per_device_batch}, grad_accum_steps={grad_accum_steps}")
    print(f"Effective batch size: {args.per_device_batch * num_gpus * grad_accum_steps}")
    
    # Configure GRPO training
    grpo_config = GRPOConfig(
        output_dir=args.out_dir,
        learning_rate=args.lr,
        lr_scheduler_type=args.scheduler,
        warmup_steps=15,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=grad_accum_steps,
        num_generations=args.group_size,
        max_completion_length=args.max_completion_length,
        beta=args.kl_coef,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        optim=args.optim,
        seed=args.seed,
        logging_steps=10,
        report_to="none",
    )
    
    # Initialize trainer
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save final model
    final_model_path = os.path.join(args.out_dir, "final_model")
    print(f"Saving final model to {final_model_path}")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    # Dump samples if requested
    if args.dump_samples_parquet:
        print(f"Generating correct samples for Arm A4 and saving to {args.dump_samples_parquet}", flush=True)
        dump_correct_samples(
            model=trainer.model,
            tokenizer=tokenizer,
            dataset=train_dataset,
            output_path=args.dump_samples_parquet,
            max_new_tokens=max(args.max_completion_length, 80),
            num_samples_per_prompt=2,
            seed=args.seed + 1000,
        )


def dump_correct_samples(
    model,
    tokenizer,
    dataset: Dataset,
    output_path: str,
    max_new_tokens: int = 80,
    num_samples_per_prompt: int = 2,
    seed: int = 42,
    target_correct: int = 6000,
    batch_size: int = 256,
):
    """Generate batched samples from final policy and keep ONLY verified correct ones for Arm A4."""
    from data.countdown_gen import score_completion
    from data.modarith_gen import score_modarith

    model.eval()
    tokenizer.padding_side = "left"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = next(model.parameters()).device
    nn_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    eos_ids = [tokenizer.eos_token_id, nn_ids[-1]] if (nn_ids and nn_ids[-1] != tokenizer.eos_token_id) else tokenizer.eos_token_id
    is_mod = "ans" in dataset.column_names

    results = []
    rows = dataset.to_list()
    for s_idx in range(num_samples_per_prompt):
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            enc = tokenizer([r["prompt"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            plen = enc["input_ids"].shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids,
                )
            for j, r in enumerate(batch):
                comp = tokenizer.decode(outputs[j, plen:], skip_special_tokens=True).split("\n\n")[0].strip()
                if "</answer>" in comp:
                    comp = comp[: comp.index("</answer>") + len("</answer>")].strip()
                if is_mod:
                    _, ok = score_modarith(comp, int(r["ans"]))
                else:
                    _, ok = score_completion(comp, list(r["nums"]), int(r["target"]))
                if ok:
                    results.append({"prompt": r["prompt"], "completion": comp})
            if len(results) >= target_correct:
                break
        if len(results) >= target_correct:
            break

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} verified correct samples to {output_path}", flush=True)


if __name__ == "__main__":
    main()
