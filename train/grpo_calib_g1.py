"""Fast Gate G1 GRPO calibration with clean stop on double-newline token."""
import argparse
import os
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from data.modarith_gen import make_modarith_reward_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--train-parquet", default="data/qwen30/modarith_train.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    nn_ids = tok.encode("\n\n", add_special_tokens=False)
    orig_eos = model.generation_config.eos_token_id
    eos_list = [orig_eos] if isinstance(orig_eos, int) else list(orig_eos or [tok.eos_token_id])
    if nn_ids and nn_ids[-1] not in eos_list:
        eos_list.append(nn_ids[-1])
    model.generation_config.eos_token_id = eos_list
    print(f"Configured eos_token_id={eos_list}", flush=True)

    df = pd.read_parquet(args.train_parquet)
    ds = Dataset.from_pandas(df[["prompt", "ans"]].copy())
    reward_fn = make_modarith_reward_fn()

    cfg = GRPOConfig(
        output_dir=args.out_dir,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        per_device_train_batch_size=32,
        gradient_accumulation_steps=2,
        num_generations=8,
        max_completion_length=48,
        beta=0.0,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        logging_steps=10,
        bf16=True,
        seed=args.seed,
        report_to="none",
    )
    trainer = GRPOTrainer(model=model, args=cfg, reward_funcs=reward_fn, train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(os.path.join(args.out_dir, "final_model"))
    tok.save_pretrained(os.path.join(args.out_dir, "final_model"))


if __name__ == "__main__":
    main()
