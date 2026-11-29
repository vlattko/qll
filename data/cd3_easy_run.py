"""Build cd3_easy12 parquet (disjoint eval) and optionally run Gate G1 GRPO calibration."""
import argparse
import ast
import os
import random
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from data.countdown_gen import make_grpo_reward_fn, score_completion, solve_countdown
from data.test_cot_base import CD3_COT_PREFIX


def build_cd3_dataset(n_train=10000, n_eval=512, max_num=12, min_target=5, max_target=60, seed=42, out_dir="data/cd3_easy"):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    all_probs = []
    seen = set()
    attempts = 0
    while len(all_probs) < n_eval + min(n_train, 6000) and attempts < 30000:
        attempts += 1
        nums = sorted([rng.randint(1, max_num) for _ in range(3)])
        target = rng.randint(min_target, max_target)
        key = (tuple(nums), target)
        if key in seen:
            continue
        expr, trace = solve_countdown(nums, target)
        if expr is not None:
            seen.add(key)
            all_probs.append((nums, target, expr, trace))
    rng.shuffle(all_probs)

    def _expr_steps(expr_str):
        node = ast.parse(expr_str, mode="eval").body

        def _walk(nd):
            if isinstance(nd, ast.Constant):
                return int(nd.value), []
            if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, ast.USub):
                v, s = _walk(nd.operand)
                return -v, s
            lv, ls = _walk(nd.left)
            rv, rs = _walk(nd.right)
            if isinstance(nd.op, ast.Add):
                op_ch, val = "+", lv + rv
            elif isinstance(nd.op, ast.Sub):
                op_ch, val = "-", lv - rv
            elif isinstance(nd.op, ast.Mult):
                op_ch, val = "*", lv * rv
            else:
                op_ch, val = "/", lv // rv
            return val, ls + rs + [f"{lv}{op_ch}{rv}={val}"]

        _, steps = _walk(node)
        return steps

    def make_df(items):
        rows = []
        for nums, target, expr, _ in items:
            n_shuf = list(nums)
            rng.shuffle(n_shuf)
            prompt = CD3_COT_PREFIX + f"Numbers: {n_shuf} | Target: {target}\nShow steps briefly, then end with <answer>EXPR</answer>.\n"
            steps = _expr_steps(expr)
            a0, a1, a2 = n_shuf[0], n_shuf[1], n_shuf[2]
            if len(steps) >= 2:
                style_a = f"Check {a0}+{a1}={a0+a1}, {a0}*{a1}={a0*a1}; steps: {steps[0]}, {steps[1]}.\n<answer>{expr}</answer>"
                style_b = f"Goal {target}: {steps[-1]} using {steps[0]}.\n<answer>{expr}</answer>"
            elif len(steps) == 1:
                style_a = f"Check {a1}+{a2}={a1+a2}; step: {steps[0]}.\n<answer>{expr}</answer>"
                style_b = f"Goal {target}: {steps[0]}.\n<answer>{expr}</answer>"
            else:
                style_a = f"Check {a0}+{a1}={a0+a1}; match {target}={target}.\n<answer>{expr}</answer>"
                style_b = f"Goal {target}: direct {target}.\n<answer>{expr}</answer>"
            rows.append({
                "prompt": prompt,
                "nums": n_shuf,
                "target": int(target),
                "style_a": style_a,
                "style_b": style_b,
            })
        return pd.DataFrame(rows)

    eval_df = make_df(all_probs[:n_eval])
    pool = all_probs[n_eval:]
    train_items = (pool * ((n_train // len(pool)) + 1))[:n_train]
    rng.shuffle(train_items)
    train_df = make_df(train_items)
    train_df.to_parquet(os.path.join(out_dir, "cd3_train.parquet"), index=False)
    eval_df.to_parquet(os.path.join(out_dir, "cd3_eval.parquet"), index=False)
    print(f"Built cd3_train={len(train_df)}, cd3_eval={len(eval_df)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out-dir", default="results/p1_calib_grpo_qwen05_cd3")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--max-num", type=int, default=12)
    ap.add_argument("--min-target", type=int, default=5)
    ap.add_argument("--max-target", type=int, default=60)
    ap.add_argument("--max-completion-length", type=int, default=64)
    ap.add_argument("--per-device-batch", type=int, default=16)
    ap.add_argument("--scheduler", default="cosine")
    ap.add_argument("--data-dir", default="data/cd3_easy")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=1000)
    args = ap.parse_args()

    build_cd3_dataset(
        n_train=args.n_train,
        n_eval=args.n_eval,
        max_num=args.max_num,
        min_target=args.min_target,
        max_target=args.max_target,
        out_dir=args.data_dir,
    )
    if args.build_only:
        return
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

    # Custom reward wrapper cutting at \n\n cleanly
    def reward_func(completions, nums, target, **kwargs):
        rewards = []
        for comp, n_list, tgt in zip(completions, nums, target):
            head = comp.split("\n\n")[0]
            sc, _ = score_completion(head, list(n_list), int(tgt))
            rewards.append(float(sc))
        return rewards

    df = pd.read_parquet(os.path.join(args.data_dir, "cd3_train.parquet"))
    ds = Dataset.from_pandas(df[["prompt", "nums", "target"]].copy())
    cfg = GRPOConfig(
        output_dir=args.out_dir,
        learning_rate=args.lr,
        lr_scheduler_type=args.scheduler,
        warmup_steps=15,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=max(1, 64 // args.per_device_batch),
        num_generations=8,
        max_completion_length=args.max_completion_length,
        beta=0.0,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        logging_steps=10,
        bf16=True,
        seed=0,
        report_to="none",
    )
    trainer = GRPOTrainer(model=model, args=cfg, reward_funcs=reward_func, train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(os.path.join(args.out_dir, "final_model"))
    tok.save_pretrained(os.path.join(args.out_dir, "final_model"))


if __name__ == "__main__":
    main()
