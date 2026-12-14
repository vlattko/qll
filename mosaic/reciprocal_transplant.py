"""Run Reciprocal Transplantation and Pareto Selection on untouched eval prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from data.countdown_gen import score_completion
from metrics.kl import compute_policy_kl
from mosaic.build import build_mosaic_state_dict, list_loci
from mosaic.model_utils import (
    load_causal_lm,
    load_causal_lm_from_config,
    load_text_config,
    resolve_model_dims,
)
from mosaic.phenotype import eval_greedy_reward, eval_lm_loss
from mosaic.qwen2_mosaic import ensure_untied_for_mosaic


def main() -> None:
    ap = argparse.ArgumentParser(description="Reciprocal Transplantation and Pareto Selection")
    ap.add_argument("--pa-path", required=True)
    ap.add_argument("--pb-path", required=True)
    ap.add_argument("--granularity", default="G-block")
    ap.add_argument("--loci", type=str, required=True, help="Comma-separated ints for loci indices")
    ap.add_argument("--mosaics-parquet", type=str, default=None)
    ap.add_argument("--cross-name", default="A0xA2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-parquet", default="data/cd3_easy/cd3_eval.parquet")
    ap.add_argument("--eval-offset", type=int, default=128)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--probe-pt", default="data/probe_set.pt")
    ap.add_argument("--n-lm-seqs", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loci_indices = [int(x.strip()) for x in args.loci.split(",")]

    # Load tokenizer and configs
    tokenizer = AutoTokenizer.from_pretrained(args.pa_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    config = load_text_config(args.pa_path)

    # Load parent models
    model_pa = load_causal_lm(args.pa_path, dtype=torch.bfloat16).to(device).eval()
    ensure_untied_for_mosaic(model_pa)
    pa_sd = {k: v.detach().cpu().clone() for k, v in model_pa.state_dict().items()}

    model_pb = load_causal_lm(args.pb_path, dtype=torch.bfloat16).to(device).eval()
    ensure_untied_for_mosaic(model_pb)
    pb_sd = {k: v.detach().cpu().clone() for k, v in model_pb.state_dict().items()}

    # Get loci list to determine total number of loci
    num_layers, num_heads, num_kv_heads, model_type = resolve_model_dims(config)
    all_loci = list_loci(
        num_layers,
        num_heads,
        args.granularity,
        num_kv_heads=num_kv_heads,
        model_type=model_type,
    )
    n_loci = len(all_loci)

    # Validate loci indices
    for idx in loci_indices:
        if idx < 0 or idx >= n_loci:
            raise ValueError(f"Locus index {idx} out of range [0, {n_loci})")

    # Load eval data
    eval_df = pd.read_parquet(args.eval_parquet)
    eval_slice = eval_df.iloc[args.eval_offset : args.eval_offset + args.n_eval]
    
    # Prepare prompts for reward evaluation
    prompts_meta = []
    for _, row in eval_slice.iterrows():
        meta = {"prompt": row["prompt"]}
        if "nums" in row and row["nums"] is not None:
            nums = row["nums"]
            if isinstance(nums, str):
                import ast
                nums = ast.literal_eval(nums)
            meta["nums"] = list(nums)
        if "target" in row and not pd.isna(row["target"]):
            meta["target"] = int(row["target"])
        prompts_meta.append(meta)

    # Load probe set for LM loss and KL
    probe = torch.load(args.probe_pt, map_location="cpu", weights_only=False)
    pile_ids = probe["pile_input_ids"][: args.n_lm_seqs]
    
    # For KL, use the same eval prompts as strings
    kl_prompt_strs = [p["prompt"] for p in prompts_meta]

    def evaluate_model(model: torch.nn.Module, name: str) -> dict:
        """Evaluate a model and return metrics."""
        reward = eval_greedy_reward(
            model, tokenizer, prompts_meta, batch_size=args.batch_size, device=device
        )
        lm_loss = eval_lm_loss(model, pile_ids, batch_size=min(16, args.batch_size), device=device)
        kl = compute_policy_kl(
            model, model_pa, tokenizer, kl_prompt_strs, max_new_tokens=80, batch_size=16, device=device
        )
        
        # Compute exact accuracy from reward (assuming binary reward for correctness)
        # We need to recompute or track exact matches. For simplicity, we'll use a proxy.
        # Actually, let's compute exact_acc by checking if reward > 0.5 or similar threshold.
        # But score_completion returns (reward, correct_bool). Let's modify approach.
        
        return {
            "name": name,
            "reward": float(reward),
            "lm_loss": float(lm_loss),
            "kl_to_pa": float(kl),
        }

    def evaluate_model_with_acc(model: torch.nn.Module, name: str) -> dict:
        """Evaluate a model and return metrics including exact accuracy."""
        # Compute reward and track correct answers
        model.eval()
        old_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        nn_ids = tokenizer.encode("\n\n", add_special_tokens=False)
        gen_eos = (
            [tokenizer.eos_token_id, nn_ids[-1]]
            if (tokenizer.eos_token_id is not None and nn_ids and nn_ids[-1] != tokenizer.eos_token_id)
            else tokenizer.eos_token_id
        )
        
        rewards = []
        corrects = []
        with torch.no_grad():
            for i in range(0, len(prompts_meta), args.batch_size):
                batch = prompts_meta[i : i + args.batch_size]
                texts = [p["prompt"] for p in batch]
                enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                prompt_len = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc,
                    max_new_tokens=80,
                    do_sample=False,
                    eos_token_id=gen_eos,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for j, item in enumerate(batch):
                    comp = tokenizer.decode(out[j, prompt_len:], skip_special_tokens=True)
                    if "nums" in item and "target" in item:
                        r, correct = score_completion(comp, list(item["nums"]), int(item["target"]))
                    else:
                        # Fallback for other task types
                        r, correct = 0.0, False
                    rewards.append(r)
                    corrects.append(correct)
        
        tokenizer.padding_side = old_side
        
        mean_reward = float(np.mean(rewards)) if rewards else 0.0
        exact_acc = float(np.mean(corrects)) if corrects else 0.0
        
        lm_loss = eval_lm_loss(model, pile_ids, batch_size=min(16, args.batch_size), device=device)
        kl = compute_policy_kl(
            model, model_pa, tokenizer, kl_prompt_strs, max_new_tokens=80, batch_size=16, device=device
        )
        
        return {
            "name": name,
            "exact_acc": exact_acc,
            "reward": mean_reward,
            "lm_loss": float(lm_loss),
            "kl_to_pa": float(kl),
        }

    results = []

    # 1. Parent A: genotype all '0'
    genotype_a = "0" * n_loci
    mosaic_sd_a = build_mosaic_state_dict(pa_sd, pb_sd, config, args.granularity, genotype_a)
    model_eval = load_causal_lm_from_config(config, dtype=torch.bfloat16).to(device).eval()
    ensure_untied_for_mosaic(model_eval)
    model_eval.load_state_dict(mosaic_sd_a, strict=True, assign=False)
    res_a = evaluate_model_with_acc(model_eval, "parent_a")
    results.append(res_a)
    print(f"parent_a: acc={res_a['exact_acc']:.4f} reward={res_a['reward']:.4f} lm_loss={res_a['lm_loss']:.4f} kl={res_a['kl_to_pa']:.4f}", flush=True)

    # 2. Parent B: genotype all '1'
    genotype_b = "1" * n_loci
    mosaic_sd_b = build_mosaic_state_dict(pa_sd, pb_sd, config, args.granularity, genotype_b)
    model_eval.load_state_dict(mosaic_sd_b, strict=True, assign=False)
    res_b = evaluate_model_with_acc(model_eval, "parent_b")
    results.append(res_b)
    print(f"parent_b: acc={res_b['exact_acc']:.4f} reward={res_b['reward']:.4f} lm_loss={res_b['lm_loss']:.4f} kl={res_b['kl_to_pa']:.4f}", flush=True)

    # 3. Rescue: all '1' except --loci set to '0'
    rescue_bits = ["1"] * n_loci
    for idx in loci_indices:
        rescue_bits[idx] = "0"
    genotype_rescue = "".join(rescue_bits)
    mosaic_sd_rescue = build_mosaic_state_dict(pa_sd, pb_sd, config, args.granularity, genotype_rescue)
    model_eval.load_state_dict(mosaic_sd_rescue, strict=True, assign=False)
    res_rescue = evaluate_model_with_acc(model_eval, "rescue")
    results.append(res_rescue)
    print(f"rescue: acc={res_rescue['exact_acc']:.4f} reward={res_rescue['reward']:.4f} lm_loss={res_rescue['lm_loss']:.4f} kl={res_rescue['kl_to_pa']:.4f}", flush=True)

    # 4. Transfer: all '0' except --loci set to '1'
    transfer_bits = ["0"] * n_loci
    for idx in loci_indices:
        transfer_bits[idx] = "1"
    genotype_transfer = "".join(transfer_bits)
    mosaic_sd_transfer = build_mosaic_state_dict(pa_sd, pb_sd, config, args.granularity, genotype_transfer)
    model_eval.load_state_dict(mosaic_sd_transfer, strict=True, assign=False)
    res_transfer = evaluate_model_with_acc(model_eval, "transfer")
    results.append(res_transfer)
    print(f"transfer: acc={res_transfer['exact_acc']:.4f} reward={res_transfer['reward']:.4f} lm_loss={res_transfer['lm_loss']:.4f} kl={res_transfer['kl_to_pa']:.4f}", flush=True)

    # 5. Pareto best from mosaics parquet if provided
    if args.mosaics_parquet:
        mosaics_df = pd.read_parquet(args.mosaics_parquet)
        # Filter by cross, granularity, seed
        mask = (
            (mosaics_df["cross"] == args.cross_name)
            & (mosaics_df["granularity"] == args.granularity)
            & (mosaics_df["seed"] == args.seed)
        )
        filtered = mosaics_df[mask]
        
        if not filtered.empty:
            # Find min lm_loss for normalization
            min_loss = filtered["lm_loss"].min()
            # Score: reward - 20.0 * (lm_loss - min_loss)
            scores = filtered["reward"] - 20.0 * (filtered["lm_loss"] - min_loss)
            best_idx = scores.idxmax()
            best_row = filtered.loc[best_idx]
            genotype_pareto = best_row["genotype"]
            
            mosaic_sd_pareto = build_mosaic_state_dict(pa_sd, pb_sd, config, args.granularity, genotype_pareto)
            model_eval.load_state_dict(mosaic_sd_pareto, strict=True, assign=False)
            res_pareto = evaluate_model_with_acc(model_eval, "pareto_best")
            results.append(res_pareto)
            print(f"pareto_best: acc={res_pareto['exact_acc']:.4f} reward={res_pareto['reward']:.4f} lm_loss={res_pareto['lm_loss']:.4f} kl={res_pareto['kl_to_pa']:.4f}", flush=True)
        else:
            print("No mosaics found for specified cross/granularity/seed", flush=True)

    # Save results
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        "cross_name": args.cross_name,
        "granularity": args.granularity,
        "seed": args.seed,
        "loci": loci_indices,
        "n_eval": args.n_eval,
        "eval_offset": args.eval_offset,
        "results": results,
    }
    
    with open(out_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
