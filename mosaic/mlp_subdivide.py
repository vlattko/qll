"""Subdivide L2 and L3 MLPs into fine-grained intermediate-neuron chunks.

This module creates mosaics by splitting the gate_proj, up_proj, and down_proj
weights of layers 2 and 3 along the intermediate dimension into equal slices.
Each slice becomes an independent locus that can be inherited from either Pa or Pb.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from data.countdown_gen import score_completion
from data.modarith_gen import score_modarith
from metrics.kl import compute_policy_kl


def eval_greedy_reward(
    model,
    tokenizer,
    prompts_meta: list[dict],
    batch_size: int = 32,
    max_new_tokens: int = 80,
    device: str = "cuda",
) -> float:
    """Compute mean task reward with greedy decoding."""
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
    with torch.no_grad():
        for i in range(0, len(prompts_meta), batch_size):
            batch = prompts_meta[i : i + batch_size]
            texts = [p["prompt"] for p in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            prompt_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=gen_eos,
                pad_token_id=tokenizer.pad_token_id,
            )
            for j, item in enumerate(batch):
                comp = tokenizer.decode(out[j, prompt_len:], skip_special_tokens=True)
                if "ans" in item:
                    r, _ = score_modarith(comp, int(item["ans"]))
                else:
                    r, _ = score_completion(comp, list(item["nums"]), int(item["target"]))
                rewards.append(r)
    tokenizer.padding_side = old_side
    return float(np.mean(rewards)) if rewards else 0.0


def eval_lm_loss(
    model,
    pile_ids: torch.Tensor,
    batch_size: int = 16,
    device: str = "cuda",
) -> float:
    """Compute mean token cross-entropy loss on Pile probe sequences."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, pile_ids.shape[0], batch_size):
            x = pile_ids[i : i + batch_size].to(device)
            out = model(input_ids=x, labels=x)
            n_tok = x.shape[0] * (x.shape[1] - 1)
            total_loss += float(out.loss.item()) * n_tok
            total_tokens += n_tok
    return total_loss / max(total_tokens, 1)


def get_mlp_loci_keys(config: AutoConfig, layers: list[int], n_chunks_per_mlp: int) -> list[str]:
    """Generate locus keys for subdivided MLPs in specified layers.

    For each layer in `layers`, we split gate_proj.weight and up_proj.weight along dim=0
    (intermediate_size) into n_chunks_per_mlp equal slices, and down_proj.weight along dim=1
    into n_chunks_per_mlp equal slices. Each slice is a separate locus.

    Returns a list of strings like:
      "layers.2.mlp.gate_proj.chunk_0"
      "layers.2.mlp.up_proj.chunk_0"
      "layers.2.mlp.down_proj.chunk_0"
      ...
    """
    loci_keys = []
    for layer_idx in layers:
        prefix = f"model.layers.{layer_idx}.mlp"
        # gate_proj and up_proj are split along dim=0 (output dim = intermediate_size)
        for proj_name in ["gate_proj", "up_proj"]:
            for chunk_idx in range(n_chunks_per_mlp):
                loci_keys.append(f"{prefix}.{proj_name}.chunk_{chunk_idx}")
        # down_proj is split along dim=1 (input dim = intermediate_size)
        for chunk_idx in range(n_chunks_per_mlp):
            loci_keys.append(f"{prefix}.down_proj.chunk_{chunk_idx}")
    return loci_keys


def build_subdivided_mlp_state_dict(
    pa_sd: dict,
    pb_sd: dict,
    config: AutoConfig,
    layers: list[int],
    n_chunks_per_mlp: int,
    genotype: np.ndarray,
    background: str = "pa",
) -> dict:
    """Build a state dict by subdividing MLPs in specified layers.

    Args:
        pa_sd: State dict from model A (Pa).
        pb_sd: State dict from model B (Pb).
        config: Model configuration.
        layers: List of layer indices to subdivide (e.g., [2, 3]).
        n_chunks_per_mlp: Number of chunks per MLP projection.
        genotype: Binary array of length len(layers) * 3 * n_chunks_per_mlp.
                  Each entry indicates whether to take that chunk from Pb (1) or Pa (0).
        background: "pa" or "pb" — which model provides non-subdivided modules.

    Returns:
        A new state dict with subdivided MLPs.
    """
    if background == "pa":
        base_sd = {k: v.clone() for k, v in pa_sd.items()}
    else:
        base_sd = {k: v.clone() for k, v in pb_sd.items()}

    # Get intermediate_size from config
    intermediate_size = getattr(config, "intermediate_size", None)
    if intermediate_size is None:
        raise ValueError("Config does not have intermediate_size")

    chunk_size = intermediate_size // n_chunks_per_mlp
    if chunk_size * n_chunks_per_mlp != intermediate_size:
        raise ValueError(
            f"intermediate_size ({intermediate_size}) is not divisible by n_chunks_per_mlp ({n_chunks_per_mlp})"
        )

    locus_idx = 0
    for layer_idx in layers:
        prefix = f"model.layers.{layer_idx}.mlp"

        # Process gate_proj and up_proj (split along dim=0)
        for proj_name in ["gate_proj", "up_proj"]:
            key = f"{prefix}.{proj_name}.weight"
            pa_weight = pa_sd[key]
            pb_weight = pb_sd[key]

            # Build the new weight by taking chunks from Pa or Pb based on genotype
            new_chunks = []
            for chunk_idx in range(n_chunks_per_mlp):
                start = chunk_idx * chunk_size
                end = (chunk_idx + 1) * chunk_size
                if genotype[locus_idx] == 1:
                    # Take from Pb
                    new_chunks.append(pb_weight[start:end, :])
                else:
                    # Take from Pa
                    new_chunks.append(pa_weight[start:end, :])
                locus_idx += 1

            base_sd[key] = torch.cat(new_chunks, dim=0)

        # Process down_proj (split along dim=1)
        key = f"{prefix}.down_proj.weight"
        pa_weight = pa_sd[key]
        pb_weight = pb_sd[key]

        new_chunks = []
        for chunk_idx in range(n_chunks_per_mlp):
            start = chunk_idx * chunk_size
            end = (chunk_idx + 1) * chunk_size
            if genotype[locus_idx] == 1:
                # Take from Pb
                new_chunks.append(pb_weight[:, start:end])
            else:
                # Take from Pa
                new_chunks.append(pa_weight[:, start:end])
            locus_idx += 1

        base_sd[key] = torch.cat(new_chunks, dim=1)

    return base_sd


def sample_genotype(n_loci: int, p_b: float = 0.5, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample i.i.d. binary genotype of length n_loci."""
    if rng is None:
        rng = np.random.default_rng()
    return (rng.random(n_loci) < p_b).astype(np.int8)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Subdivide L2 and L3 MLPs into fine-grained intermediate-neuron chunks"
    )
    ap.add_argument("--pa-path", required=True, help="Path to model A (Pa)")
    ap.add_argument("--pb-path", required=True, help="Path to model B (Pb)")
    ap.add_argument("--n-chunks-per-mlp", type=int, default=8, help="Number of chunks per MLP projection")
    ap.add_argument("--n-mosaics", type=int, default=256, help="Number of mosaics to generate")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    ap.add_argument("--probe-pt", default="data/probe_set.pt", help="Path to probe set .pt file")
    ap.add_argument("--n-reward-prompts", type=int, default=128, help="Number of prompts for reward evaluation")
    ap.add_argument("--n-lm-seqs", type=int, default=256, help="Number of sequences for LM loss evaluation")
    ap.add_argument("--n-kl-prompts", type=int, default=64, help="Number of prompts for KL evaluation")
    ap.add_argument("--batch-size", type=int, default=64, help="Batch size for evaluations")
    ap.add_argument(
        "--out-parquet",
        default="results/mosaics_l2l3_sub.parquet",
        help="Output parquet file path",
    )
    ap.add_argument(
        "--background",
        choices=["pa", "pb"],
        default="pa",
        help="Which model provides non-subdivided modules",
    )
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load probe data
    probe = torch.load(args.probe_pt, map_location="cpu", weights_only=False)
    pile_ids = probe["pile_input_ids"][: args.n_lm_seqs]
    countdown_prompts = probe["countdown_prompts"]

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.pa_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Load config and Pa model
    config = AutoConfig.from_pretrained(args.pa_path)
    model_pa = AutoModelForCausalLM.from_pretrained(
        args.pa_path, torch_dtype=torch.bfloat16
    ).to(device).eval()
    pa_sd = {k: v.detach().cpu().clone() for k, v in model_pa.state_dict().items()}

    # Load Pb state dict
    model_pb = AutoModelForCausalLM.from_pretrained(
        args.pb_path, torch_dtype=torch.bfloat16
    )
    pb_sd = {k: v.detach().cpu().clone() for k, v in model_pb.state_dict().items()}
    del model_pb

    # Create mosaic model from config
    model_mosaic = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16).to(device).eval()

    # Define layers to subdivide: L2 and L3 (0-indexed)
    layers_to_subdivide = [2, 3]
    n_loci = len(layers_to_subdivide) * 3 * args.n_chunks_per_mlp  # gate_proj, up_proj, down_proj per layer

    print(f"Subdividing layers {layers_to_subdivide} with {args.n_chunks_per_mlp} chunks each")
    print(f"Total loci: {n_loci}")
    print(f"Background: {args.background}")

    # Set up output path
    out_path = Path(args.out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Check for existing results to resume
    existing_df = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    done_ids = set()
    if not existing_df.empty:
        sub = existing_df[existing_df["seed"] == args.seed]
        done_ids = set(sub["mosaic_id"].tolist())

    rng = np.random.default_rng(args.seed)

    # Prepare evaluation data
    reward_prompts = countdown_prompts[: args.n_reward_prompts]
    kl_prompt_strs = [p["prompt"] for p in countdown_prompts[: args.n_kl_prompts]]

    rows = []
    for m_id in range(args.n_mosaics):
        if m_id in done_ids:
            continue

        # Sample genotype
        genotype = sample_genotype(n_loci, p_b=0.5, rng=rng)

        # Build state dict with subdivided MLPs
        mosaic_sd = build_subdivided_mlp_state_dict(
            pa_sd,
            pb_sd,
            config,
            layers_to_subdivide,
            args.n_chunks_per_mlp,
            genotype,
            background=args.background,
        )

        # Load into mosaic model
        model_mosaic.load_state_dict(mosaic_sd, strict=True, assign=False)

        # Evaluate phenotypes
        reward = eval_greedy_reward(
            model_mosaic, tokenizer, reward_prompts, batch_size=args.batch_size, device=device
        )
        lm_loss = eval_lm_loss(model_mosaic, pile_ids, batch_size=min(16, args.batch_size), device=device)
        kl = compute_policy_kl(
            model_mosaic, model_pa, tokenizer, kl_prompt_strs, max_new_tokens=80, batch_size=16, device=device
        )

        rows.append(
            {
                "cross": "L2L3_subdivided",
                "granularity": f"L2L3_sub_{args.n_chunks_per_mlp}",
                "seed": args.seed,
                "mosaic_id": m_id,
                "genotype": "".join(str(int(b)) for b in genotype),
                "f_b": float(np.mean(genotype)),
                "reward": reward,
                "lm_loss": lm_loss,
                "kl": kl,
            }
        )

        # Periodically save results
        if len(rows) % 16 == 0 or m_id == args.n_mosaics - 1:
            combined = pd.concat([existing_df, pd.DataFrame(rows)], ignore_index=True)
            combined.to_parquet(out_path, index=False)
            print(
                f"[L2L3_sub s{args.seed}] {m_id + 1}/{args.n_mosaics} "
                f"R={reward:.3f} loss={lm_loss:.4f} KL={kl:.4f}",
                flush=True,
            )

    # Final save if there are remaining rows not yet saved
    if rows and (len(rows) % 16 != 0):
        combined = pd.concat([existing_df, pd.DataFrame(rows)], ignore_index=True)
        combined.to_parquet(out_path, index=False)

    print(f"Done. Results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
