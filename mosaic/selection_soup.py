"""Selection-Theory Model Soups (Smith-Hazel Index / GEBV) vs Uniform Model Soups."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mosaic.build import build_mosaic_state_dict, list_loci
from mosaic.phenotype import eval_greedy_reward, eval_lm_loss
from mosaic.qwen2_mosaic import ensure_untied_for_mosaic


def build_locus_weighted_soup(
    pa_sd: dict[str, torch.Tensor],
    pb_sd: dict[str, torch.Tensor],
    alphas: list[float],
    granularity: str,
    config,
) -> dict[str, torch.Tensor]:
    """Interpolate each locus j as (1 - alpha_j) * pa + alpha_j * pb."""
    # Reuse binary masks per locus by comparing against pa_sd / pb_sd via build_mosaic_state_dict
    # For G-layer / G-block, each tensor belongs to exactly one locus, so we can blend per-locus cleanly.
    n_loci = len(alphas)
    out = {k: v.clone() for k, v in pa_sd.items()}
    for j, alpha in enumerate(alphas):
        if alpha <= 0.0:
            continue
        one_hot = ["1" if idx == j else "0" for idx in range(n_loci)]
        # Identify keys belonging to locus j by diffing one-hot mosaic vs pa_sd? Faster: compute directly for G-layer / G-block
        if granularity == "G-layer":
            if j == 0:
                keys = ["model.embed_tokens.weight"]
            elif j == n_loci - 1:
                keys = ["model.norm.weight", "lm_head.weight"]
            else:
                prefix = f"model.layers.{j - 1}."
                keys = [k for k in pb_sd if k.startswith(prefix)]
        elif granularity == "G-block":
            if j == 0:
                keys = ["model.embed_tokens.weight"]
            elif j == n_loci - 1:
                keys = ["model.norm.weight", "lm_head.weight"]
            else:
                layer_idx = (j - 1) // 2
                is_mlp = ((j - 1) % 2) == 1
                prefix = f"model.layers.{layer_idx}."
                has_ff = any(k.startswith(f"{prefix}pre_feedforward_layernorm.") for k in pb_sd)
                if not is_mlp:
                    keys = [
                        k for k in pb_sd
                        if k.startswith(f"{prefix}input_layernorm.")
                        or k.startswith(f"{prefix}self_attn.")
                        or (has_ff and k.startswith(f"{prefix}post_attention_layernorm."))
                    ]
                else:
                    keys = [
                        k for k in pb_sd
                        if k.startswith(f"{prefix}mlp.")
                        or (not has_ff and k.startswith(f"{prefix}post_attention_layernorm."))
                        or k.startswith(f"{prefix}pre_feedforward_layernorm.")
                        or k.startswith(f"{prefix}post_feedforward_layernorm.")
                    ]
        else:
            raise ValueError(f"Continuous locus soup supports G-layer/G-block, got {granularity}")

        a_f = float(alpha)
        for k in keys:
            if k in pb_sd and k in pa_sd:
                out[k] = ((1.0 - a_f) * pa_sd[k].float() + a_f * pb_sd[k].float()).to(pa_sd[k].dtype)
    return out


def average_state_dicts(sds: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out = {}
    n = float(len(sds))
    for k in sds[0]:
        acc = torch.zeros_like(sds[0][k], dtype=torch.float32)
        for sd in sds:
            acc += sd[k].float()
        out[k] = (acc / n).to(sds[0][k].dtype)
    return out


def eval_sd(model, sd, tokenizer, prompts_meta, pile_ids, device, batch_size):
    model.load_state_dict(sd, strict=False)
    rew = eval_greedy_reward(model, tokenizer, prompts_meta, batch_size=batch_size, device=device)
    loss = eval_lm_loss(model, pile_ids, batch_size=min(16, batch_size), device=device)
    return {"exact_acc": float(rew), "lm_loss": float(loss)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Selection-Theory Model Soups vs Uniform Soups")
    ap.add_argument("--pa-path", required=True)
    ap.add_argument("--pb-path", required=True)
    ap.add_argument("--extra-pb-paths", default="", help="Optional comma-separated extra Pb seed paths for multi-seed soup")
    ap.add_argument("--mosaics-parquet", required=True)
    ap.add_argument("--cross-name", default="A0xA2")
    ap.add_argument("--granularity", default="G-block")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lambdas", default="0.0,0.25,0.5,1.0,2.0")
    ap.add_argument("--eval-parquet", default="data/cd3_easy/cd3_eval.parquet")
    ap.add_argument("--eval-offset", type=int, default=128)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--probe-pt", default="data/probe_set.pt")
    ap.add_argument("--n-lm-seqs", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.pa_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    config = AutoConfig.from_pretrained(args.pa_path)
    all_loci = list_loci(
        config.num_hidden_layers,
        config.num_attention_heads,
        args.granularity,
        num_kv_heads=getattr(config, "num_key_value_heads", None),
        model_type=getattr(config, "model_type", "gpt_neox"),
    )
    n_loci = len(all_loci)

    # Fit Ridge GEBVs on training mosaics
    df = pd.read_parquet(args.mosaics_parquet)
    sub = df[(df["cross"] == args.cross_name) & (df["granularity"] == args.granularity) & (df["seed"] == args.seed)]
    if len(sub) == 0:
        raise ValueError(f"No rows for {args.cross_name} | {args.granularity} | seed={args.seed} in {args.mosaics_parquet}")

    X = np.array([[int(c) for c in g] for g in sub["genotype"]], dtype=np.float64)
    if X.shape[1] != n_loci:
        raise ValueError(f"Genotype len {X.shape[1]} != n_loci {n_loci}")

    y_rew = sub["reward"].to_numpy(dtype=np.float64)
    y_loss = sub["lm_loss"].to_numpy(dtype=np.float64)

    alphas_grid = np.logspace(-2, 4, 30)
    beta_rew = RidgeCV(alphas=alphas_grid).fit(X, y_rew).coef_
    beta_loss = RidgeCV(alphas=alphas_grid).fit(X, y_loss).coef_
    z_rew = beta_rew / max(float(np.std(beta_rew)), 1e-12)
    z_loss = beta_loss / max(float(np.std(beta_loss)), 1e-12)

    # Load parents
    model_pa = AutoModelForCausalLM.from_pretrained(args.pa_path, torch_dtype=torch.bfloat16).to(device).eval()
    ensure_untied_for_mosaic(model_pa)
    pa_sd = {k: v.detach().cpu().clone() for k, v in model_pa.state_dict().items()}
    del model_pa

    model_pb = AutoModelForCausalLM.from_pretrained(args.pb_path, torch_dtype=torch.bfloat16).to(device).eval()
    ensure_untied_for_mosaic(model_pb)
    pb_sd = {k: v.detach().cpu().clone() for k, v in model_pb.state_dict().items()}

    # Load held-out eval prompts + probe LM sequences
    eval_df = pd.read_parquet(args.eval_parquet).iloc[args.eval_offset : args.eval_offset + args.n_eval]
    prompts_meta = []
    for _, row in eval_df.iterrows():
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

    probe = torch.load(args.probe_pt, map_location="cpu", weights_only=False)
    pile_ids = probe["pile_input_ids"][: args.n_lm_seqs]

    results = {"cross": args.cross_name, "granularity": args.granularity, "seed": args.seed, "n_train_mosaics": len(sub), "models": {}}

    print("[selection_soup] Evaluating Parent A...")
    results["models"]["parent_a"] = eval_sd(model_pb, pa_sd, tokenizer, prompts_meta, pile_ids, device, args.batch_size)
    print("[selection_soup] Evaluating Parent B...")
    results["models"]["parent_b"] = eval_sd(model_pb, pb_sd, tokenizer, prompts_meta, pile_ids, device, args.batch_size)

    print("[selection_soup] Evaluating Uniform 50/50 Soup (Pa + Pb)...")
    uni_ab = average_state_dicts([pa_sd, pb_sd])
    results["models"]["uniform_soup_ab"] = eval_sd(model_pb, uni_ab, tokenizer, prompts_meta, pile_ids, device, args.batch_size)

    if args.extra_pb_paths.strip():
        extra_sds = [pb_sd]
        for p in args.extra_pb_paths.split(","):
            p = p.strip()
            if not p:
                continue
            m_ex = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16)
            ensure_untied_for_mosaic(m_ex)
            extra_sds.append({k: v.detach().cpu().clone() for k, v in m_ex.state_dict().items()})
            del m_ex
        uni_multi = average_state_dicts(extra_sds)
        results["models"]["uniform_soup_multi_pb"] = eval_sd(model_pb, uni_multi, tokenizer, prompts_meta, pile_ids, device, args.batch_size)

    for lam_str in args.lambdas.split(","):
        lam = float(lam_str.strip())
        idx_score = z_rew - lam * z_loss
        geno = "".join("1" if s > 0 else "0" for s in idx_score)
        n_pb = geno.count("1")

        sd_disc = build_mosaic_state_dict(pa_sd, pb_sd, config=config, granularity=args.granularity, genotype=geno)
        res_d = eval_sd(model_pb, sd_disc, tokenizer, prompts_meta, pile_ids, device, args.batch_size)
        res_d["n_pb_loci"] = n_pb
        res_d["genotype"] = geno
        results["models"][f"qll_discrete_lam_{lam}"] = res_d

        tau = max(float(np.std(idx_score)), 1e-6)
        alphas = [float(1.0 / (1.0 + np.exp(-s / tau))) for s in idx_score]
        sd_cont = build_locus_weighted_soup(pa_sd, pb_sd, alphas, args.granularity, config)
        res_c = eval_sd(model_pb, sd_cont, tokenizer, prompts_meta, pile_ids, device, args.batch_size)
        res_c["mean_alpha"] = float(np.mean(alphas))
        results["models"][f"qll_continuous_lam_{lam}"] = res_c
        print(f"  [lam={lam}] disc: acc={res_d['exact_acc']:.4f} loss={res_d['lm_loss']:.4f} (n_pb={n_pb}) | cont: acc={res_c['exact_acc']:.4f} loss={res_c['lm_loss']:.4f}")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved selection soup results to {out_path}")


if __name__ == "__main__":
    main()
