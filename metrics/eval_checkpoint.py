"""Evaluate all checkpoint metrics (reward, LM loss, KL, weight deltas, CKA, autocorr, Meff, probes)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.countdown_gen import score_completion
from data.modarith_gen import score_modarith
from metrics.autocorr import positional_autocorrelation
from metrics.cka import depth_ld_decay, same_layer_cka
from metrics.kl import compute_policy_kl
from metrics.meff import compute_meff
from metrics.probes import build_probe_labels, eval_frozen_probe, fit_linear_probe
from metrics.weights import compute_weight_deltas


@torch.no_grad()
def extract_hidden_states(
    model,
    input_ids: torch.Tensor,
    batch_size: int = 16,
    device: str = "cuda",
) -> tuple[list[torch.Tensor], float]:
    """Return per-layer residual stream activations [N_seq, seq_len, d_model] (CPU float32) and LM loss."""
    model.eval()
    num_layers = model.config.num_hidden_layers
    chunks: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    total_loss = 0.0
    total_tok = 0

    for i in range(0, input_ids.shape[0], batch_size):
        x = input_ids[i : i + batch_size].to(device)
        out = model(input_ids=x, labels=x, output_hidden_states=True)
        n_tok = x.shape[0] * (x.shape[1] - 1)
        total_loss += float(out.loss.item()) * n_tok
        total_tok += n_tok
        # out.hidden_states[0] is embedding output; [1..L] are post-block residual streams
        for l in range(num_layers):
            chunks[l].append(out.hidden_states[l + 1].detach().float().cpu())

    acts = [torch.cat(chunks[l], dim=0) for l in range(num_layers)]
    return acts, total_loss / max(total_tok, 1)


@torch.no_grad()
def eval_task_reward(
    model,
    tokenizer,
    prompts_meta: list[dict],
    batch_size: int = 32,
    max_new_tokens: int = 80,
    device: str = "cuda",
) -> float:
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
    for i in range(0, len(prompts_meta), batch_size):
        batch = prompts_meta[i : i + batch_size]
        enc = tokenizer([p["prompt"] for p in batch], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=gen_eos,
            pad_token_id=tokenizer.pad_token_id,
        )
        for j, item in enumerate(batch):
            comp = tokenizer.decode(out[j, plen:], skip_special_tokens=True)
            if "ans" in item:
                r, _ = score_modarith(comp, int(item["ans"]))
            else:
                r, _ = score_completion(comp, list(item["nums"]), int(item["target"]))
            rewards.append(r)
    tokenizer.padding_side = old_side
    return float(np.mean(rewards)) if rewards else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate all metrics on one checkpoint")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--matched", action="store_true")
    ap.add_argument("--ckpt-path", required=True)
    ap.add_argument("--parent-path", required=True)
    ap.add_argument("--base-path", default="EleutherAI/pythia-1b-deduped")
    ap.add_argument("--probe-pt", default="data/probe_set.pt")
    ap.add_argument("--eval-parquet", default="data/countdown_eval.parquet")
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--n-pile-acts", type=int, default=256)
    ap.add_argument("--out-parquet", default="results/metrics.parquet")
    ap.add_argument("--base-cache-dir", default="results/base_cache")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe = torch.load(args.probe_pt, map_location="cpu", weights_only=False)
    pile_ids = probe["pile_input_ids"]
    pile_acts_ids = pile_ids[: args.n_pile_acts]

    eval_df = pd.read_parquet(args.eval_parquet).head(args.n_eval)
    cols = [c for c in ("prompt", "nums", "target", "ans") if c in eval_df.columns]
    eval_prompts = eval_df[cols].to_dict("records")

    tokenizer = AutoTokenizer.from_pretrained(args.base_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Cache or load base activations & frozen base probes
    cache_dir = Path(args.base_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_acts_file = cache_dir / f"base_acts_{args.n_pile_acts}.pt"
    probe_labels_file = cache_dir / f"probe_labels_{args.n_pile_acts}.pt"

    if not base_acts_file.exists() or not probe_labels_file.exists():
        m_base = AutoModelForCausalLM.from_pretrained(args.base_path, torch_dtype=torch.bfloat16).to(device)
        base_acts, base_loss = extract_hidden_states(m_base, pile_acts_ids, device=device)
        torch.save({"acts": base_acts, "loss": base_loss}, base_acts_file)
        del m_base
        torch.cuda.empty_cache()

        labels = build_probe_labels(pile_acts_ids, tokenizer, max_tokens=50000, top_k_vocab=1000)
        base_probes = {}
        for l_idx, layer_tensor in enumerate(base_acts):
            flat_x = layer_tensor.reshape(-1, layer_tensor.shape[-1])
            base_probes[l_idx] = {}
            for p_name, p_info in labels.items():
                valid_idx = p_info["valid_indices"]
                X_v = flat_x[valid_idx]
                tr_i, va_i = p_info["train_idx"], p_info["val_idx"]
                y = torch.as_tensor(p_info["labels"], dtype=torch.long)
                n_cls = int(p_info["num_classes"])
                mod, acc = fit_linear_probe(X_v[tr_i], y[tr_i], X_v[va_i], y[va_i], n_cls, epochs=25, device=device)
                base_probes[l_idx][p_name] = {"state_dict": {k: v.cpu() for k, v in mod.state_dict().items()}, "num_classes": n_cls, "base_acc": acc}
        torch.save({"labels": labels, "probes": base_probes}, probe_labels_file)

    base_bundle = torch.load(base_acts_file, map_location="cpu", weights_only=False)
    base_acts = base_bundle["acts"]
    probe_bundle = torch.load(probe_labels_file, map_location="cpu", weights_only=False)
    labels = probe_bundle["labels"]
    base_probes = probe_bundle["probes"]

    # Load parent & checkpoint
    is_base_parent = Path(args.parent_path) == Path(args.base_path) or args.parent_path == args.base_path
    m_parent = AutoModelForCausalLM.from_pretrained(args.parent_path, torch_dtype=torch.bfloat16).to(device)
    parent_sd = {k: v.detach().cpu() for k, v in m_parent.state_dict().items()}
    if is_base_parent:
        parent_acts = base_acts
    else:
        parent_acts, _ = extract_hidden_states(m_parent, pile_acts_ids, device=device)

    m_ckpt = AutoModelForCausalLM.from_pretrained(args.ckpt_path, torch_dtype=torch.bfloat16).to(device)
    ckpt_sd = {k: v.detach().cpu() for k, v in m_ckpt.state_dict().items()}

    # Global metrics
    reward = eval_task_reward(m_ckpt, tokenizer, eval_prompts, device=device)
    ckpt_acts, lm_loss = extract_hidden_states(m_ckpt, pile_acts_ids, device=device)
    kl_prompts = [p["prompt"] for p in eval_prompts[:200]]
    kl_parent = compute_policy_kl(m_ckpt, m_parent, tokenizer, kl_prompts, max_new_tokens=80, batch_size=16, device=device)

    del m_parent
    torch.cuda.empty_cache()

    if is_base_parent:
        kl_base = kl_parent
        base_sd = parent_sd
    else:
        m_base = AutoModelForCausalLM.from_pretrained(args.base_path, torch_dtype=torch.bfloat16).to(device)
        base_sd = {k: v.detach().cpu() for k, v in m_base.state_dict().items()}
        kl_base = compute_policy_kl(m_ckpt, m_base, tokenizer, kl_prompts, max_new_tokens=80, batch_size=16, device=device)
        del m_base
        torch.cuda.empty_cache()

    del m_ckpt
    torch.cuda.empty_cache()

    rows = []

    def add(layer, metric, value):
        rows.append(
            {
                "arm": args.arm,
                "seed": args.seed,
                "step": args.step,
                "matched": bool(args.matched),
                "layer": layer,
                "metric": metric,
                "value": float(value),
            }
        )

    add(None, "reward", reward)
    add(None, "lm_loss", lm_loss)
    add(None, "kl_to_parent", kl_parent)
    add(None, "kl_to_base", kl_base)

    # Weight deltas aggregated per layer (vs parent, and vs base when parent != base)
    w_deltas = compute_weight_deltas(parent_sd, ckpt_sd)
    w_df = pd.DataFrame(w_deltas)
    if not w_df.empty:
        add(None, "weight_frac_changed_global", float((w_df["frac_changed"] * w_df["numel"]).sum() / w_df["numel"].sum()))
        for l_val, grp in w_df.dropna(subset=["layer"]).groupby("layer"):
            tot_n = grp["numel"].sum()
            add(int(l_val), "weight_rel_frob", float((grp["rel_frob"] * grp["numel"]).sum() / tot_n))
            add(int(l_val), "weight_frac_changed", float((grp["frac_changed"] * grp["numel"]).sum() / tot_n))

    w_df_base = w_df if is_base_parent else pd.DataFrame(compute_weight_deltas(base_sd, ckpt_sd))
    if not w_df_base.empty:
        add(None, "weight_frac_changed_to_base_global", float((w_df_base["frac_changed"] * w_df_base["numel"]).sum() / w_df_base["numel"].sum()))
        for l_val, grp in w_df_base.dropna(subset=["layer"]).groupby("layer"):
            tot_n = grp["numel"].sum()
            add(int(l_val), "weight_rel_frob_to_base", float((grp["rel_frob"] * grp["numel"]).sum() / tot_n))
            add(int(l_val), "weight_frac_changed_to_base", float((grp["frac_changed"] * grp["numel"]).sum() / tot_n))

    # CKA & Depth LD decay (on GPU for speed)
    print(f"[eval_checkpoint] computing CKA, autocorr, Meff, and probes on {device}...", flush=True)
    p_flat = [a.reshape(-1, a.shape[-1]).to(device) for a in parent_acts]
    b_flat = [a.reshape(-1, a.shape[-1]).to(device) for a in base_acts]
    c_flat = [a.reshape(-1, a.shape[-1]).to(device) for a in ckpt_acts]
    cka_parent = same_layer_cka(p_flat, c_flat)
    cka_base = same_layer_cka(b_flat, c_flat)
    ld = depth_ld_decay(c_flat, max_k=8)
    del p_flat, b_flat, c_flat
    add(None, "depth_ld_lambda", ld["lambda"])

    # Per-layer representation metrics & probes
    for l_idx, layer_tensor in enumerate(ckpt_acts):
        add(l_idx, "cka_to_parent", cka_parent[l_idx])
        add(l_idx, "cka_to_base", cka_base[l_idx])
        if l_idx < len(ld["per_layer_k1"]):
            add(l_idx, "cka_next_layer", ld["per_layer_k1"][l_idx])

        ac = positional_autocorrelation(layer_tensor.to(device), max_d=64)
        add(l_idx, "autocorr_decay_rate", ac["decay_rate"])
        add(l_idx, "autocorr_xi", ac["xi"])

        flat_x = layer_tensor.reshape(-1, layer_tensor.shape[-1])
        # Subsample up to 16384 tokens for Meff correlation matrix on GPU
        step_sub = max(1, flat_x.shape[0] // 16384)
        me = compute_meff(flat_x[::step_sub].to(device))
        add(l_idx, "meff", me["meff"])
        add(l_idx, "participation_ratio", me["pr"])

        for p_name, p_info in labels.items():
            valid_idx = p_info["valid_indices"]
            X_v = flat_x[valid_idx]
            tr_i, va_i = p_info["train_idx"], p_info["val_idx"]
            y = torch.as_tensor(p_info["labels"], dtype=torch.long)
            n_cls = int(p_info["num_classes"])

            # Transfer from frozen base probe
            bp_meta = base_probes[l_idx][p_name]
            frozen = torch.nn.Linear(X_v.shape[1], bp_meta["num_classes"])
            frozen.load_state_dict(bp_meta["state_dict"])
            acc_tr = eval_frozen_probe(frozen, X_v[va_i], y[va_i], device=device)
            add(l_idx, f"probe_transfer_{p_name}", acc_tr)

            # Retrained capacity
            _, acc_cap = fit_linear_probe(X_v[tr_i], y[tr_i], X_v[va_i], y[va_i], n_cls, epochs=25, device=device)
            add(l_idx, f"probe_capacity_{p_name}", acc_cap)

    out_path = Path(args.out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if out_path.exists():
        old_df = pd.read_parquet(out_path)
        mask = ~((old_df["arm"] == args.arm) & (old_df["seed"] == args.seed) & (old_df["step"] == args.step))
        new_df = pd.concat([old_df[mask], new_df], ignore_index=True)
    new_df.to_parquet(out_path, index=False)
    print(f"[eval_checkpoint] {args.arm} s{args.seed} step={args.step}: reward={reward:.4f} lm_loss={lm_loss:.4f} kl={kl_parent:.4f}")


if __name__ == "__main__":
    main()
