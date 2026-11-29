"""Measure pretraining LD trajectory (CKA, depth lambda, Meff, autocorr, probes) across HF revisions."""
from __future__ import annotations

import argparse
import gc
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics.autocorr import positional_autocorrelation
from metrics.cka import depth_ld_decay, same_layer_cka
from metrics.eval_checkpoint import extract_hidden_states
from metrics.meff import compute_meff
from metrics.probes import build_probe_labels, fit_linear_probe


def _step_num(rev: str) -> int:
    m = re.search(r"(\d+)$", rev)
    return int(m.group(1)) if m else -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-1b-deduped")
    ap.add_argument("--revisions", default="step0,step1000,step8000,step32000,step143000")
    ap.add_argument("--probe-pt", default="data/probe_set_pythia.pt")
    ap.add_argument("--n-seqs", type=int, default=300)
    ap.add_argument("--out-parquet", default="results/pretrain_ld.parquet")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    revs = [r.strip() for r in args.revisions.split(",") if r.strip()]
    bundle = torch.load(args.probe_pt, map_location="cpu", weights_only=False)
    pile_ids = bundle["pile_input_ids"][: args.n_seqs]

    tok = AutoTokenizer.from_pretrained(args.model)
    labels = build_probe_labels(pile_ids, tok)

    # Reference final revision activations
    final_rev = revs[-1]
    print(f"[pretrain_ld] loading ref revision {final_rev}...", flush=True)
    m_ref = AutoModelForCausalLM.from_pretrained(args.model, revision=final_rev, torch_dtype=torch.bfloat16).to(device).eval()
    ref_acts, _ = extract_hidden_states(m_ref, pile_ids, batch_size=16, device=device)
    ref_flat = [a.reshape(-1, a.shape[-1]).to(device) for a in ref_acts]
    del m_ref, ref_acts
    torch.cuda.empty_cache()
    gc.collect()

    rows = []
    for rev in revs:
        step = _step_num(rev)
        print(f"[pretrain_ld] evaluating {args.model}@{rev} (step={step})...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=rev, torch_dtype=torch.bfloat16).to(device).eval()
        acts, lm_loss = extract_hidden_states(model, pile_ids, batch_size=16, device=device)
        del model
        torch.cuda.empty_cache()
        gc.collect()

        c_flat = [a.reshape(-1, a.shape[-1]).to(device) for a in acts]
        cka_fin = same_layer_cka(ref_flat, c_flat)
        ld = depth_ld_decay(c_flat, max_k=8)
        del c_flat

        rows.append({"revision": rev, "step": step, "layer": -1, "metric": "lm_loss", "value": float(lm_loss)})
        rows.append({"revision": rev, "step": step, "layer": -1, "metric": "depth_ld_lambda", "value": float(ld["lambda"])})

        n_layers = len(acts)
        probe_layers = sorted({0, 1, 2, 3, n_layers // 2, n_layers - 1})
        for l_idx, layer_tensor in enumerate(acts):
            rows.append({"revision": rev, "step": step, "layer": l_idx, "metric": "cka_to_final", "value": float(cka_fin[l_idx])})
            if l_idx < len(ld["per_layer_k1"]):
                rows.append({"revision": rev, "step": step, "layer": l_idx, "metric": "cka_next_layer", "value": float(ld["per_layer_k1"][l_idx])})

            ac = positional_autocorrelation(layer_tensor.to(device), max_d=64)
            rows.append({"revision": rev, "step": step, "layer": l_idx, "metric": "autocorr_xi", "value": float(ac["xi"])})
            rows.append({"revision": rev, "step": step, "layer": l_idx, "metric": "autocorr_decay_rate", "value": float(ac["decay_rate"])})

            flat_x = layer_tensor.reshape(-1, layer_tensor.shape[-1])
            step_sub = max(1, flat_x.shape[0] // 16384)
            me = compute_meff(flat_x[::step_sub].to(device))
            rows.append({"revision": rev, "step": step, "layer": l_idx, "metric": "meff", "value": float(me["meff"])})
            rows.append({"revision": rev, "step": step, "layer": l_idx, "metric": "participation_ratio", "value": float(me["pr"])})

            if l_idx in probe_layers:
                for p_name, p_info in labels.items():
                    X_v = flat_x[p_info["valid_indices"]]
                    tr_i, va_i = p_info["train_idx"], p_info["val_idx"]
                    y = torch.as_tensor(p_info["labels"], dtype=torch.long)
                    _, acc_cap = fit_linear_probe(X_v[tr_i], y[tr_i], X_v[va_i], y[va_i], int(p_info["num_classes"]), epochs=25, device=device)
                    rows.append({"revision": rev, "step": step, "layer": l_idx, "metric": f"probe_capacity_{p_name}", "value": float(acc_cap)})

    out_p = Path(args.out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_p, index=False)
    print(f"[pretrain_ld] saved {len(df)} rows to {out_p}", flush=True)
    for rev in revs:
        sub = df[df["revision"] == rev]
        lam = sub[sub["metric"] == "depth_ld_lambda"]["value"].iloc[0]
        lml = sub[sub["metric"] == "lm_loss"]["value"].iloc[0]
        me0 = sub[(sub["metric"] == "meff") & (sub["layer"] == 0)]["value"].iloc[0]
        me_mid = sub[(sub["metric"] == "meff") & (sub["layer"] == n_layers // 2)]["value"].iloc[0]
        print(f"  {rev}: lm_loss={lml:.4f} lambda={lam:.2f} meff_L0={me0:.1f} meff_Lmid={me_mid:.1f}", flush=True)


if __name__ == "__main__":
    main()
