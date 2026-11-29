"""Verify mosaic model construction across G-layer, G-block, and G-head."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from mosaic.build import build_mosaic_state_dict, list_loci, sample_genotype
from mosaic.qwen2_mosaic import ensure_untied_for_mosaic


def compute_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return model(input_ids=input_ids).logits


def compute_lm_loss(model, input_ids: torch.Tensor, batch_size: int = 16) -> float:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    with torch.no_grad():
        for i in range(0, input_ids.shape[0], batch_size):
            x = input_ids[i : i + batch_size]
            out = model(input_ids=x, labels=x)
            n = x.shape[0] * (x.shape[1] - 1)
            tot_loss += float(out.loss.item()) * n
            tot_tok += n
    return tot_loss / max(tot_tok, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify GPT-NeoX/Pythia mosaic construction")
    ap.add_argument("--pa-path", required=True)
    ap.add_argument("--pb-path", default=None)
    ap.add_argument("--model", default="EleutherAI/pythia-1b-deduped")
    ap.add_argument("--probe-pt", default="data/probe_set.pt")
    ap.add_argument("--n-mosaics", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    model_pa = AutoModelForCausalLM.from_pretrained(args.pa_path, torch_dtype=torch.float32).to(device).eval()
    ensure_untied_for_mosaic(model_pa)
    pa_sd = {k: v.detach().cpu().clone() for k, v in model_pa.state_dict().items()}

    if args.pb_path:
        model_pb = AutoModelForCausalLM.from_pretrained(args.pb_path, torch_dtype=torch.float32).to(device).eval()
        ensure_untied_for_mosaic(model_pb)
    else:
        print("No --pb-path provided; creating synthetic Pb (Gaussian noise std=1e-3)...")
        model_pb = copy.deepcopy(model_pa)
        ensure_untied_for_mosaic(model_pb)
        with torch.no_grad():
            for p in model_pb.parameters():
                p.add_(torch.randn_like(p) * 1e-3)
    pb_sd = {k: v.detach().cpu().clone() for k, v in model_pb.state_dict().items()}

    if Path(args.probe_pt).exists():
        probe = torch.load(args.probe_pt, map_location="cpu", weights_only=False)
        pile_ids = probe["pile_input_ids"]
        logit_seq = pile_ids[:8, :64].to(device)
        loss_seq = pile_ids[:64, :128].to(device)
    else:
        logit_seq = torch.randint(0, model_pa.config.vocab_size, (8, 64), device=device)
        loss_seq = torch.randint(0, model_pa.config.vocab_size, (64, 128), device=device)

    logits_pa = compute_logits(model_pa, logit_seq)
    logits_pb = compute_logits(model_pb, logit_seq)
    loss_pa = compute_lm_loss(model_pa, loss_seq)
    loss_pb = compute_lm_loss(model_pb, loss_seq)
    print(f"Parent LM loss: Pa={loss_pa:.4f}, Pb={loss_pb:.4f}")

    model_m = copy.deepcopy(model_pa)
    rng = np.random.default_rng(args.seed)
    L = model_pa.config.num_hidden_layers
    H = model_pa.config.num_attention_heads

    report = {"loss_pa": loss_pa, "loss_pb": loss_pb, "granularities": {}}
    for gran in ["G-layer", "G-block", "G-head"]:
        loci = list_loci(
            L,
            H,
            gran,
            num_kv_heads=getattr(model_pa.config, "num_key_value_heads", None),
            model_type=getattr(model_pa.config, "model_type", "gpt_neox"),
        )
        n_loci = len(loci)

        sd0 = build_mosaic_state_dict(pa_sd, pb_sd, model_pa.config, gran, "0" * n_loci)
        model_m.load_state_dict(sd0, strict=True, assign=False)
        diff0 = float((compute_logits(model_m, logit_seq) - logits_pa).abs().max().item())

        sd1 = build_mosaic_state_dict(pa_sd, pb_sd, model_pa.config, gran, "1" * n_loci)
        mismatched = [k for k in pb_sd if float((sd1[k] - pb_sd[k]).abs().max().item()) > 1e-6]
        if mismatched:
            print(f"[{gran}] Mismatched state_dict keys vs Pb:", mismatched)
        model_m.load_state_dict(sd1, strict=True, assign=False)
        diff1 = float((compute_logits(model_m, logit_seq) - logits_pb).abs().max().item())

        assert diff0 < 1e-4, f"{gran} all-0 diff vs Pa = {diff0}"
        assert diff1 < 1e-4, f"{gran} all-1 diff vs Pb = {diff1}"

        losses = []
        for _ in range(args.n_mosaics):
            g = sample_genotype(n_loci, p_b=0.5, rng=rng)
            sdm = build_mosaic_state_dict(pa_sd, pb_sd, model_pa.config, gran, g)
            model_m.load_state_dict(sdm, strict=True, assign=False)
            losses.append(compute_lm_loss(model_m, loss_seq))

        med_loss = float(np.median(losses))
        thresh = 1.05 * max(loss_pa, loss_pb)
        passed = med_loss <= thresh
        print(f"[{gran} | {n_loci} loci] diff0={diff0:.2e} diff1={diff1:.2e} med_loss={med_loss:.4f} (<= {thresh:.4f}) PASS={passed}")
        assert passed, f"{gran} median mosaic loss {med_loss:.4f} > {thresh:.4f}"
        report["granularities"][gran] = {
            "n_loci": n_loci,
            "diff_pa": diff0,
            "diff_pb": diff1,
            "median_loss": med_loss,
            "threshold": thresh,
            "passed": passed,
        }

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MOSAIC VERIFICATION PASSED ALL GRANULARITIES.")


if __name__ == "__main__":
    main()
