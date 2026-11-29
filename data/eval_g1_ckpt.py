"""Evaluate exact accuracy and format compliance of a checkpoint on countdown or modarith eval parquet."""
import argparse
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.countdown_gen import score_completion
from data.modarith_gen import score_modarith


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-parquet", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    args = ap.parse_args()

    df = pd.read_parquet(args.eval_parquet).head(args.n)
    rows = df.to_dict("records")
    is_mod = "ans" in df.columns

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16).cuda().eval()

    exact, fmt = 0, 0
    with torch.no_grad():
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i : i + args.batch_size]
            prompts = [r["prompt"] for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            plen = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            for j, r in enumerate(batch):
                comp = tok.decode(out[j, plen:], skip_special_tokens=True)
                if is_mod:
                    sc, ok = score_modarith(comp, int(r["ans"]))
                else:
                    sc, ok = score_completion(comp, list(r["nums"]), int(r["target"]))
                exact += int(ok)
                fmt += int(sc >= 0.1)

    n = len(rows)
    print(f"ckpt={args.ckpt} n={n} exact_acc={exact/n:.4f} ({exact}/{n}) fmt={fmt/n:.4f}", flush=True)


if __name__ == "__main__":
    main()
