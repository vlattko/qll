import argparse
import json
import os

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Build a probe set from pile-uncopyrighted and countdown eval data.")
    parser.add_argument("--model", type=str, default="EleutherAI/pythia-1b-deduped")
    parser.add_argument("--n-pile", type=int, default=2000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--n-countdown", type=int, default=500)
    parser.add_argument("--eval-parquet", type=str, default="data/countdown_eval.parquet")
    parser.add_argument("--out", type=str, default="data/probe_set.pt")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Stream pile-uncopyrighted validation split and tokenize into a rolling buffer
    dataset = load_dataset(
        "monology/pile-uncopyrighted",
        data_files={"validation": "val.jsonl.zst"},
        split="validation",
        streaming=True,
    )

    buffer = []
    needed = args.n_pile * args.seq_len
    for example in dataset:
        text = example.get("text", "")
        if not text:
            continue
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        buffer.extend(tokens)
        if len(buffer) >= needed:
            break

    buffer = buffer[:needed]
    if len(buffer) < needed:
        raise RuntimeError(
            f"Not enough tokens streamed from pile-uncopyrighted: got {len(buffer)}, need {needed}"
        )

    pile_input_ids = torch.tensor(buffer, dtype=torch.long).view(args.n_pile, args.seq_len)

    # Load countdown eval rows
    import pandas as pd
    df = pd.read_parquet(args.eval_parquet)
    countdown_prompts = []
    for _, row in df.head(args.n_countdown).iterrows():
        rec = {"prompt": str(row.get("prompt", ""))}
        if "ans" in row and pd.notna(row["ans"]):
            rec["ans"] = int(row["ans"])
        else:
            nums_val = row.get("nums", [])
            rec["nums"] = nums_val.tolist() if hasattr(nums_val, "tolist") else list(nums_val)
            rec["target"] = int(row["target"]) if row.get("target") is not None else None
            rec["expr"] = row.get("expr", None)
        countdown_prompts.append(rec)

    out_dict = {
        "pile_input_ids": pile_input_ids,
        "countdown_prompts": countdown_prompts,
        "model": args.model,
        "seq_len": args.seq_len,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True) if os.path.dirname(args.out) else None
    torch.save(out_dict, args.out)


if __name__ == "__main__":
    main()
