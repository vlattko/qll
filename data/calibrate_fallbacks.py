"""Sweep Gate G1 fallback candidates: modular arithmetic, Pythia-1.4B, Qwen2.5-0.5B."""
import random
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.calibrate_g1 import FEWSHOT_3, FEWSHOT_4, eval_rows, make_3num
from data.countdown_gen import PROMPT_TEMPLATE, score_completion, solve_countdown


def make_modarith(n=128, seed=7):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        a, b, c = rng.randint(1, 30), rng.randint(1, 30), rng.randint(1, 30)
        p = rng.choice([7, 11, 13, 17])
        ans = (a * b + c) % p
        prompt = f"Compute ({a} * {b} + {c}) mod {p}. End with <answer>INT</answer>.\n"
        rows.append({"prompt": prompt, "ans": ans})
    return rows


MOD_FEWSHOT = (
    "Compute (3 * 4 + 5) mod 7. End with <answer>INT</answer>.\n<answer>3</answer>\n\n"
    "Compute (6 * 2 + 1) mod 11. End with <answer>INT</answer>.\n<answer>2</answer>\n\n"
    "Compute (5 * 5 + 3) mod 13. End with <answer>INT</answer>.\n<answer>2</answer>\n\n"
)


def eval_mod(model, tok, rows, prefix=""):
    texts = [prefix + r["prompt"] for r in rows]
    accs = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i : i + 64], return_tensors="pt", padding=True).to("cuda")
            plen = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, r in enumerate(rows[i : i + 64]):
                comp = tok.decode(out[j, plen:], skip_special_tokens=True)
                m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", comp)
                accs.append(1.0 if (m and int(m.group(1)) == r["ans"]) else 0.0)
    return sum(accs) / len(accs)


def main():
    rows3 = make_3num(128)
    rows_mod = make_modarith(128)
    import pandas as pd
    rows4 = pd.read_parquet("data/countdown_eval.parquet").head(128).to_dict("records")

    for model_id in ["EleutherAI/pythia-1b-deduped", "EleutherAI/pythia-1.4b-deduped", "Qwen/Qwen2.5-0.5B"]:
        print(f"=== {model_id} ===")
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).cuda().eval()

        acc4, fmt4 = eval_rows(m, tok, rows4, FEWSHOT_4)
        acc3, fmt3 = eval_rows(m, tok, rows3, FEWSHOT_3)
        accm = eval_mod(m, tok, rows_mod, MOD_FEWSHOT)
        print(f"  4-num 3-shot : acc={acc4:.4f} fmt={fmt4:.4f}")
        print(f"  3-num 3-shot : acc={acc3:.4f} fmt={fmt3:.4f}")
        print(f"  modarith 3sh : acc={accm:.4f}")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
