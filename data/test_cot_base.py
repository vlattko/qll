"""Test base accuracy with CoT 3-shot prompts for Modular Arithmetic and 3-num Countdown."""
import random
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.countdown_gen import score_completion, solve_countdown
from data.modarith_gen import score_modarith

MOD_COT_PREFIX = (
    "Compute (3 * 4 + 5) mod 7. Show steps briefly, then end with <answer>INT</answer>.\n"
    "3 * 4 = 12, 12 + 5 = 17, 17 mod 7 = 3.\n<answer>3</answer>\n\n"
    "Compute (6 * 7 + 4) mod 11. Show steps briefly, then end with <answer>INT</answer>.\n"
    "6 * 7 = 42, 42 + 4 = 46, 46 mod 11 = 2.\n<answer>2</answer>\n\n"
    "Compute (5 * 5 + 3) mod 13. Show steps briefly, then end with <answer>INT</answer>.\n"
    "5 * 5 = 25, 25 + 3 = 28, 28 mod 13 = 2.\n<answer>2</answer>\n\n"
)

CD3_COT_PREFIX = (
    "Numbers: [4, 6, 10] | Target: 20\n"
    "Show steps briefly, then end with <answer>EXPR</answer>.\n"
    "4 + 6 = 10, 10 + 10 = 20.\n<answer>((4+6)+10)</answer>\n\n"
    "Numbers: [3, 8, 5] | Target: 19\n"
    "Show steps briefly, then end with <answer>EXPR</answer>.\n"
    "3 * 8 = 24, 24 - 5 = 19.\n<answer>((3*8)-5)</answer>\n\n"
    "Numbers: [12, 3, 7] | Target: 11\n"
    "Show steps briefly, then end with <answer>EXPR</answer>.\n"
    "12 / 3 = 4, 4 + 7 = 11.\n<answer>((12/3)+7)</answer>\n\n"
)

MOD_EASY_PREFIX = (
    "Compute (3 * 4 + 5) mod 7. Show steps briefly, then end with <answer>INT</answer>.\n"
    "3 * 4 = 12, 12 + 5 = 17, 17 mod 7 = 3.\n<answer>3</answer>\n\n"
    "Compute (6 * 7 + 4) mod 11. Show steps briefly, then end with <answer>INT</answer>.\n"
    "6 * 7 = 42, 42 + 4 = 46, 46 mod 11 = 2.\n<answer>2</answer>\n\n"
    "Compute (5 * 5 + 3) mod 13. Show steps briefly, then end with <answer>INT</answer>.\n"
    "5 * 5 = 25, 25 + 3 = 28, 28 mod 13 = 2.\n<answer>2</answer>\n\n"
)


def make_mod(n=128, max_v=30, seed=7):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        a, b, c = rng.randint(1, max_v), rng.randint(1, max_v), rng.randint(1, max_v)
        p = rng.choice([3, 5, 7, 11, 13] if max_v <= 15 else [7, 11, 13, 17])
        prompt = MOD_COT_PREFIX + f"Compute ({a} * {b} + {c}) mod {p}. Show steps briefly, then end with <answer>INT</answer>.\n"
        rows.append({"prompt": prompt, "ans": (a * b + c) % p})
    return rows


def make_cd3(n=128, seed=123):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        nums = [rng.randint(1, 25) for _ in range(3)]
        target = rng.randint(10, 150)
        expr, _ = solve_countdown(nums, target)
        if expr is not None:
            prompt = CD3_COT_PREFIX + f"Numbers: {nums} | Target: {target}\nShow steps briefly, then end with <answer>EXPR</answer>.\n"
            rows.append({"prompt": prompt, "nums": nums, "target": target})
    return rows


def eval_set(model, tok, rows, mode):
    accs, fmts = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            batch = rows[i : i + 64]
            enc = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to("cuda")
            plen = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, r in enumerate(batch):
                comp = tok.decode(out[j, plen:], skip_special_tokens=True)
                # Cut at double newline so fewshot continuation doesn't interfere
                comp_cut = comp.split("\n\n")[0]
                if mode == "mod":
                    sc, ok = score_modarith(comp_cut, r["ans"])
                else:
                    sc, ok = score_completion(comp_cut, r["nums"], r["target"])
                accs.append(float(ok))
                fmts.append(float(sc >= 0.1))
    return sum(accs) / len(accs), sum(fmts) / len(fmts)


def main():
    mod30 = make_mod(128, 30)
    mod12 = make_mod(128, 12)
    cd3 = make_cd3(128)
    for mid in ["EleutherAI/pythia-1b-deduped", "Qwen/Qwen2.5-0.5B"]:
        print(f"=== {mid} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
        for name, rows, mode in [("mod_max30_cot", mod30, "mod"), ("mod_max12_cot", mod12, "mod"), ("cd3_cot", cd3, "cd")]:
            acc, fmt = eval_set(m, tok, rows, mode)
            print(f"  {name:15s}: acc={acc:.4f} fmt={fmt:.4f}", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
