"""Quick Gate G1 base check for Qwen2.5-0.5B (easier cd3/mod15) and Qwen2.5-1.5B."""
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.test_cot_base import CD3_COT_PREFIX, MOD_COT_PREFIX, eval_set, make_cd3, make_mod
from data.countdown_gen import solve_countdown
import pandas as pd


def make_cd3_easy(n=128, max_num=12, seed=123):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        nums = [rng.randint(1, max_num) for _ in range(3)]
        target = rng.randint(5, 60)
        expr, _ = solve_countdown(nums, target)
        if expr is not None:
            prompt = CD3_COT_PREFIX + f"Numbers: {nums} | Target: {target}\nShow steps briefly, then end with <answer>EXPR</answer>.\n"
            rows.append({"prompt": prompt, "nums": nums, "target": target})
    return rows


def main():
    cd3_easy = make_cd3_easy(128, 12)
    mod15 = make_mod(128, 15)
    cd3 = make_cd3(128)
    df4 = pd.read_parquet("data/countdown_eval.parquet").head(128).to_dict("records")
    from data.calibrate_g1 import FEWSHOT_4
    for r in df4:
        r["prompt"] = FEWSHOT_4 + r["prompt"]

    for mid in ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"]:
        print(f"=== {mid} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
        tests = [("cd3_easy12", cd3_easy, "cd"), ("mod15_cot", mod15, "mod")]
        if "1.5B" in mid:
            tests += [("cd3_std", cd3, "cd"), ("cd4_3sh", df4, "cd"), ("mod30_cot", make_mod(128, 30), "mod")]
        for name, rows, mode in tests:
            acc, fmt = eval_set(m, tok, rows, mode)
            print(f"  {name:15s}: acc={acc:.4f} fmt={fmt:.4f}", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
