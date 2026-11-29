"""Modular arithmetic CoT dataset generator & reward function (Gate G1 fallback task)."""
import argparse
import os
import random
import re
import pandas as pd

FEWSHOT_PREFIX = (
    "Compute (3 * 4 + 5) mod 7. Show steps briefly, then end with <answer>INT</answer>.\n"
    "3 * 4 = 12, 12 + 5 = 17, 17 mod 7 = 3.\n<answer>3</answer>\n\n"
    "Compute (6 * 7 + 4) mod 11. Show steps briefly, then end with <answer>INT</answer>.\n"
    "6 * 7 = 42, 42 + 4 = 46, 46 mod 11 = 2.\n<answer>2</answer>\n\n"
    "Compute (5 * 5 + 3) mod 13. Show steps briefly, then end with <answer>INT</answer>.\n"
    "5 * 5 = 25, 25 + 3 = 28, 28 mod 13 = 2.\n<answer>2</answer>\n\n"
)

MODULI = [3, 5, 7, 11, 13]


def score_modarith(completion: str, ans: int) -> tuple[float, bool]:
    """Score completion: 1.1 if exact first-block answer, 0.1 if valid tag only, 0.0 otherwise."""
    head = completion.split("\n\n")[0]
    m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", head)
    if not m:
        return 0.0, False
    try:
        val = int(m.group(1))
    except ValueError:
        return 0.1, False
    if val == int(ans):
        return 1.1, True
    return 0.1, False


def make_modarith_reward_fn(length_penalty: float = 0.0, length_threshold: int = 64, tokenizer=None):
    """Return TRL-compatible reward function for modular arithmetic completions."""

    def reward_func(completions, ans, **kwargs):
        rewards = []
        for comp, tgt in zip(completions, ans):
            sc, _ = score_modarith(comp, int(tgt))
            if length_penalty != 0.0 and tokenizer is not None:
                n_tok = len(tokenizer.encode(comp, add_special_tokens=False))
                if n_tok > length_threshold:
                    sc += length_penalty * (n_tok - length_threshold)
            rewards.append(float(sc))
        return rewards

    return reward_func


def generate_split(n: int, seed: int, max_v: int = 12) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    seen = set()
    # Allow duplicates once domain (12^3 * 5 = 8640) saturates while keeping clean coverage
    for i in range(n):
        a = rng.randint(1, max_v)
        b = rng.randint(1, max_v)
        c = rng.randint(1, max_v)
        p = rng.choice(MODULI)
        if i < 6000:
            while (a, b, c, p) in seen:
                a = rng.randint(1, max_v)
                b = rng.randint(1, max_v)
                c = rng.randint(1, max_v)
                p = rng.choice(MODULI)
            seen.add((a, b, c, p))
        ab = a * b
        total = ab + c
        ans = total % p
        ap, bp, cp = a % p, b % p, c % p
        prompt = FEWSHOT_PREFIX + f"Compute ({a} * {b} + {c}) mod {p}. Show steps briefly, then end with <answer>INT</answer>.\n"
        style_a = f"{a} * {b} = {ab}, {ab} + {c} = {total}, {total} mod {p} = {ans}.\n<answer>{ans}</answer>"
        style_b = f"{a} mod {p} = {ap}, {b} mod {p} = {bp}, {c} mod {p} = {cp}, ({ap}*{bp}+{cp}) mod {p} = {ans}.\n<answer>{ans}</answer>"
        rows.append({"prompt": prompt, "ans": ans, "style_a": style_a, "style_b": style_b})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-v", type=int, default=12)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # Disjoint eval holdout first so train doesn't overlap eval tuples
    rng = random.Random(args.seed)
    all_tuples = [
        (a, b, c, p)
        for a in range(1, args.max_v + 1)
        for b in range(1, args.max_v + 1)
        for c in range(1, args.max_v + 1)
        for p in MODULI
    ]
    rng.shuffle(all_tuples)
    eval_tuples = all_tuples[: args.n_eval]
    train_pool = all_tuples[args.n_eval :]

    def build_df(tuples_list):
        rows = []
        for a, b, c, p in tuples_list:
            ab = a * b
            total = ab + c
            ans = total % p
            ap, bp, cp = a % p, b % p, c % p
            prompt = FEWSHOT_PREFIX + f"Compute ({a} * {b} + {c}) mod {p}. Show steps briefly, then end with <answer>INT</answer>.\n"
            style_a = f"{a} * {b} = {ab}, {ab} + {c} = {total}, {total} mod {p} = {ans}.\n<answer>{ans}</answer>"
            style_b = f"{a} mod {p} = {ap}, {b} mod {p} = {bp}, {c} mod {p} = {cp}, ({ap}*{bp}+{cp}) mod {p} = {ans}.\n<answer>{ans}</answer>"
            rows.append({"prompt": prompt, "ans": ans, "style_a": style_a, "style_b": style_b})
        return pd.DataFrame(rows)

    train_tuples = (train_pool * ((args.n_train // len(train_pool)) + 1))[: args.n_train]
    rng.shuffle(train_tuples)
    df_train = build_df(train_tuples)
    df_eval = build_df(eval_tuples)
    df_train.to_parquet(os.path.join(args.out_dir, "modarith_train.parquet"), index=False)
    df_eval.to_parquet(os.path.join(args.out_dir, "modarith_eval.parquet"), index=False)
    print(f"Wrote modarith_train={len(df_train)}, modarith_eval={len(df_eval)} (disjoint eval, max_v={args.max_v})", flush=True)


if __name__ == "__main__":
    main()
