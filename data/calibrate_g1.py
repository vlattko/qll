"""Gate G1 calibration check: measure base accuracy on 4-num vs 3-num Countdown (0-shot & 3-shot)."""
import random
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.countdown_gen import PROMPT_TEMPLATE, score_completion, solve_countdown

FEWSHOT_4 = (
    "Numbers: [4, 6, 10, 2] | Target: 20\n"
    "Write an arithmetic expression using +, -, *, / (each number at most once) that equals 20. End with <answer>EXPR</answer>.\n"
    "Direct solution:\n<answer>((4+6)+10)</answer>\n\n"
    "Numbers: [3, 8, 5, 1] | Target: 19\n"
    "Write an arithmetic expression using +, -, *, / (each number at most once) that equals 19. End with <answer>EXPR</answer>.\n"
    "Direct solution:\n<answer>((3*8)-5)</answer>\n\n"
    "Numbers: [12, 3, 7, 2] | Target: 11\n"
    "Write an arithmetic expression using +, -, *, / (each number at most once) that equals 11. End with <answer>EXPR</answer>.\n"
    "Direct solution:\n<answer>((12/3)+7)</answer>\n\n"
)

FEWSHOT_3 = (
    "Numbers: [4, 6, 10] | Target: 20\n"
    "Write an arithmetic expression using +, -, *, / (each number at most once) that equals 20. End with <answer>EXPR</answer>.\n"
    "Direct solution:\n<answer>((4+6)+10)</answer>\n\n"
    "Numbers: [3, 8, 5] | Target: 19\n"
    "Write an arithmetic expression using +, -, *, / (each number at most once) that equals 19. End with <answer>EXPR</answer>.\n"
    "Direct solution:\n<answer>((3*8)-5)</answer>\n\n"
    "Numbers: [12, 3, 7] | Target: 11\n"
    "Write an arithmetic expression using +, -, *, / (each number at most once) that equals 11. End with <answer>EXPR</answer>.\n"
    "Direct solution:\n<answer>((12/3)+7)</answer>\n\n"
)


def make_3num(n=128, seed=123):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        nums = [rng.randint(1, 25) for _ in range(3)]
        target = rng.randint(10, 150)
        expr, _ = solve_countdown(nums, target)
        if expr is not None:
            rows.append({"prompt": PROMPT_TEMPLATE.format(nums=nums, target=target), "nums": nums, "target": target})
    return rows


def eval_rows(model, tok, rows, prefix=""):
    texts = [prefix + r["prompt"] for r in rows]
    accs, fmts = [], []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i : i + 64], return_tensors="pt", padding=True).to("cuda")
            plen = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, r in enumerate(rows[i : i + 64]):
                comp = tok.decode(out[j, plen:], skip_special_tokens=True)
                sc, ok = score_completion(comp, list(r["nums"]), int(r["target"]))
                accs.append(1.0 if ok else 0.0)
                fmts.append(1.0 if sc >= 0.1 else 0.0)
    return sum(accs) / len(accs), sum(fmts) / len(fmts)


def main():
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-1b-deduped")
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-1b-deduped", torch_dtype=torch.bfloat16).cuda().eval()

    df4 = pd.read_parquet("data/countdown_eval.parquet").head(128).to_dict("records")
    rows3 = make_3num(128)

    for label, rows, pfx in [
        ("4-num 0-shot", df4, ""),
        ("4-num 3-shot", df4, FEWSHOT_4),
        ("3-num 0-shot", rows3, ""),
        ("3-num 3-shot", rows3, FEWSHOT_3),
    ]:
        acc, fmt = eval_rows(m, tok, rows, pfx)
        print(f"{label:15s}: exact_acc={acc:.4f} fmt={fmt:.4f}")


if __name__ == "__main__":
    main()
