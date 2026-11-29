"""Diagnose what completions and token lengths Qwen2.5-0.5B & Pythia-1B produce in GRPO."""
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

df = pd.read_parquet("data/qwen30/modarith_eval.parquet").head(6)
ckpt = "results/p1_calib_grpo_qwen05_mod30/final_model"
tok = AutoTokenizer.from_pretrained(ckpt)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.bfloat16).cuda().eval()
enc = tok(list(df["prompt"]), return_tensors="pt", padding=True).to("cuda")
plen = enc["input_ids"].shape[1]
out = m.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
for i, (_, r) in enumerate(df.iterrows()):
    comp = tok.decode(out[i, plen:], skip_special_tokens=True)
    print(f"ans={r['ans']} | len={len(out[i])-plen} | {repr(comp)}", flush=True)
