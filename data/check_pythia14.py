"""Quick Gate G1 base check for Pythia-1.4B-deduped on CoT modarith."""
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.modarith_gen import score_modarith

df = pd.read_parquet("data/modarith_eval.parquet").head(256)
rows = df.to_dict("records")

for mid in ["EleutherAI/pythia-1b-deduped", "EleutherAI/pythia-1.4b-deduped"]:
    tok = AutoTokenizer.from_pretrained(mid)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
    acc, fmt = 0, 0
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            batch = rows[i : i + 64]
            enc = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to("cuda")
            plen = enc["input_ids"].shape[1]
            out = m.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, r in enumerate(batch):
                comp = tok.decode(out[j, plen:], skip_special_tokens=True)
                sc, ok = score_modarith(comp, int(r["ans"]))
                acc += int(ok)
                fmt += int(sc >= 0.1)
    print(f"{mid:32s}: exact_acc={acc/len(rows):.4f} ({acc}/{len(rows)}) fmt={fmt/len(rows):.4f}", flush=True)
    del m
    torch.cuda.empty_cache()
