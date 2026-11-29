"""Check Qwen2.5-0.5B on mod_max12_cot & cd3_cot, plus sample outputs from Pythia-1B mod_max12_cot."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.test_cot_base import make_mod, make_cd3, eval_set

mod12 = make_mod(128, 12)
cd3 = make_cd3(128)

print("=== EleutherAI/pythia-1b-deduped sample completions (mod_max12_cot) ===", flush=True)
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-1b-deduped")
tok.pad_token = tok.eos_token
tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-1b-deduped", torch_dtype=torch.bfloat16).cuda().eval()
enc = tok([r["prompt"] for r in mod12[:4]], return_tensors="pt", padding=True).to("cuda")
plen = enc["input_ids"].shape[1]
out = m.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
for i in range(4):
    print(f"ans={mod12[i]['ans']} -> {repr(tok.decode(out[i, plen:], skip_special_tokens=True))}", flush=True)
del m
torch.cuda.empty_cache()

print("=== Qwen/Qwen2.5-0.5B ===", flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.bfloat16).cuda().eval()
for name, rows, mode in [("mod_max12_cot", mod12, "mod"), ("cd3_cot", cd3, "cd")]:
    acc, fmt = eval_set(m, tok, rows, mode)
    print(f"  {name:15s}: acc={acc:.4f} fmt={fmt:.4f}", flush=True)
