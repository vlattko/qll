import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from metrics.kl import compute_policy_kl

probe = torch.load("data/probe_set.pt", map_location="cpu", weights_only=False)
prompts = [p["prompt"] for p in probe["countdown_prompts"][:64]]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.bfloat16).to("cuda").eval()

ckpts = {
    "A1_s0_step50": "results/arms/A1_s0/checkpoint-50",
    "A2_s0_step300": "results/arms/A2_s0/checkpoint-300",
    "A3_s0_step200": "results/arms/A3_s0/checkpoint-200",
    "A4_s0_step5": "results/arms/A4_early_s0/checkpoint-5",
}
out = {}
for name, path in ckpts.items():
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda").eval()
    kl = compute_policy_kl(m, base, tok, prompts, max_new_tokens=80, batch_size=16, device="cuda")
    out[name] = float(kl)
    print(f"[kl_recheck] {name}: kl_to_base={kl:.4f}", flush=True)
    del m
    torch.cuda.empty_cache()

with open("results/kl_recheck.json", "w") as f:
    json.dump(out, f, indent=2)
