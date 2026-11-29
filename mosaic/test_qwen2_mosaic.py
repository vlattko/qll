"""CPU unit test verifying exact GQA weight swapping & untied lm_head on synthetic Qwen2Config."""
import random
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from mosaic.qwen2_mosaic import build_mosaic_state_dict, ensure_untied_for_mosaic, list_loci, sample_genotype

cfg = Qwen2Config(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    tie_word_embeddings=True,
)
torch.manual_seed(0)
ma = Qwen2ForCausalLM(cfg).eval()
mb = Qwen2ForCausalLM(cfg).eval()
with torch.no_grad():
    for p in mb.parameters():
        p.add_(torch.randn_like(p) * 0.05)

ensure_untied_for_mosaic(ma)
ensure_untied_for_mosaic(mb)
sd_a = ma.state_dict()
sd_b = mb.state_dict()

x = torch.randint(0, 128, (2, 16))
with torch.no_grad():
    la = ma(x).logits
    lb = mb(x).logits

rng = random.Random(42)
for gran in ["G-layer", "G-block", "G-head"]:
    loci = list_loci(cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, gran)
    m = Qwen2ForCausalLM(cfg).eval()
    ensure_untied_for_mosaic(m)

    m.load_state_dict(build_mosaic_state_dict(sd_a, sd_b, [0] * len(loci), gran, cfg), strict=True)
    with torch.no_grad():
        d0 = (m(x).logits - la).abs().max().item()

    m.load_state_dict(build_mosaic_state_dict(sd_a, sd_b, [1] * len(loci), gran, cfg), strict=True)
    with torch.no_grad():
        d1 = (m(x).logits - lb).abs().max().item()

    g = sample_genotype(len(loci), rng)
    g[0] = 0
    g[-1] = 1
    sd_mix = build_mosaic_state_dict(sd_a, sd_b, g, gran, cfg)
    m.load_state_dict(sd_mix, strict=True)
    d_emb = (m.model.embed_tokens.weight - sd_a["model.embed_tokens.weight"]).abs().max().item()
    d_head = (m.lm_head.weight - sd_b["lm_head.weight"]).abs().max().item()
    print(f"{gran:8s} n_loci={len(loci):3d} diff0={d0:.2e} diff1={d1:.2e} mix_emb={d_emb:.2e} mix_head={d_head:.2e}")
    assert d0 == 0.0 and d1 == 0.0 and d_emb == 0.0 and d_head == 0.0
print("ALL QWEN2 MOSAIC UNIT CHECKS PASSED!")
