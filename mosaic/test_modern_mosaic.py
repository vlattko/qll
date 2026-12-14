"""CPU unit tests for Qwen3.5 hybrid/gated and Gemma4 PLE/heterogeneous mosaic swapping."""

from types import SimpleNamespace

import torch

from mosaic.build import build_mosaic_state_dict, list_loci
from mosaic.qwen2_mosaic import ensure_untied_for_mosaic
from mosaic.selection_soup import build_locus_weighted_soup


def _make_qwen35_synthetic_sd(fill_val: float, L: int = 4, D: int = 32, H: int = 4, KV: int = 2, head_dim: int = 8):
    """Build synthetic state_dict mimicking Qwen3.5 (linear_attn on i%4!=3, gated q_proj on i%4==3)."""
    sd = {
        "model.embed_tokens.weight": torch.full((64, D), fill_val),
        "model.norm.weight": torch.full((D,), fill_val),
        "lm_head.weight": torch.full((64, D), fill_val),
    }
    for i in range(L):
        p = f"model.layers.{i}."
        sd[f"{p}input_layernorm.weight"] = torch.full((D,), fill_val)
        sd[f"{p}post_attention_layernorm.weight"] = torch.full((D,), fill_val)
        sd[f"{p}mlp.gate_proj.weight"] = torch.full((D * 2, D), fill_val)
        sd[f"{p}mlp.up_proj.weight"] = torch.full((D * 2, D), fill_val)
        sd[f"{p}mlp.down_proj.weight"] = torch.full((D, D * 2), fill_val)
        if i % 4 != 3:
            sd[f"{p}linear_attn.dt_bias"] = torch.full((4,), fill_val)
            sd[f"{p}linear_attn.A_log"] = torch.full((4,), fill_val)
            sd[f"{p}linear_attn.conv1d.weight"] = torch.full((D * 2, 1, 4), fill_val)
            sd[f"{p}linear_attn.norm.weight"] = torch.full((head_dim,), fill_val)
            sd[f"{p}linear_attn.out_proj.weight"] = torch.full((D, D), fill_val)
            sd[f"{p}linear_attn.in_proj_qkv.weight"] = torch.full((D * 2, D), fill_val)
            sd[f"{p}linear_attn.in_proj_z.weight"] = torch.full((D, D), fill_val)
            sd[f"{p}linear_attn.in_proj_b.weight"] = torch.full((4, D), fill_val)
            sd[f"{p}linear_attn.in_proj_a.weight"] = torch.full((4, D), fill_val)
        else:
            # Gated q_proj has 2 * H * head_dim rows while o_proj has H * head_dim cols
            sd[f"{p}self_attn.q_proj.weight"] = torch.full((2 * H * head_dim, D), fill_val)
            sd[f"{p}self_attn.k_proj.weight"] = torch.full((KV * head_dim, D), fill_val)
            sd[f"{p}self_attn.v_proj.weight"] = torch.full((KV * head_dim, D), fill_val)
            sd[f"{p}self_attn.o_proj.weight"] = torch.full((D, H * head_dim), fill_val)
            sd[f"{p}self_attn.q_norm.weight"] = torch.full((head_dim,), fill_val)
            sd[f"{p}self_attn.k_norm.weight"] = torch.full((head_dim,), fill_val)
    return sd


def _make_gemma4_synthetic_sd(fill_val: float, L: int = 3, D: int = 32, H: int = 4, KV: int = 2):
    """Build synthetic state_dict mimicking Gemma4 (PLE + per_layer head_dim + KV-shared final layer)."""
    sd = {
        "model.embed_tokens.weight": torch.full((64, D), fill_val),
        "model.embed_tokens_per_layer.weight": torch.full((64, L * 8), fill_val),
        "model.per_layer_model_projection.weight": torch.full((L * 8, D), fill_val),
        "model.per_layer_projection_norm.weight": torch.full((8,), fill_val),
        "model.norm.weight": torch.full((D,), fill_val),
        "lm_head.weight": torch.full((64, D), fill_val),
    }
    head_dims = [8, 16, 16]
    for i in range(L):
        hd = head_dims[i]
        p = f"model.layers.{i}."
        sd[f"{p}layer_scalar"] = torch.full((1,), fill_val)
        sd[f"{p}input_layernorm.weight"] = torch.full((D,), fill_val)
        sd[f"{p}post_attention_layernorm.weight"] = torch.full((D,), fill_val)
        sd[f"{p}pre_feedforward_layernorm.weight"] = torch.full((D,), fill_val)
        sd[f"{p}post_feedforward_layernorm.weight"] = torch.full((D,), fill_val)
        sd[f"{p}per_layer_input_gate.weight"] = torch.full((8, D), fill_val)
        sd[f"{p}per_layer_projection.weight"] = torch.full((D, 8), fill_val)
        sd[f"{p}post_per_layer_input_norm.weight"] = torch.full((D,), fill_val)
        sd[f"{p}mlp.gate_proj.weight"] = torch.full((D * 2, D), fill_val)
        sd[f"{p}mlp.up_proj.weight"] = torch.full((D * 2, D), fill_val)
        sd[f"{p}mlp.down_proj.weight"] = torch.full((D, D * 2), fill_val)
        sd[f"{p}self_attn.q_proj.weight"] = torch.full((H * hd, D), fill_val)
        sd[f"{p}self_attn.o_proj.weight"] = torch.full((D, H * hd), fill_val)
        sd[f"{p}self_attn.q_norm.weight"] = torch.full((hd,), fill_val)
        if i < L - 1:
            sd[f"{p}self_attn.k_proj.weight"] = torch.full((KV * hd, D), fill_val)
            sd[f"{p}self_attn.v_proj.weight"] = torch.full((KV * hd, D), fill_val)
            sd[f"{p}self_attn.k_norm.weight"] = torch.full((hd,), fill_val)
    return sd


def _assert_all_zero_all_one(pa_sd, pb_sd, cfg, model_type: str):
    L = cfg.text_config.num_hidden_layers if hasattr(cfg, "text_config") else cfg.num_hidden_layers
    H = cfg.text_config.num_attention_heads if hasattr(cfg, "text_config") else cfg.num_attention_heads
    KV = cfg.text_config.num_key_value_heads if hasattr(cfg, "text_config") else cfg.num_key_value_heads

    for gran in ("G-layer", "G-block", "G-head"):
        loci = list_loci(L, H, gran, num_kv_heads=KV, model_type=model_type)
        n = len(loci)
        sd0 = build_mosaic_state_dict(pa_sd, pb_sd, cfg, gran, "0" * n)
        sd1 = build_mosaic_state_dict(pa_sd, pb_sd, cfg, gran, "1" * n)
        for k in pa_sd:
            assert torch.equal(sd0[k], pa_sd[k]), f"{model_type} {gran} all-0 mismatch on {k}"
            assert torch.equal(sd1[k], pb_sd[k]), f"{model_type} {gran} all-1 mismatch on {k}"

    for gran in ("G-layer", "G-block"):
        loci = list_loci(L, H, gran, num_kv_heads=KV, model_type=model_type)
        alphas = [0.5] * len(loci)
        sd_half = build_locus_weighted_soup(pa_sd, pb_sd, alphas, gran, cfg)
        for k in pa_sd:
            expected = 0.5 * (pa_sd[k] + pb_sd[k])
            assert torch.allclose(sd_half[k], expected, atol=1e-6), f"{model_type} {gran} 0.5 soup mismatch on {k}"


def test_qwen35_synthetic_mosaic_exact():
    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=32,
        head_dim=8,
    )
    wrapper_cfg = SimpleNamespace(model_type="qwen3_5", text_config=text_cfg)
    pa = _make_qwen35_synthetic_sd(1.0)
    pb = _make_qwen35_synthetic_sd(3.0)
    _assert_all_zero_all_one(pa, pb, wrapper_cfg, "qwen3_5")

    # Verify G-head swaps full gated q_proj slice (2 * head_dim = 16 rows) for head 0 only on layer 3
    loci = list_loci(4, 4, "G-head", num_kv_heads=2, model_type="qwen3_5")
    g = ["0"] * len(loci)
    head3_idx = next(idx for idx, loc in enumerate(loci) if loc["name"] == "head_3_0")
    g[head3_idx] = "1"
    sd_h = build_mosaic_state_dict(pa, pb, wrapper_cfg, "G-head", "".join(g))
    q_w = sd_h["model.layers.3.self_attn.q_proj.weight"]
    assert torch.all(q_w[:16, :] == 3.0)
    assert torch.all(q_w[16:, :] == 1.0)


def test_gemma4_synthetic_mosaic_exact():
    class StrictGemmaConfig:
        model_type = "gemma4_text"
        num_hidden_layers = 3
        num_attention_heads = 4
        num_key_value_heads = 2
        hidden_size = 32
        per_layer_config = [
            SimpleNamespace(head_dim=8),
            SimpleNamespace(head_dim=16),
            SimpleNamespace(head_dim=16),
        ]

        @property
        def head_dim(self):
            raise RuntimeError("AmbiguousGlobalPerLayerAttributeError simulation")

    wrapper_cfg = SimpleNamespace(model_type="gemma4", text_config=StrictGemmaConfig())
    pa = _make_gemma4_synthetic_sd(2.0)
    pb = _make_gemma4_synthetic_sd(6.0)
    _assert_all_zero_all_one(pa, pb, wrapper_cfg, "gemma4")


def test_ensure_untied_wrapper_config():
    emb = torch.nn.Parameter(torch.ones(8, 4))
    head = torch.nn.Linear(4, 8, bias=False)
    head.weight = emb
    fake_model = SimpleNamespace(
        config=SimpleNamespace(tie_word_embeddings=True, text_config=SimpleNamespace(tie_word_embeddings=True)),
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=emb)),
        lm_head=head,
    )
    ensure_untied_for_mosaic(fake_model)
    assert fake_model.lm_head.weight is not fake_model.model.embed_tokens.weight
    assert fake_model.config.tie_word_embeddings is False
    assert fake_model.config.text_config.tie_word_embeddings is False
