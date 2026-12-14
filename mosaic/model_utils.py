"""Shared model-loading and config utilities for causal LM mosaic experiments."""

from __future__ import annotations

import gc
from typing import Any, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM

# Model families supported by the Llama/Qwen/Gemma-style `model.layers.{i}` mosaic mapper
SUPPORTED_LLAMA_STYLE_TYPES = (
    "qwen2",
    "qwen3",
    "qwen3_5",
    "qwen3_5_text",
    "gemma2",
    "gemma4",
    "gemma4_text",
    "llama",
    "mistral",
)

# Gemma-4 Per-Layer Embedding (PLE) global tensors attached to the embed locus
PLE_EMBED_KEYS = (
    "model.embed_tokens_per_layer.weight",
    "model.per_layer_model_projection.weight",
    "model.per_layer_projection_norm.weight",
)

# Gemma-4 Per-Layer Embedding per-layer tensors grouped with mlp_{i}
PLE_LAYER_SUBPREFIXES = (
    "per_layer_input_gate.",
    "per_layer_projection.",
    "post_per_layer_input_norm.",
    "layer_scalar",
)


def get_text_config(config: Any) -> Any:
    """Unwrap multimodal wrapper configs (e.g. Qwen3_5Config, Gemma4Config) to their text config."""
    return getattr(config, "text_config", config)


def load_text_config(model_path: str, trust_remote_code: bool = False) -> Any:
    """Load config for `model_path` and unwrap `text_config` when present."""
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    return get_text_config(cfg)


def load_causal_lm(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = False,
    **kwargs: Any,
):
    """Load a causal LM text backbone (`AutoModelForCausalLM.from_pretrained`).

    Unwraps multimodal conditional-generation wrappers (e.g. Gemma 4) to their
    text-only `*ForCausalLM` backbone in zero extra memory when present.
    """
    m = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
    if hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m, "lm_head"):
        text_cfg = get_text_config(m.config)
        with torch.device("meta"):
            causal = AutoModelForCausalLM.from_config(text_cfg, dtype=dtype)
        causal.model = m.model.language_model
        causal.lm_head = m.lm_head
        if getattr(m, "generation_config", None) is not None:
            causal.generation_config = m.generation_config
        del m
        gc.collect()
        return causal
    return m


def load_causal_lm_from_config(
    config: Any,
    dtype: torch.dtype = torch.bfloat16,
    **kwargs: Any,
):
    """Instantiate a causal LM text backbone from a (possibly wrapper) config."""
    text_cfg = get_text_config(config)
    return AutoModelForCausalLM.from_config(text_cfg, dtype=dtype, **kwargs)


def resolve_model_dims(config: Any) -> Tuple[int, int, int, str]:
    """Return `(num_layers, num_heads, num_kv_heads, model_type)` from `config`."""
    cfg = get_text_config(config)
    num_layers = int(cfg.num_hidden_layers)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", None) or num_heads)
    model_type = str(getattr(cfg, "model_type", "gpt_neox"))
    return num_layers, num_heads, num_kv_heads, model_type


def get_layer_head_dim(config: Any, layer_idx: int, num_heads: int) -> int:
    """Resolve `head_dim` for `layer_idx`, handling Gemma-4 `per_layer_config`."""
    cfg = get_text_config(config)
    plc = getattr(cfg, "per_layer_config", None)
    if plc is not None and layer_idx < len(plc):
        hd = getattr(plc[layer_idx], "head_dim", None)
        if hd is not None:
            return int(hd)
    try:
        hd = getattr(cfg, "head_dim", None)
        if hd is not None:
            return int(hd)
    except Exception:
        pass
    return int(cfg.hidden_size) // int(num_heads)


def get_embed_keys(sd_keys) -> list[str]:
    """Return all top-level embedding / PLE projection keys present in `sd_keys`."""
    candidates = ("model.embed_tokens.weight",) + PLE_EMBED_KEYS
    return [k for k in candidates if k in sd_keys]


def get_head_keys(sd_keys) -> list[str]:
    """Return all final-norm / LM-head keys present in `sd_keys`."""
    return [k for k in ("model.norm.weight", "lm_head.weight") if k in sd_keys]


def get_block_keys_for_layer(sd_keys, layer_idx: int) -> tuple[list[str], list[str]]:
    """Partition `model.layers.{layer_idx}.*` keys into `(attn_keys, mlp_keys)`."""
    prefix = f"model.layers.{layer_idx}."
    layer_keys = [k for k in sd_keys if k.startswith(prefix)]
    prefix_pre_ff = f"{prefix}pre_feedforward_layernorm."
    has_ff_norms = any(k.startswith(prefix_pre_ff) for k in layer_keys)

    attn_keys: list[str] = []
    mlp_keys: list[str] = []
    for k in layer_keys:
        if (
            k.startswith(f"{prefix}input_layernorm.")
            or k.startswith(f"{prefix}self_attn.")
            or k.startswith(f"{prefix}linear_attn.")
            or (has_ff_norms and k.startswith(f"{prefix}post_attention_layernorm."))
        ):
            attn_keys.append(k)
        elif (
            k.startswith(f"{prefix}mlp.")
            or (not has_ff_norms and k.startswith(f"{prefix}post_attention_layernorm."))
            or k.startswith(prefix_pre_ff)
            or k.startswith(f"{prefix}post_feedforward_layernorm.")
            or any(k[len(prefix):].startswith(sub) for sub in PLE_LAYER_SUBPREFIXES)
        ):
            mlp_keys.append(k)
        else:
            # Fallback: any unrecognized non-attention layer tensor stays with mlp block
            mlp_keys.append(k)
    return attn_keys, mlp_keys
