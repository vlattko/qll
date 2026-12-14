import torch
import numpy as np
from typing import Optional


def list_loci(num_layers: int, num_heads: int, num_kv_heads: int, granularity: str) -> list[dict]:
    """
    List all loci for mosaic construction based on granularity.
    
    Args:
        num_layers: Number of transformer layers (L)
        num_heads: Number of attention heads (H)
        num_kv_heads: Number of key-value heads (KV)
        granularity: One of 'G-layer', 'G-block', 'G-head'
    
    Returns:
        List of locus dicts with keys: name, depth, kind, layer, head
    """
    loci = []
    
    if granularity == 'G-layer':
        # embed locus
        loci.append({
            'name': 'embed',
            'depth': 0.0,
            'kind': 'embed',
            'layer': None,
            'head': None
        })
        
        # layer loci
        for i in range(num_layers):
            depth = (i + 1) / (num_layers + 1)
            loci.append({
                'name': f'layer_{i}',
                'depth': depth,
                'kind': 'layer',
                'layer': i,
                'head': None
            })
        
        # head locus
        loci.append({
            'name': 'head',
            'depth': 1.0,
            'kind': 'head',
            'layer': None,
            'head': None
        })
    
    elif granularity == 'G-block':
        # embed locus
        loci.append({
            'name': 'embed',
            'depth': 0.0,
            'kind': 'embed',
            'layer': None,
            'head': None
        })
        
        # attn and mlp loci for each layer
        for i in range(num_layers):
            depth_attn = (2 * i + 1) / (2 * num_layers + 1)
            depth_mlp = (2 * i + 2) / (2 * num_layers + 1)
            
            loci.append({
                'name': f'attn_{i}',
                'depth': depth_attn,
                'kind': 'attn',
                'layer': i,
                'head': None
            })
            
            loci.append({
                'name': f'mlp_{i}',
                'depth': depth_mlp,
                'kind': 'mlp',
                'layer': i,
                'head': None
            })
        
        # head locus
        loci.append({
            'name': 'head',
            'depth': 1.0,
            'kind': 'head',
            'layer': None,
            'head': None
        })
    
    elif granularity == 'G-head':
        # embed locus
        loci.append({
            'name': 'embed',
            'depth': 0.0,
            'kind': 'embed',
            'layer': None,
            'head': None
        })
        
        # For each layer: kv heads, attention heads, mlp
        for i in range(num_layers):
            # KV head loci
            for g in range(num_kv_heads):
                depth = (i + 0.3) / (num_layers + 1)
                loci.append({
                    'name': f'kv_{i}_{g}',
                    'depth': depth,
                    'kind': 'kv_head',
                    'layer': i,
                    'head': g
                })
            
            # Attention head loci
            for h in range(num_heads):
                depth = (i + 0.5) / (num_layers + 1)
                loci.append({
                    'name': f'head_{i}_{h}',
                    'depth': depth,
                    'kind': 'attn_head',
                    'layer': i,
                    'head': h
                })
            
            # MLP locus for this layer
            depth = (i + 0.8) / (num_layers + 1)
            loci.append({
                'name': f'mlp_{i}',
                'depth': depth,
                'kind': 'mlp',
                'layer': i,
                'head': None
            })
        
        # head locus
        loci.append({
            'name': 'head',
            'depth': 1.0,
            'kind': 'head',
            'layer': None,
            'head': None
        })
    
    else:
        raise ValueError(f"Unknown granularity: {granularity}")
    
    return loci


def sample_genotype(n_loci: int, rng) -> list[int]:
    """
    Sample a random genotype of 0s and 1s.
    
    Args:
        n_loci: Number of loci
        rng: Random number generator (numpy.random.Generator or random.Random)
    
    Returns:
        List of integers, each 0 or 1
    """
    if isinstance(rng, np.random.Generator):
        return rng.integers(0, 2, size=n_loci).tolist()
    else:
        # Assume it's a random.Random instance
        return [rng.randint(0, 1) for _ in range(n_loci)]


def ensure_untied_for_mosaic(model) -> None:
    """
    Ensure that lm_head.weight is not tied to model.embed_tokens.weight.
    
    If tie_word_embeddings is True, this function unties them by cloning
    the embedding weight into lm_head.weight and setting tie_word_embeddings to False.
    
    Args:
        model: A HuggingFace Qwen2ForCausalLM model
    """
    from mosaic.model_utils import get_text_config

    cfg = get_text_config(model.config)
    if getattr(cfg, 'tie_word_embeddings', False) and hasattr(model, 'lm_head') and hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
        # Replace lm_head.weight with a separate untied Parameter so independent swapping doesn't alias embed_tokens
        model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone())
        cfg.tie_word_embeddings = False
        model.config.tie_word_embeddings = False


def build_mosaic_state_dict(
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor],
    genotype: list[int],
    granularity: str,
    config
) -> dict[str, torch.Tensor]:
    """
    Build a mosaic state dict by swapping weights between two models based on genotype.
    
    Args:
        sd_a: State dict from model A (genotype bit 0 selects this)
        sd_b: State dict from model B (genotype bit 1 selects this)
        genotype: List of 0s and 1s, one per locus
        granularity: One of 'G-layer', 'G-block', 'G-head'
        config: Model config with num_hidden_layers, num_attention_heads, 
                num_key_value_heads, hidden_size
    
    Returns:
        New state dict with swapped weights
    """
    from mosaic.model_utils import (
        get_block_keys_for_layer,
        get_embed_keys,
        get_head_keys,
        get_layer_head_dim,
        resolve_model_dims,
    )

    num_layers, num_heads, num_kv_heads, _ = resolve_model_dims(config)
    
    # Get loci and validate genotype length
    loci = list_loci(num_layers, num_heads, num_kv_heads, granularity)
    
    if len(genotype) != len(loci):
        raise ValueError(
            f"Genotype length ({len(genotype)}) does not match number of loci ({len(loci)})"
        )
    
    # Create a mapping from locus name to genotype bit
    locus_to_bit = {}
    for i, locus in enumerate(loci):
        locus_to_bit[locus['name']] = genotype[i]
    
    # Start with a copy of sd_a (all zeros case should give sd_a)
    out = {k: v.clone() for k, v in sd_a.items()}
    
    if granularity == 'G-layer':
        if locus_to_bit['embed'] == 1:
            for key in get_embed_keys(sd_b):
                out[key] = sd_b[key].clone()

        for i in range(num_layers):
            if locus_to_bit[f'layer_{i}'] == 1:
                prefix = f'model.layers.{i}.'
                for key in sd_b:
                    if key.startswith(prefix):
                        out[key] = sd_b[key].clone()

        if locus_to_bit['head'] == 1:
            for key in get_head_keys(sd_b):
                out[key] = sd_b[key].clone()

    elif granularity == 'G-block':
        if locus_to_bit['embed'] == 1:
            for key in get_embed_keys(sd_b):
                out[key] = sd_b[key].clone()

        for i in range(num_layers):
            attn_keys, mlp_keys = get_block_keys_for_layer(sd_b, i)
            if locus_to_bit[f'attn_{i}'] == 1:
                for key in attn_keys:
                    out[key] = sd_b[key].clone()
            if locus_to_bit[f'mlp_{i}'] == 1:
                for key in mlp_keys:
                    out[key] = sd_b[key].clone()

        if locus_to_bit['head'] == 1:
            for key in get_head_keys(sd_b):
                out[key] = sd_b[key].clone()

    elif granularity == 'G-head':
        if locus_to_bit['embed'] == 1:
            for key in get_embed_keys(sd_b):
                out[key] = sd_b[key].clone()

        for i in range(num_layers):
            prefix = f'model.layers.{i}.'
            fallback_head_dim = get_layer_head_dim(config, i, num_heads)
            attn_bits_for_layer = []

            key_k = f'{prefix}self_attn.k_proj.weight'
            key_v = f'{prefix}self_attn.v_proj.weight'
            key_k_bias = f'{prefix}self_attn.k_proj.bias'
            key_v_bias = f'{prefix}self_attn.v_proj.bias'
            kv_stride = (sd_b[key_k].shape[0] // num_kv_heads) if key_k in sd_b else fallback_head_dim

            for g in range(num_kv_heads):
                kv_bit = locus_to_bit[f'kv_{i}_{g}']
                attn_bits_for_layer.append(kv_bit)
                if kv_bit == 1:
                    row_start = g * kv_stride
                    row_end = (g + 1) * kv_stride
                    if key_k in sd_b:
                        out[key_k][row_start:row_end, :] = sd_b[key_k][row_start:row_end, :].clone()
                    if key_k_bias in sd_b:
                        out[key_k_bias][row_start:row_end] = sd_b[key_k_bias][row_start:row_end].clone()
                    if key_v in sd_b:
                        out[key_v][row_start:row_end, :] = sd_b[key_v][row_start:row_end, :].clone()
                    if key_v_bias in sd_b:
                        out[key_v_bias][row_start:row_end] = sd_b[key_v_bias][row_start:row_end].clone()

            key_q = f'{prefix}self_attn.q_proj.weight'
            key_q_bias = f'{prefix}self_attn.q_proj.bias'
            key_o = f'{prefix}self_attn.o_proj.weight'
            key_o_bias = f'{prefix}self_attn.o_proj.bias'
            # Use tensor row stride so gated q_proj (e.g. Qwen3.5 2*H*head_dim) slices cleanly per head
            q_stride = (sd_b[key_q].shape[0] // num_heads) if key_q in sd_b else fallback_head_dim
            o_stride = (sd_b[key_o].shape[1] // num_heads) if key_o in sd_b else fallback_head_dim

            for h in range(num_heads):
                head_bit = locus_to_bit[f'head_{i}_{h}']
                attn_bits_for_layer.append(head_bit)
                if head_bit == 1:
                    if key_q in sd_b:
                        q_start, q_end = h * q_stride, (h + 1) * q_stride
                        out[key_q][q_start:q_end, :] = sd_b[key_q][q_start:q_end, :].clone()
                    if key_q_bias in sd_b:
                        q_start, q_end = h * q_stride, (h + 1) * q_stride
                        out[key_q_bias][q_start:q_end] = sd_b[key_q_bias][q_start:q_end].clone()
                    if key_o in sd_b:
                        o_start, o_end = h * o_stride, (h + 1) * o_stride
                        out[key_o][:, o_start:o_end] = sd_b[key_o][:, o_start:o_end].clone()
                    if key_o_bias in sd_b:
                        out[key_o_bias][:] = sd_b[key_o_bias][:].clone()

            total_attn_bits = len(attn_bits_for_layer)
            sum_attn_bits = sum(attn_bits_for_layer)
            attn_majority = sum_attn_bits > (total_attn_bits / 2)

            if attn_majority:
                # Assign shared norms and linear_attn tensors by layer attention-bit majority
                for shared_key in (
                    f'{prefix}input_layernorm.weight',
                    f'{prefix}self_attn.q_norm.weight',
                    f'{prefix}self_attn.k_norm.weight',
                ):
                    if shared_key in sd_b:
                        out[shared_key] = sd_b[shared_key].clone()
                for key in sd_b:
                    if key.startswith(f'{prefix}linear_attn.'):
                        out[key] = sd_b[key].clone()

            attn_keys, mlp_keys = get_block_keys_for_layer(sd_b, i)
            if attn_majority:
                has_ff_norms = any(k.startswith(f'{prefix}pre_feedforward_layernorm.') for k in sd_b)
                if has_ff_norms:
                    for key in attn_keys:
                        if key.startswith(f'{prefix}post_attention_layernorm.'):
                            out[key] = sd_b[key].clone()

            if locus_to_bit[f'mlp_{i}'] == 1:
                for key in mlp_keys:
                    out[key] = sd_b[key].clone()

        if locus_to_bit['head'] == 1:
            for key in get_head_keys(sd_b):
                out[key] = sd_b[key].clone()
    
    else:
        raise ValueError(f"Unknown granularity: {granularity}")
    
    return out
