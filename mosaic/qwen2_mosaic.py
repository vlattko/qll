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
    if hasattr(model.config, 'tie_word_embeddings') and model.config.tie_word_embeddings:
        # Replace lm_head.weight with a separate untied Parameter so independent swapping doesn't alias embed_tokens
        model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone())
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
    # Get config parameters
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    hidden_size = config.hidden_size
    head_dim = getattr(config, 'head_dim', None) or (hidden_size // num_heads)
    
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
        # Handle embed locus (index 0)
        embed_bit = locus_to_bit['embed']
        if embed_bit == 1:
            out['model.embed_tokens.weight'] = sd_b['model.embed_tokens.weight'].clone()
        
        # Handle layer loci
        for i in range(num_layers):
            layer_bit = locus_to_bit[f'layer_{i}']
            prefix = f'model.layers.{i}.'
            
            if layer_bit == 1:
                # Swap all parameters for this layer from B
                for key in sd_b:
                    if key.startswith(prefix):
                        out[key] = sd_b[key].clone()
        
        # Handle head locus (last)
        head_bit = locus_to_bit['head']
        if head_bit == 1:
            out['model.norm.weight'] = sd_b['model.norm.weight'].clone()
            if 'lm_head.weight' in sd_b:
                out['lm_head.weight'] = sd_b['lm_head.weight'].clone()
    
    elif granularity == 'G-block':
        # Handle embed locus (index 0)
        embed_bit = locus_to_bit['embed']
        if embed_bit == 1:
            out['model.embed_tokens.weight'] = sd_b['model.embed_tokens.weight'].clone()
        
        # Handle attn and mlp loci for each layer
        for i in range(num_layers):
            attn_bit = locus_to_bit[f'attn_{i}']
            mlp_bit = locus_to_bit[f'mlp_{i}']
            
            prefix_attn = f'model.layers.{i}.input_layernorm.'
            prefix_self_attn = f'model.layers.{i}.self_attn.'
            prefix_post_attn = f'model.layers.{i}.post_attention_layernorm.'
            prefix_pre_ff = f'model.layers.{i}.pre_feedforward_layernorm.'
            prefix_post_ff = f'model.layers.{i}.post_feedforward_layernorm.'
            prefix_mlp = f'model.layers.{i}.mlp.'
            has_ff_norms = any(k.startswith(prefix_pre_ff) for k in sd_b)

            # Attention block: input_layernorm + self_attn.* (+ post_attention_layernorm in Gemma-2)
            if attn_bit == 1:
                for key in sd_b:
                    if key.startswith(prefix_attn) or key.startswith(prefix_self_attn) or (has_ff_norms and key.startswith(prefix_post_attn)):
                        out[key] = sd_b[key].clone()

            # MLP block: (post_attention_layernorm if Qwen2/Llama else pre/post_feedforward_layernorm) + mlp.*
            if mlp_bit == 1:
                for key in sd_b:
                    if key.startswith(prefix_mlp) or (not has_ff_norms and key.startswith(prefix_post_attn)) or key.startswith(prefix_pre_ff) or key.startswith(prefix_post_ff):
                        out[key] = sd_b[key].clone()
        
        # Handle head locus (last)
        head_bit = locus_to_bit['head']
        if head_bit == 1:
            out['model.norm.weight'] = sd_b['model.norm.weight'].clone()
            if 'lm_head.weight' in sd_b:
                out['lm_head.weight'] = sd_b['lm_head.weight'].clone()
    
    elif granularity == 'G-head':
        # Handle embed locus (index 0)
        embed_bit = locus_to_bit['embed']
        if embed_bit == 1:
            out['model.embed_tokens.weight'] = sd_b['model.embed_tokens.weight'].clone()
        
        # For each layer, handle kv heads, attention heads, and mlp
        for i in range(num_layers):
            prefix = f'model.layers.{i}.'
            
            # Collect bits for this layer's attention components to determine input_layernorm
            attn_bits_for_layer = []
            
            # Handle KV head loci: slice k_proj and v_proj rows
            for g in range(num_kv_heads):
                kv_bit = locus_to_bit[f'kv_{i}_{g}']
                attn_bits_for_layer.append(kv_bit)
                
                row_start = g * head_dim
                row_end = (g + 1) * head_dim
                
                # k_proj.weight: shape (KV * head_dim, D), slice rows
                key_k = f'{prefix}self_attn.k_proj.weight'
                if kv_bit == 1 and key_k in sd_b:
                    out[key_k][row_start:row_end, :] = sd_b[key_k][row_start:row_end, :].clone()
                
                # k_proj.bias if exists
                key_k_bias = f'{prefix}self_attn.k_proj.bias'
                if kv_bit == 1 and key_k_bias in sd_b:
                    out[key_k_bias][row_start:row_end] = sd_b[key_k_bias][row_start:row_end].clone()
                
                # v_proj.weight: shape (KV * head_dim, D), slice rows
                key_v = f'{prefix}self_attn.v_proj.weight'
                if kv_bit == 1 and key_v in sd_b:
                    out[key_v][row_start:row_end, :] = sd_b[key_v][row_start:row_end, :].clone()
                
                # v_proj.bias if exists
                key_v_bias = f'{prefix}self_attn.v_proj.bias'
                if kv_bit == 1 and key_v_bias in sd_b:
                    out[key_v_bias][row_start:row_end] = sd_b[key_v_bias][row_start:row_end].clone()
            
            # Handle attention head loci: slice q_proj rows and o_proj cols
            for h in range(num_heads):
                head_bit = locus_to_bit[f'head_{i}_{h}']
                attn_bits_for_layer.append(head_bit)
                
                row_start = h * head_dim
                row_end = (h + 1) * head_dim
                
                # q_proj.weight: shape (H * head_dim, D), slice rows
                key_q = f'{prefix}self_attn.q_proj.weight'
                if head_bit == 1 and key_q in sd_b:
                    out[key_q][row_start:row_end, :] = sd_b[key_q][row_start:row_end, :].clone()
                
                # q_proj.bias if exists
                key_q_bias = f'{prefix}self_attn.q_proj.bias'
                if head_bit == 1 and key_q_bias in sd_b:
                    out[key_q_bias][row_start:row_end] = sd_b[key_q_bias][row_start:row_end].clone()
                
                # o_proj.weight: shape (D, H * head_dim), slice cols
                key_o = f'{prefix}self_attn.o_proj.weight'
                if head_bit == 1 and key_o in sd_b:
                    out[key_o][:, row_start:row_end] = sd_b[key_o][:, row_start:row_end].clone()
                
                # o_proj.bias if exists (note: Qwen2.5 typically doesn't have this)
                key_o_bias = f'{prefix}self_attn.o_proj.bias'
                if head_bit == 1 and key_o_bias in sd_b:
                    out[key_o_bias][:] = sd_b[key_o_bias][:].clone()
            
            # Determine input_layernorm.weight by majority vote of attention bits
            # Tie-break: sum > count/2 means use B (bit 1), else use A (bit 0)
            # This ensures all-0 gives A and all-1 gives B
            total_attn_bits = len(attn_bits_for_layer)
            sum_attn_bits = sum(attn_bits_for_layer)
            
            input_ln_key = f'{prefix}input_layernorm.weight'
            if sum_attn_bits > total_attn_bits / 2:
                # Majority is 1, use B
                if input_ln_key in sd_b:
                    out[input_ln_key] = sd_b[input_ln_key].clone()
            else:
                # Majority is 0 or tie (sum <= count/2), use A (already set from initial copy)
                pass
            
            # Handle MLP locus for this layer
            mlp_bit = locus_to_bit[f'mlp_{i}']
            
            prefix_post_attn = f'{prefix}post_attention_layernorm.'
            prefix_pre_ff = f'{prefix}pre_feedforward_layernorm.'
            prefix_post_ff = f'{prefix}post_feedforward_layernorm.'
            prefix_mlp = f'{prefix}mlp.'
            has_ff_norms = any(k.startswith(prefix_pre_ff) for k in sd_b)
            if has_ff_norms and sum_attn_bits > total_attn_bits / 2:
                for key in sd_b:
                    if key.startswith(prefix_post_attn):
                        out[key] = sd_b[key].clone()
            
            if mlp_bit == 1:
                for key in sd_b:
                    if key.startswith(prefix_mlp) or (not has_ff_norms and key.startswith(prefix_post_attn)) or key.startswith(prefix_pre_ff) or key.startswith(prefix_post_ff):
                        out[key] = sd_b[key].clone()
        
        # Handle head locus (last)
        head_bit = locus_to_bit['head']
        if head_bit == 1:
            out['model.norm.weight'] = sd_b['model.norm.weight'].clone()
            if 'lm_head.weight' in sd_b:
                out['lm_head.weight'] = sd_b['lm_head.weight'].clone()
    
    else:
        raise ValueError(f"Unknown granularity: {granularity}")
    
    return out
