import torch
from typing import Optional


def list_loci(
    L: int,
    H: int,
    granularity: str,
    num_kv_heads: int | None = None,
    model_type: str = "gpt_neox",
) -> list[dict]:
    """Return ordered list of locus metadata dicts for GPT-NeoX or Qwen2."""
    from mosaic.model_utils import SUPPORTED_LLAMA_STYLE_TYPES

    if model_type in SUPPORTED_LLAMA_STYLE_TYPES:
        from mosaic.qwen2_mosaic import list_loci as qwen2_list_loci
        return qwen2_list_loci(L, H, int(num_kv_heads or H), granularity)
    """
    List loci for mosaic construction.
    
    Args:
        L: number of hidden layers
        H: number of attention heads
        granularity: one of 'G-layer', 'G-block', 'G-head'
    
    Returns:
        List of locus dictionaries with 'id', 'type', and optional 'layer'/'head' keys.
    """
    loci = []
    
    if granularity == 'G-layer':
        # embed_in
        loci.append({'id': 0, 'type': 'embed_in'})
        # layers
        for l in range(L):
            loci.append({'id': l + 1, 'type': 'layer', 'layer': l})
        # final_out
        loci.append({'id': L + 1, 'type': 'final_out'})
    
    elif granularity == 'G-block':
        # embed_in
        loci.append({'id': 0, 'type': 'embed_in'})
        # for each layer: attn block, then mlp block
        idx = 1
        for l in range(L):
            loci.append({'id': idx, 'type': 'attn', 'layer': l})
            idx += 1
            loci.append({'id': idx, 'type': 'mlp', 'layer': l})
            idx += 1
        # final_out
        loci.append({'id': idx, 'type': 'final_out'})
    
    elif granularity == 'G-head':
        # embed_in
        loci.append({'id': 0, 'type': 'embed_in'})
        # for each layer: H head loci, then mlp block
        idx = 1
        for l in range(L):
            for h in range(H):
                loci.append({'id': idx, 'type': 'head', 'layer': l, 'head': h})
                idx += 1
            loci.append({'id': idx, 'type': 'mlp', 'layer': l})
            idx += 1
        # final_out
        loci.append({'id': idx, 'type': 'final_out'})
    
    else:
        raise ValueError(f"Unknown granularity: {granularity}")
    
    return loci


def sample_genotype(n_loci: int, p_b: float = 0.5, rng=None) -> str:
    """
    Sample a genotype bitstring.
    
    Args:
        n_loci: number of loci (length of bitstring)
        p_b: probability of '1' for each locus
        rng: optional random number generator (numpy or torch)
    
    Returns:
        String of '0's and '1's of length n_loci.
    """
    if rng is None:
        import numpy as np
        bits = np.random.binomial(1, p_b, size=n_loci)
    elif hasattr(rng, 'binomial'):
        # numpy-like rng
        bits = rng.binomial(1, p_b, size=n_loci)
    else:
        # torch rng or similar
        import torch
        bits = (torch.rand(n_loci, generator=rng) < p_b).int().tolist()
    
    return ''.join(str(int(b)) for b in bits)


def sample_crossover_genotype(n_loci: int, crossover_rate: float = 0.15, p_init: float = 0.5, rng=None) -> str:
    """Sample a Markov haplotype genotype with per-locus recombination probability `crossover_rate`."""
    import numpy as np
    if rng is None:
        rng = np.random.default_rng()
    state = int(rng.random() < p_init)
    bits = [state]
    for _ in range(1, n_loci):
        if rng.random() < crossover_rate:
            state = 1 - state
        bits.append(state)
    return ''.join(str(b) for b in bits)


def build_mosaic_state_dict(
    pa_sd: dict,
    pb_sd: dict,
    config,
    granularity: str,
    genotype: str,
    alphas: Optional[list[float]] = None
) -> dict:
    """
    Build a mosaic state dict by interpolating between two model state dicts.
    
    Args:
        pa_sd: state dict of parent A
        pb_sd: state dict of parent B
        config: model config with num_hidden_layers, hidden_size, num_attention_heads
        granularity: one of 'G-layer', 'G-block', 'G-head'
        genotype: bitstring indicating which parent to use for each locus
        alphas: optional list of alpha values per locus (overrides genotype)
    
    Returns:
        New state dict with interpolated parameters.
    """
    from mosaic.model_utils import SUPPORTED_LLAMA_STYLE_TYPES, get_text_config

    cfg = get_text_config(config)
    if getattr(cfg, "model_type", "gpt_neox") in SUPPORTED_LLAMA_STYLE_TYPES and alphas is None:
        from mosaic.qwen2_mosaic import build_mosaic_state_dict as qwen2_build
        g_ints = [int(c) for c in genotype]
        return qwen2_build(pa_sd, pb_sd, g_ints, granularity, cfg)

    L = config.num_hidden_layers
    D = config.hidden_size
    H = config.num_attention_heads
    d_head = D // H
    
    loci = list_loci(L, H, granularity)
    
    # Validate genotype length
    if len(genotype) != len(loci):
        raise ValueError(
            f"Genotype length ({len(genotype)}) does not match number of loci ({len(loci)})"
        )
    
    if alphas is not None and len(alphas) != len(loci):
        raise ValueError(
            f"Alphas length ({len(alphas)}) does not match number of loci ({len(loci)})"
        )
    
    # Start from a deep copy of pa_sd to preserve non-parameter tensors like inv_freq
    import copy
    mosaic_sd = copy.deepcopy(pa_sd)
    
    # Helper to get alpha for a locus index
    def get_alpha(idx: int) -> float:
        if alphas is not None:
            return float(alphas[idx])
        else:
            return float(genotype[idx])
    
    # Helper to interpolate two tensors
    def interp_tensor(pa_t: torch.Tensor, pb_t: torch.Tensor, alpha: float) -> torch.Tensor:
        if alpha == 0.0:
            return pa_t.clone()
        elif alpha == 1.0:
            return pb_t.clone()
        else:
            return (1 - alpha) * pa_t + alpha * pb_t
    
    # Process each locus
    for idx, locus in enumerate(loci):
        alpha = get_alpha(idx)
        ltype = locus['type']
        
        if ltype == 'embed_in':
            key = 'gpt_neox.embed_in.weight'
            if key in pa_sd and key in pb_sd:
                mosaic_sd[key] = interp_tensor(pa_sd[key], pb_sd[key], alpha)
        
        elif ltype == 'final_out':
            keys = [
                'gpt_neox.final_layer_norm.weight',
                'gpt_neox.final_layer_norm.bias',
                'embed_out.weight',
                'embed_out.bias',
                'lm_head.weight',
                'lm_head.bias',
            ]
            for key in keys:
                if key in pa_sd and key in pb_sd:
                    mosaic_sd[key] = interp_tensor(pa_sd[key], pb_sd[key], alpha)
        
        elif ltype == 'layer':
            layer = locus['layer']
            prefix = f'gpt_neox.layers.{layer}.'
            for key in pa_sd:
                if key.startswith(prefix):
                    if key in pb_sd:
                        mosaic_sd[key] = interp_tensor(pa_sd[key], pb_sd[key], alpha)
        
        elif ltype == 'attn':
            layer = locus['layer']
            prefixes = [
                f'gpt_neox.layers.{layer}.input_layernorm.',
                f'gpt_neox.layers.{layer}.attention.query_key_value.',
                f'gpt_neox.layers.{layer}.attention.dense.'
            ]
            for key in pa_sd:
                if any(key.startswith(p) for p in prefixes):
                    if key in pb_sd:
                        mosaic_sd[key] = interp_tensor(pa_sd[key], pb_sd[key], alpha)
        
        elif ltype == 'mlp':
            layer = locus['layer']
            prefixes = [
                f'gpt_neox.layers.{layer}.post_attention_layernorm.',
                f'gpt_neox.layers.{layer}.mlp.'
            ]
            for key in pa_sd:
                if any(key.startswith(p) for p in prefixes):
                    if key in pb_sd:
                        mosaic_sd[key] = interp_tensor(pa_sd[key], pb_sd[key], alpha)
        
        elif ltype == 'head':
            layer = locus['layer']
            head = locus['head']
            
            # Handle query_key_value weight and bias: slice rows [h*3*d_head : (h+1)*3*d_head]
            qkv_weight_key = f'gpt_neox.layers.{layer}.attention.query_key_value.weight'
            qkv_bias_key = f'gpt_neox.layers.{layer}.attention.query_key_value.bias'
            
            row_start = head * 3 * d_head
            row_end = (head + 1) * 3 * d_head
            
            if qkv_weight_key in pa_sd and qkv_weight_key in pb_sd:
                pa_w = pa_sd[qkv_weight_key]
                pb_w = pb_sd[qkv_weight_key]
                # Interpolate only the sliced rows
                new_w = mosaic_sd.get(qkv_weight_key, pa_w.clone())
                if alpha == 0.0:
                    new_w[row_start:row_end, :] = pa_w[row_start:row_end, :].clone()
                elif alpha == 1.0:
                    new_w[row_start:row_end, :] = pb_w[row_start:row_end, :].clone()
                else:
                    new_w[row_start:row_end, :] = (1 - alpha) * pa_w[row_start:row_end, :] + alpha * pb_w[row_start:row_end, :]
                mosaic_sd[qkv_weight_key] = new_w
            
            if qkv_bias_key in pa_sd and qkv_bias_key in pb_sd:
                pa_b = pa_sd[qkv_bias_key]
                pb_b = pb_sd[qkv_bias_key]
                new_b = mosaic_sd.get(qkv_bias_key, pa_b.clone())
                if alpha == 0.0:
                    new_b[row_start:row_end] = pa_b[row_start:row_end].clone()
                elif alpha == 1.0:
                    new_b[row_start:row_end] = pb_b[row_start:row_end].clone()
                else:
                    new_b[row_start:row_end] = (1 - alpha) * pa_b[row_start:row_end] + alpha * pb_b[row_start:row_end]
                mosaic_sd[qkv_bias_key] = new_b
            
            # Handle dense weight: slice columns [:, h*d_head : (h+1)*d_head]
            dense_weight_key = f'gpt_neox.layers.{layer}.attention.dense.weight'
            col_start = head * d_head
            col_end = (head + 1) * d_head
            
            if dense_weight_key in pa_sd and dense_weight_key in pb_sd:
                pa_w = pa_sd[dense_weight_key]
                pb_w = pb_sd[dense_weight_key]
                new_w = mosaic_sd.get(dense_weight_key, pa_w.clone())
                if alpha == 0.0:
                    new_w[:, col_start:col_end] = pa_w[:, col_start:col_end].clone()
                elif alpha == 1.0:
                    new_w[:, col_start:col_end] = pb_w[:, col_start:col_end].clone()
                else:
                    new_w[:, col_start:col_end] = (1 - alpha) * pa_w[:, col_start:col_end] + alpha * pb_w[:, col_start:col_end]
                mosaic_sd[dense_weight_key] = new_w
            
            # For head h==0, also assign input_layernorm.* and attention.dense.bias to this head's locus
            if head == 0:
                # input_layernorm keys
                iln_prefix = f'gpt_neox.layers.{layer}.input_layernorm.'
                for key in pa_sd:
                    if key.startswith(iln_prefix):
                        if key in pb_sd:
                            mosaic_sd[key] = interp_tensor(pa_sd[key], pb_sd[key], alpha)
                
                # attention.dense.bias
                dense_bias_key = f'gpt_neox.layers.{layer}.attention.dense.bias'
                if dense_bias_key in pa_sd and dense_bias_key in pb_sd:
                    mosaic_sd[dense_bias_key] = interp_tensor(pa_sd[dense_bias_key], pb_sd[dense_bias_key], alpha)
        
        else:
            raise ValueError(f"Unknown locus type: {ltype}")
    
    return mosaic_sd
