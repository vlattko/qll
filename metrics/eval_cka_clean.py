import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add parent directory to path to import metrics.cka
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metrics.cka import linear_cka, depth_ld_decay


def load_plan(plan_path: str) -> list[dict]:
    """Load the plan JSON file."""
    with open(plan_path, 'r') as f:
        plan = json.load(f)
    return plan


def get_unique_checkpoints(plan: list[dict]) -> list[str]:
    """Extract unique checkpoint paths/ids from plan entries."""
    ckpts = set()
    for entry in plan:
        if 'ckpt_path' in entry and entry['ckpt_path']:
            ckpts.add(entry['ckpt_path'])
    return sorted(ckpts)


def load_model_and_tokenizer(ckpt_path: str, device: str = "cuda"):
    """Load model and tokenizer from local path or HF id."""
    # Check if it's a local path that exists
    if os.path.exists(ckpt_path):
        model_path = ckpt_path
    else:
        # Assume it's an HF model id like Qwen/Qwen2.5-0.5B
        model_path = ckpt_path
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def extract_hidden_states(model, input_ids: torch.Tensor, batch_size: int = 16) -> list[torch.Tensor]:
    """
    Extract hidden states from all layers (excluding embedding layer).
    
    Args:
        model: The transformer model.
        input_ids: Input token IDs of shape [N_seqs, seq_len].
        batch_size: Batch size for processing.
    
    Returns:
        List of tensors, one per layer (24 layers for Qwen2.5-0.5B), each of shape [N_tokens, D].
    """
    all_hidden_states = []
    n_seqs = input_ids.shape[0]
    
    with torch.no_grad():
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            batch_input_ids = input_ids[start:end].to(model.device)
            
            outputs = model(
                input_ids=batch_input_ids,
                output_hidden_states=True,
                return_dict=True,
            )
            
            hs = outputs.hidden_states[1:]  # Skip embedding
            
            for layer_idx, layer_hs in enumerate(hs):
                if len(all_hidden_states) <= layer_idx:
                    all_hidden_states.append([])
                all_hidden_states[layer_idx].append(layer_hs.cpu())
    
    # Concatenate along batch dimension for each layer
    final_layers = []
    for layer_list in all_hidden_states:
        concatenated = torch.cat(layer_list, dim=0)  # [N_seqs, seq_len, D]
        final_layers.append(concatenated)
    
    return final_layers


def prepare_activations_clean(hidden_states: list[torch.Tensor]) -> list[torch.Tensor]:
    """
    Prepare activations by dropping token position 0 and z-scoring each feature dimension.
    
    Args:
        hidden_states: List of tensors, each [N_seqs, seq_len, D].
    
    Returns:
        List of tensors, each [N_tokens, D] where N_tokens = N_seqs * (seq_len - 1).
    """
    cleaned = []
    for hs in hidden_states:
        # Drop token position 0: keep [:, 1:, :]
        hs_dropped = hs[:, 1:, :]  # [N_seqs, seq_len-1, D]
        
        # Reshape to [N_tokens, D]
        n_seqs, seq_len_minus_1, d = hs_dropped.shape
        hs_flat = hs_dropped.reshape(n_seqs * (seq_len_minus_1), d)  # [N_tokens, D]
        
        # Z-score each feature dimension across tokens
        mean = hs_flat.mean(dim=0, keepdim=True)
        std = hs_flat.std(dim=0, keepdim=True) + 1e-6
        hs_zscored = (hs_flat - mean) / std
        
        cleaned.append(hs_zscored.float())
    
    return cleaned


def prepare_activations_raw(hidden_states: list[torch.Tensor]) -> list[torch.Tensor]:
    """
    Prepare raw activations by reshaping all tokens to [N_tokens, D].
    
    Args:
        hidden_states: List of tensors, each [N_seqs, seq_len, D].
    
    Returns:
        List of tensors, each [N_tokens, D].
    """
    raw = []
    for hs in hidden_states:
        n_seqs, seq_len, d = hs.shape
        hs_flat = hs.reshape(n_seqs * seq_len, d)  # [N_tokens, D]
        raw.append(hs_flat.float())
    
    return raw


def compute_cka_metrics(clean_acts: list[torch.Tensor], raw_acts: list[torch.Tensor], base_clean_acts: list[torch.Tensor] | None = None) -> dict:
    """
    Compute CKA metrics for clean and raw activations.
    
    Args:
        clean_acts: List of z-scored, token-0-dropped activations per layer.
        raw_acts: List of raw activations per layer.
    
    Returns:
        Dictionary with computed metrics.
    """
    results = {}
    
    # Clean CKA analysis
    clean_decay = depth_ld_decay(clean_acts, max_k=8)
    results['clean_lambda'] = clean_decay['lambda']
    
    # Per-layer k=1 CKA values for clean
    per_layer_k1_clean = clean_decay['per_layer_k1']
    n_layers = len(per_layer_k1_clean)
    
    # Shallow: layers 0..5 (indices 0-4 in per_layer_k1, since it's between layer i and i+1)
    # Actually, per_layer_k1[i] is CKA between layer i and layer i+1.
    # "layers 0..5" means the first 6 layers' adjacent pairs: indices 0-4 in per_layer_k1? 
    # Let me re-read: "clean_cka_k1_shallow (layers 0..5)" - this likely means CKA values for adjacent pairs within layers 0-5, i.e., pairs (0,1), (1,2), ..., (4,5) -> indices 0-4 in per_layer_k1.
    # But wait, there are 24 layers, so 23 adjacent pairs. Layers 0..5 means the first 6 layers, which gives 5 adjacent pairs (indices 0-4).
    
    shallow_indices = list(range(0, min(5, len(per_layer_k1_clean))))  # indices 0-4 for layers 0-5
    mid_indices = list(range(6, min(15, len(per_layer_k1_clean))))     # indices 6-14 for layers 6-15? 
    # Wait: "mid (layers 6..15)" - adjacent pairs within layers 6-15 would be pairs (6,7),...,(14,15) -> indices 6-14 in per_layer_k1.
    # But index i in per_layer_k1 corresponds to pair (i, i+1). So for layers 6..15, we want pairs where both layers are in [6,15], i.e., pairs (6,7),...,(14,15) -> indices 6-14.
    
    # Deep: "layers 16..22" - adjacent pairs within layers 16-22: pairs (16,17),...,(21,22) -> indices 16-21 in per_layer_k1.
    deep_indices = list(range(16, min(22, len(per_layer_k1_clean))))   # indices 16-21 for layers 16-22
    
    if shallow_indices:
        results['clean_cka_k1_shallow'] = float(np.mean([per_layer_k1_clean[i] for i in shallow_indices]))
    else:
        results['clean_cka_k1_shallow'] = float('nan')
    
    if mid_indices:
        results['clean_cka_k1_mid'] = float(np.mean([per_layer_k1_clean[i] for i in mid_indices]))
    else:
        results['clean_cka_k1_mid'] = float('nan')
    
    if deep_indices:
        results['clean_cka_k1_deep'] = float(np.mean([per_layer_k1_clean[i] for i in deep_indices]))
    else:
        results['clean_cka_k1_deep'] = float('nan')
    
    # Overall mean of k=1 CKA for clean
    if per_layer_k1_clean:
        results['clean_cka_k1_mean'] = float(np.mean(per_layer_k1_clean))
    else:
        results['clean_cka_k1_mean'] = float('nan')
    
    # Raw CKA analysis
    raw_decay = depth_ld_decay(raw_acts, max_k=8)
    results['raw_lambda'] = raw_decay['lambda']
    
    per_layer_k1_raw = raw_decay['per_layer_k1']
    if per_layer_k1_raw:
        results['raw_cka_k1_mean'] = float(np.mean(per_layer_k1_raw))
    else:
        results['raw_cka_k1_mean'] = float('nan')
    
    # Clean CKA to base (A0) for shallow (0..5) and deep (6..23)
    if base_clean_acts is not None and len(base_clean_acts) == len(clean_acts):
        sh_vals = [linear_cka(base_clean_acts[i], clean_acts[i]) for i in range(min(6, len(clean_acts)))]
        dp_vals = [linear_cka(base_clean_acts[i], clean_acts[i]) for i in range(6, len(clean_acts))]
        results['clean_cka_to_base_shallow'] = float(np.mean(sh_vals)) if sh_vals else float('nan')
        results['clean_cka_to_base_deep'] = float(np.mean(dp_vals)) if dp_vals else float('nan')
    else:
        results['clean_cka_to_base_shallow'] = 1.0
        results['clean_cka_to_base_deep'] = 1.0
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Test whether massive activations / token-0 sinks hid depth CKA structure in Qwen2.5-0.5B.")
    parser.add_argument('--plan', type=str, default='results/p3_plan.json', help='Path to plan JSON file')
    parser.add_argument('--probe-pt', type=str, default='data/probe_set.pt', help='Path to probe set .pt file')
    parser.add_argument('--n-seqs', type=int, default=128, help='Number of sequences to use')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size for inference')
    parser.add_argument('--out-parquet', type=str, default='results/cka_clean.parquet', help='Output parquet file path')
    
    args = parser.parse_args()
    
    # Load plan
    print(f"Loading plan from {args.plan}")
    plan = load_plan(args.plan)
    
    # Get unique checkpoints
    unique_ckpts = get_unique_checkpoints(plan)
    print(f"Found {len(unique_ckpts)} unique checkpoints")
    
    # Load probe data
    print(f"Loading probe data from {args.probe_pt}")
    probe_data = torch.load(args.probe_pt, map_location='cpu')
    
    if 'pile_input_ids' not in probe_data:
        raise KeyError("probe_data does not contain 'pile_input_ids'")
    
    pile_input_ids = probe_data['pile_input_ids'][:args.n_seqs]
    print(f"Using {pile_input_ids.shape[0]} sequences with shape {pile_input_ids.shape}")
    
    # Prepare output directory
    out_path = Path(args.out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    results_rows = []
    base_clean_acts = None

    for ckpt in unique_ckpts:
        print(f"\nProcessing checkpoint: {ckpt}")
        
        # Check if checkpoint exists locally or is an HF id
        local_exists = os.path.exists(ckpt)
        if not local_exists:
            # Try to load as HF model id
            try:
                from transformers import AutoConfig
                config = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
                print(f"  Loading from HF hub: {ckpt}")
            except Exception as e:
                print(f"  Skipping {ckpt}: not found locally and cannot load from HF: {e}")
                continue
        
        try:
            model, tokenizer = load_model_and_tokenizer(ckpt, device="cuda")
        except Exception as e:
            print(f"  Failed to load model {ckpt}: {e}")
            continue
        
        # Extract hidden states
        print(f"  Extracting hidden states...")
        try:
            hidden_states = extract_hidden_states(model, pile_input_ids, batch_size=args.batch_size)
            clean_acts = prepare_activations_clean(hidden_states)
            raw_acts = prepare_activations_raw(hidden_states)
            if base_clean_acts is None and "Qwen/Qwen2.5-0.5B" in ckpt:
                base_clean_acts = clean_acts
            metrics = compute_cka_metrics(clean_acts, raw_acts, base_clean_acts=base_clean_acts)
            del model
            torch.cuda.empty_cache()

            matching = [e for e in plan if e.get("ckpt_path") == ckpt]
            for entry in matching:
                row = {
                    "arm": entry.get("arm", ""),
                    "seed": int(entry.get("seed", 0)),
                    "step": int(entry.get("step", 0)),
                    "matched": bool(entry.get("matched", False)),
                    "ckpt_path": ckpt,
                }
                row.update(metrics)
                results_rows.append(row)
            print(
                f"  clean_lambda={metrics['clean_lambda']:.2f} "
                f"(k1 sh={metrics['clean_cka_k1_shallow']:.4f}, mid={metrics['clean_cka_k1_mid']:.4f}, deep={metrics['clean_cka_k1_deep']:.4f}) "
                f"| raw_lambda={metrics['raw_lambda']:.2f}",
                flush=True,
            )
        except Exception as e:
            print(f"  Error processing {ckpt}: {e}")

    if results_rows:
        df_out = pd.DataFrame(results_rows)
        df_out.to_parquet(out_path, index=False)
        print(f"\nSaved {len(df_out)} rows to {out_path}")


if __name__ == "__main__":
    main()
