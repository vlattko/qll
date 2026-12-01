#!/usr/bin/env python3
"""Quantify sparse weight-update subnetwork reproducibility across seeds and arms."""

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-path", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--manifest", required=True)
    p.add_argument("--top-fracs", default="0.05,0.10,0.20")
    p.add_argument("--out-json", default="results/weight_overlap.json")
    return p.parse_args()


def load_base_state_dict(base_path: str) -> Dict[str, torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(
        base_path, low_cpu_mem_usage=True, torch_dtype=torch.float32
    )
    sd = {k: v.cpu().float() for k, v in model.state_dict().items()}
    del model
    return sd


def _layer_sort_key(k: str) -> Tuple[int, str]:
    parts = k.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1]), k
    return 10**9, k


def filter_transformer_weights(sd: Dict[str, torch.Tensor]) -> List[Tuple[str, torch.Tensor]]:
    """Collect 2D+ tensors inside transformer blocks, sorted numerically by layer then key."""
    items = []
    for k in sorted(sd.keys(), key=_layer_sort_key):
        if ".layers." not in k:
            continue
        t = sd[k]
        if t.dim() >= 2:
            items.append((k, t))
    return items


def flatten_tensors(tensors: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors], dim=0).float()


def compute_delta(
    ckpt_sd: Dict[str, torch.Tensor],
    base_vec: torch.Tensor,
    parent_vec: Optional[torch.Tensor],
    selected_keys: List[str],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute delta_base and optionally delta_parent."""
    ckpt_tensors = []
    for k in selected_keys:
        if k not in ckpt_sd:
            return None, None
        ckpt_tensors.append(ckpt_sd[k].cpu().float())
    ckpt_vec = flatten_tensors(ckpt_tensors)

    delta_base = (ckpt_vec - base_vec).float()

    delta_parent = None
    if parent_vec is not None:
        delta_parent = (ckpt_vec - parent_vec).float()

    return delta_base, delta_parent


def compute_stats(delta: torch.Tensor) -> Dict[str, float]:
    """Compute L2 norm and fraction of coords with |delta| > 1e-4."""
    l2 = torch.linalg.norm(delta, ord=2).item()
    frac_nonzero = (delta.abs() > 1e-4).float().mean().item()
    return {"l2_norm": l2, "frac_nonzero": frac_nonzero}


def compute_topk_thresholds(
    delta: torch.Tensor, top_fracs: List[float]
) -> Dict[str, float]:
    """Compute top-k magnitude thresholds using strided subsample."""
    n = delta.numel()
    max_subsample = 1_000_000
    if n > max_subsample:
        stride = n // max_subsample + 1
        subsample = delta[::stride].abs()
    else:
        subsample = delta.abs()

    thresholds = {}
    for frac in top_fracs:
        q = 1.0 - frac
        thresh = torch.quantile(subsample, q).item()
        thresholds[f"top_{frac}"] = thresh
    return thresholds


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute cosine similarity in float64."""
    a64 = a.double()
    b64 = b.double()
    dot = torch.dot(a64, b64).item()
    norm_a = torch.linalg.norm(a64, ord=2).item()
    norm_b = torch.linalg.norm(b64, ord=2).item()
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def jaccard_topk(a: torch.Tensor, b: torch.Tensor, frac: float) -> Tuple[float, float]:
    """Compute vectorized Jaccard index on top-frac coords by magnitude."""
    n = a.numel()
    k = max(1, int(n * frac))
    stride = max(1, n // 1_000_000)
    ta = torch.quantile(a[::stride].abs(), 1.0 - frac).item()
    tb = torch.quantile(b[::stride].abs(), 1.0 - frac).item()
    if ta == 0.0 or tb == 0.0:
        return 0.0, 0.0
    ma = a.abs() >= ta
    mb = b.abs() >= tb
    intersection = int((ma & mb).sum().item())
    union = int((ma | mb).sum().item())
    if union == 0:
        return 0.0, 0.0
    jaccard = intersection / union
    expected_jaccard = frac / (2.0 - frac) if (2.0 - frac) > 0 else 1.0
    fold_enrichment = jaccard / expected_jaccard if expected_jaccard > 0 else 0.0
    return jaccard, fold_enrichment


def compute_stratified_expected_jaccard(
    a: torch.Tensor,
    b: torch.Tensor,
    frac: float,
    tensor_spans: List[Tuple[int, int]],
    slice_offset: int = 0,
) -> Tuple[float, float]:
    """
    Compute tensor-stratified expected Jaccard under random placement within each tensor,
    conditioned on the actual per-tensor hit counts k_a, k_b of the global top-k% masks.

    This accounts for heterogeneous parameter-magnitude concentrations across tensors
    (without collapsing algebraically to frac / (2 - frac)).
    """
    if not tensor_spans:
        return 0.0, 0.0

    n_total = a.numel()
    k = max(1, int(n_total * frac))
    _, idx_a = torch.topk(a.abs(), k, sorted=False)
    _, idx_b = torch.topk(b.abs(), k, sorted=False)
    ma = torch.zeros(n_total, dtype=torch.bool, device=a.device)
    mb = torch.zeros(n_total, dtype=torch.bool, device=b.device)
    ma[idx_a] = True
    mb[idx_b] = True

    numerator = 0.0
    denominator = 0.0

    for start, end in tensor_spans:
        s = start - slice_offset
        e = end - slice_offset
        n_t = e - s
        if n_t <= 0 or s < 0 or e > n_total:
            continue
        k_a = int(ma[s:e].sum().item())
        k_b = int(mb[s:e].sum().item())
        if k_a == 0 and k_b == 0:
            continue
        exp_inter_t = (k_a * k_b) / n_t
        exp_union_t = k_a + k_b - exp_inter_t

        numerator += exp_inter_t
        denominator += exp_union_t

    if denominator == 0:
        return 0.0, 0.0

    expected_jaccard_strat = numerator / denominator
    return expected_jaccard_strat, 1.0  # fold enrichment will be computed as actual/expected


def sanitize(val):
    """Convert NaN/inf to None."""
    if isinstance(val, float):
        if np.isnan(val) or np.isinf(val):
            return None
    return val


def main():
    args = parse_args()

    # Load manifest
    with open(args.manifest, "r") as f:
        manifest = json.load(f)

    top_fracs = [float(x.strip()) for x in args.top_fracs.split(",")]

    # Load base model weights
    print("Loading base model...")
    base_sd = load_base_state_dict(args.base_path)

    # Filter and collect transformer block weights
    filtered_items = filter_transformer_weights(base_sd)
    selected_keys = [k for k, _ in filtered_items]
    base_tensors = [t for _, t in filtered_items]
    base_vec = flatten_tensors(base_tensors)
    D = base_vec.numel()

    # Determine layer indices from keys
    layer_indices = []
    for k in selected_keys:
        parts = k.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    layer_indices.append(int(parts[i + 1]))
                except ValueError:
                    pass
    num_layers = max(layer_indices) + 1 if layer_indices else 0

    # Per-layer spans (start, end indices in flattened vector)
    layer_spans = {}
    offset = 0
    for k, t in filtered_items:
        numel = t.numel()
        parts = k.split(".")
        lid = None
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    lid = int(parts[i + 1])
                except ValueError:
                    pass
        if lid is not None:
            if lid not in layer_spans:
                layer_spans[lid] = [offset, offset + numel]
            else:
                layer_spans[lid][1] = offset + numel
        offset += numel

    # Build tensor spans for stratified computation: list of (start, end) for each tensor in selected_keys
    tensor_spans_full = []
    offset = 0
    for k, t in filtered_items:
        numel = t.numel()
        tensor_spans_full.append((offset, offset + numel))
        offset += numel

    print(f"Base model: {len(selected_keys)} tensors, D={D}, layers={num_layers}")

    # Process each manifest entry
    labels = sorted(manifest.keys())
    deltas_base = {}  # label -> delta tensor
    deltas_parent = {}  # label -> delta tensor (if parent exists)
    stats_per_label = {}
    parent_cache = {}  # parent_path -> vec

    for label in labels:
        entry = manifest[label]
        ckpt_path = entry["ckpt"]
        arm = entry.get("arm", "unknown")
        seed = entry.get("seed", -1)
        parent_path = entry.get("parent", None)

        print(f"Processing {label} (arm={arm}, seed={seed})...")

        # Load checkpoint state dict
        ckpt_model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, low_cpu_mem_usage=True, torch_dtype=torch.float32
        )
        ckpt_sd = {k: v.cpu().float() for k, v in ckpt_model.state_dict().items()}
        del ckpt_model

        # Compute parent vector if needed
        parent_vec = None
        if parent_path and parent_path != args.base_path:
            if parent_path not in parent_cache:
                print(f"  Loading parent {parent_path}...")
                pmodel = AutoModelForCausalLM.from_pretrained(
                    parent_path, low_cpu_mem_usage=True, torch_dtype=torch.float32
                )
                psd = {k: v.cpu().float() for k, v in pmodel.state_dict().items()}
                del pmodel
                # Extract only selected keys
                p_tensors = []
                for k in selected_keys:
                    if k in psd:
                        p_tensors.append(psd[k])
                parent_cache[parent_path] = flatten_tensors(p_tensors)
            parent_vec = parent_cache[parent_path]

        delta_base, delta_parent = compute_delta(ckpt_sd, base_vec, parent_vec, selected_keys)

        if delta_base is None:
            print(f"  WARNING: missing keys for {label}, skipping")
            continue

        deltas_base[label] = delta_base
        if delta_parent is not None:
            deltas_parent[label] = delta_parent

        # Compute per-label stats
        base_stats = compute_stats(delta_base)
        thresholds = compute_topk_thresholds(delta_base, top_fracs)
        label_stats = {
            "arm": arm,
            "seed": seed,
            **base_stats,
            **thresholds,
        }

        if delta_parent is not None:
            parent_stats = compute_stats(delta_parent)
            label_stats["parent_l2_norm"] = parent_stats["l2_norm"]
            label_stats["parent_frac_nonzero"] = parent_stats["frac_nonzero"]

        stats_per_label[label] = label_stats

    # Compute NxN matrices for delta_base
    N = len(deltas_base)
    labels_with_delta = sorted(deltas_base.keys())

    cos_sim_matrix = np.zeros((N, N), dtype=np.float64)
    jaccard_matrices = {f"top_{frac}": np.zeros((N, N), dtype=np.float64) for frac in top_fracs}
    fold_enrichment_matrices = {f"top_{frac}": np.zeros((N, N), dtype=np.float64) for frac in top_fracs}

    label_to_idx = {l: i for i, l in enumerate(labels_with_delta)}

    print("Computing pairwise similarities (delta_base)...")
    for i, li in enumerate(labels_with_delta):
        di = deltas_base[li]
        for j, lj in enumerate(labels_with_delta):
            if j < i:
                continue
            dj = deltas_base[lj]
            cs = cosine_similarity(di, dj)
            cos_sim_matrix[i, j] = cs
            cos_sim_matrix[j, i] = cs

            for frac in top_fracs:
                jac, fe = jaccard_topk(di, dj, frac)
                key = f"top_{frac}"
                jaccard_matrices[key][i, j] = jac
                jaccard_matrices[key][j, i] = jac
                fold_enrichment_matrices[key][i, j] = fe
                fold_enrichment_matrices[key][j, i] = fe

    # Compute NxN matrices for delta_parent (only where both have parent)
    labels_with_parent = sorted(deltas_parent.keys())
    Np = len(labels_with_parent)
    cos_sim_parent_matrix = np.zeros((Np, Np), dtype=np.float64)
    jaccard_parent_matrices = {f"top_{frac}": np.zeros((Np, Np), dtype=np.float64) for frac in top_fracs}
    fold_enrichment_parent_matrices = {f"top_{frac}": np.zeros((Np, Np), dtype=np.float64) for frac in top_fracs}

    if Np > 0:
        label_to_idx_p = {l: i for i, l in enumerate(labels_with_parent)}
        print("Computing pairwise similarities (delta_parent)...")
        for i, li in enumerate(labels_with_parent):
            di = deltas_parent[li]
            for j, lj in enumerate(labels_with_parent):
                if j < i:
                    continue
                dj = deltas_parent[lj]
                cs = cosine_similarity(di, dj)
                cos_sim_parent_matrix[i, j] = cs
                cos_sim_parent_matrix[j, i] = cs

                for frac in top_fracs:
                    jac, fe = jaccard_topk(di, dj, frac)
                    key = f"top_{frac}"
                    jaccard_parent_matrices[key][i, j] = jac
                    jaccard_parent_matrices[key][j, i] = jac
                    fold_enrichment_parent_matrices[key][i, j] = fe
                    fold_enrichment_parent_matrices[key][j, i] = fe

    # Compute early/mid/deep within-arm cross-seed cosine and Jaccard means
    # Group labels by arm
    arm_labels = defaultdict(list)
    for label in labels_with_delta:
        arm = stats_per_label[label]["arm"]
        arm_labels[arm].append(label)

    def get_layer_range_indices(layer_start, layer_end):
        """Get flattened vector indices for layers [layer_start, layer_end)."""
        start_idx = None
        end_idx = None
        for lid in range(num_layers):
            if lid >= layer_start and lid < layer_end:
                if lid in layer_spans:
                    s, e = layer_spans[lid]
                    if start_idx is None or s < start_idx:
                        start_idx = s
                    if end_idx is None or e > end_idx:
                        end_idx = e
        if start_idx is None or end_idx is None:
            return 0, D
        return start_idx, end_idx

    def get_tensor_spans_for_range(layer_start, layer_end):
        """Get tensor spans (start, end) for tensors in layers [layer_start, layer_end)."""
        spans = []
        for idx, (k, t) in enumerate(filtered_items):
            parts = k.split(".")
            lid = None
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts):
                    try:
                        lid = int(parts[i + 1])
                    except ValueError:
                        pass
            if lid is not None and layer_start <= lid < layer_end:
                start, end = tensor_spans_full[idx]
                spans.append((start, end))
        return spans

    third = num_layers // 3
    two_thirds = (2 * num_layers) // 3

    layer_ranges = {
        "early": (0, third),
        "mid": (third, two_thirds),
        "deep": (two_thirds, num_layers),
    }

    within_arm_stats = {}
    for arm, labels_in_arm in arm_labels.items():
        if len(labels_in_arm) < 2:
            continue
        seeds_in_arm = [stats_per_label[l]["seed"] for l in labels_in_arm]
        # Cross-seed pairs (different seeds)
        cross_seed_pairs = []
        for i, li in enumerate(labels_in_arm):
            for j, lj in enumerate(labels_in_arm):
                if i < j and stats_per_label[li]["seed"] != stats_per_label[lj]["seed"]:
                    cross_seed_pairs.append((li, lj))

        if not cross_seed_pairs:
            continue

        arm_result = {}
        for range_name, (ls, le) in layer_ranges.items():
            si, ei = get_layer_range_indices(ls, le)
            tensor_spans_range = get_tensor_spans_for_range(ls, le)
            
            cos_vals = []
            jac_vals = {f"top_{frac}": [] for frac in top_fracs}
            strat_null_vals = {f"top_{frac}": [] for frac in top_fracs}
            fe_strat_vals = {f"top_{frac}": [] for frac in top_fracs}

            for li, lj in cross_seed_pairs:
                di_full = deltas_base[li]
                dj_full = deltas_base[lj]
                di_slice = di_full[si:ei]
                dj_slice = dj_full[si:ei]

                if di_slice.numel() == 0 or dj_slice.numel() == 0:
                    continue

                cs = cosine_similarity(di_slice, dj_slice)
                cos_vals.append(cs)

                for frac in top_fracs:
                    jac, _ = jaccard_topk(di_slice, dj_slice, frac)
                    jac_vals[f"top_{frac}"].append(jac)
                    
                    # Compute stratified expected Jaccard and fold enrichment
                    exp_jac_strat, _ = compute_stratified_expected_jaccard(
                        di_slice, dj_slice, frac, tensor_spans_range, slice_offset=si
                    )
                    strat_null_vals[f"top_{frac}"].append(exp_jac_strat)
                    
                    # Fold enrichment vs stratified null
                    if exp_jac_strat > 0:
                        fe_strat = jac / exp_jac_strat
                    else:
                        fe_strat = 0.0
                    fe_strat_vals[f"top_{frac}"].append(fe_strat)

            if cos_vals:
                arm_result[f"{range_name}_cos_mean"] = float(np.mean(cos_vals))
                for frac in top_fracs:
                    key = f"top_{frac}"
                    if jac_vals[key]:
                        arm_result[f"{range_name}_jaccard_top{frac}_mean"] = float(
                            np.mean(jac_vals[key])
                        )
                    if strat_null_vals[key]:
                        arm_result[f"{range_name}_jaccard_top{frac}_strat_null"] = float(
                            np.mean(strat_null_vals[key])
                        )
                    if fe_strat_vals[key]:
                        arm_result[f"{range_name}_fe_strat_top{frac}"] = float(
                            np.mean(fe_strat_vals[key])
                        )

        within_arm_stats[arm] = arm_result

    # Build output JSON
    def matrix_to_list(mat, labels):
        return {
            "labels": labels,
            "matrix": [[sanitize(float(v)) for v in row] for row in mat],
        }

    output = {
        "base_path": args.base_path,
        "num_layers": num_layers,
        "total_params_D": D,
        "selected_tensor_keys": selected_keys,
        "top_fracs": top_fracs,
        "per_label_stats": {l: {k: sanitize(v) for k, v in s.items()} for l, s in stats_per_label.items()},
        "cosine_similarity_base": matrix_to_list(cos_sim_matrix, labels_with_delta),
        "jaccard_topk_base": {
            f"top_{frac}": matrix_to_list(jaccard_matrices[f"top_{frac}"], labels_with_delta)
            for frac in top_fracs
        },
        "fold_enrichment_base": {
            f"top_{frac}": matrix_to_list(fold_enrichment_matrices[f"top_{frac}"], labels_with_delta)
            for frac in top_fracs
        },
    }

    if Np > 0:
        output["cosine_similarity_parent"] = matrix_to_list(cos_sim_parent_matrix, labels_with_parent)
        output["jaccard_topk_parent"] = {
            f"top_{frac}": matrix_to_list(jaccard_parent_matrices[f"top_{frac}"], labels_with_parent)
            for frac in top_fracs
        }
        output["fold_enrichment_parent"] = {
            f"top_{frac}": matrix_to_list(fold_enrichment_parent_matrices[f"top_{frac}"], labels_with_parent)
            for frac in top_fracs
        }

    output["within_arm_layer_stats"] = within_arm_stats

    # Write output
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults written to {args.out_json}")
    print(f"Labels processed: {len(labels_with_delta)}")
    print(f"Labels with parent delta: {Np}")
    for arm, stats in within_arm_stats.items():
        print(f"  Arm '{arm}':")
        for k, v in sorted(stats.items()):
            print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")


if __name__ == "__main__":
    main()
