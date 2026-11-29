import re

import torch

_LAYER_RE = re.compile(r"(?:gpt_neox|model)\.layers\.(\d+)\.")


def _parse_layer(name: str):
    match = _LAYER_RE.search(name)
    return int(match.group(1)) if match else None


def _module_type(name: str) -> str:
    n = name.lower()
    if "norm" in n:
        return "norm"
    if "embed" in n or "wte" in n or "wpe" in n:
        return "embed"
    if "attn" in n or "attention" in n or "qkv" in n or "query_key_value" in n:
        return "attn"
    if "mlp" in n or "ffn" in n or "feed_forward" in n or "dense_h_to_4h" in n or "dense_4h_to_h" in n:
        return "mlp"
    return "other"


def compute_weight_deltas(
    parent_sd: dict[str, torch.Tensor],
    child_sd: dict[str, torch.Tensor],
    eps: float = 1e-5,
) -> list[dict]:
    results = []

    for name, parent in parent_sd.items():
        child = child_sd.get(name)
        if child is None:
            continue
        if not (torch.is_tensor(parent) and torch.is_tensor(child)):
            continue
        if not (parent.is_floating_point() and child.is_floating_point()):
            continue
        if parent.shape != child.shape:
            continue

        p = parent.float()
        c = child.float()
        delta = c - p

        rel_frob = float(delta.norm() / (p.norm() + 1e-12))
        if delta.numel() == 0:
            frac_changed = 0.0
        else:
            frac_changed = float((delta.abs() > eps * (p.abs() + 1e-12)).float().mean())

        results.append(
            {
                "name": name,
                "layer": _parse_layer(name),
                "module_type": _module_type(name),
                "numel": int(parent.numel()),
                "rel_frob": rel_frob,
                "frac_changed": frac_changed,
            }
        )

    return results
