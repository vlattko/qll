import math
import torch


def compute_meff(acts: torch.Tensor) -> dict:
    if not isinstance(acts, torch.Tensor):
        acts = torch.as_tensor(acts)
    if acts.dim() != 2:
        raise ValueError("acts must be a [N, D] tensor")

    N, D = acts.shape
    if N < 2:
        raise ValueError("need at least 2 samples to standardize and compute correlations")

    x = acts.detach().to(dtype=torch.float64)
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=True)

    mask = std > 0
    n_dims = int(mask.sum().item())
    if n_dims == 0:
        return {'meff': 0.0, 'pr': 0.0, 'top1_var_frac': 0.0, 'n_dims': 0}

    xm = x[:, mask]
    mean = mean[mask]
    std = std[mask]
    Z = (xm - mean) / std

    R = (Z.T @ Z) / (N - 1)
    R = (R + R.T) / 2.0

    lam = torch.linalg.eigvalsh(R)
    lam = torch.clamp(lam, min=0.0)
    lam_list = lam.tolist()

    meff = 0.0
    for l in lam_list:
        meff += (1.0 if l >= 1.0 else 0.0) + (l - math.floor(l))

    s1 = sum(lam_list)
    s2 = sum(l * l for l in lam_list)
    pr = (s1 * s1) / (s2 + 1e-12)

    top1 = max(lam_list) if lam_list else 0.0
    top1_var_frac = (top1 / s1) if s1 > 0 else 0.0

    return {
        'meff': float(meff),
        'pr': float(pr),
        'top1_var_frac': float(top1_var_frac),
        'n_dims': n_dims,
    }
