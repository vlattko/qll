import torch
import numpy as np
from scipy.optimize import curve_fit


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute linear CKA between two [N, D] tensors."""
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    
    XtX = X.T @ X  # [D1, D1]
    YtY = Y.T @ Y  # [D2, D2]
    XtY = X.T @ Y  # [D1, D2]
    
    numerator = torch.norm(XtY, p='fro') ** 2
    denominator = torch.norm(XtX, p='fro') * torch.norm(YtY, p='fro') + 1e-12
    
    return (numerator / denominator).item()


def same_layer_cka(acts_a: list[torch.Tensor], acts_b: list[torch.Tensor]) -> list[float]:
    """Compute CKA for each corresponding layer pair."""
    assert len(acts_a) == len(acts_b), "Lists must have same length"
    results = []
    for a, b in zip(acts_a, acts_b):
        # Ensure 2D [N, D]
        if a.dim() > 2:
            a = a.reshape(a.shape[0], -1)
        if b.dim() > 2:
            b = b.reshape(b.shape[0], -1)
        results.append(linear_cka(a.float(), b.float()))
    return results


def depth_ld_decay(acts: list[torch.Tensor], max_k: int = 8) -> dict:
    """Fit exponential decay of CKA with layer distance k."""
    n_layers = len(acts)
    
    # Compute per-layer CKA at distance k=1 (adjacent layers)
    per_layer_k1 = []
    for i in range(n_layers - 1):
        a, b = acts[i], acts[i + 1]
        if a.dim() > 2:
            a = a.reshape(a.shape[0], -1)
        if b.dim() > 2:
            b = b.reshape(b.shape[0], -1)
        per_layer_k1.append(linear_cka(a.float(), b.float()))
    
    # Compute CKA for each distance k from 1 to max_k
    by_k = {}
    for k in range(1, min(max_k + 1, n_layers)):
        ckas = []
        for i in range(n_layers - k):
            a, b = acts[i], acts[i + k]
            if a.dim() > 2:
                a = a.reshape(a.shape[0], -1)
            if b.dim() > 2:
                b = b.reshape(b.shape[0], -1)
            ckas.append(linear_cka(a.float(), b.float()))
        by_k[k] = float(np.mean(ckas))
    
    # Fit exp(-k / lambda) to mean CKA values
    ks = np.array(list(by_k.keys()), dtype=np.float64)
    vals = np.array(list(by_k.values()), dtype=np.float64)
    
    lam = None
    if len(ks) >= 2 and all(v > 0 for v in vals):
        def model(k, lam):
            return np.exp(-k / lam)
        
        try:
            popt, _ = curve_fit(model, ks, vals, p0=[1.0], bounds=(1e-6, 1e6), maxfev=5000)
            lam = float(popt[0])
        except Exception:
            # Fallback: linear fit on log(CKA) vs k
            log_vals = np.log(vals + 1e-12)
            coeffs = np.polyfit(ks, log_vals, 1)
            slope = coeffs[0]
            if slope < 0:
                lam = float(-1.0 / slope)
            else:
                lam = float('inf')
    elif len(ks) == 1:
        # Single point: assume lambda such that exp(-k/lam) = val
        k_val, v_val = ks[0], vals[0]
        if v_val > 0 and v_val < 1:
            lam = float(-k_val / np.log(v_val + 1e-12))
        else:
            lam = float('inf')
    else:
        lam = float('inf')
    
    return {
        'by_k': by_k,
        'lambda': lam,
        'per_layer_k1': per_layer_k1,
    }
