import torch
import numpy as np
from scipy.optimize import curve_fit


def positional_autocorrelation(layer_acts: torch.Tensor, max_d: int = 64) -> dict:
    """Compute positional autocorrelation of layer activations.
    
    Args:
        layer_acts: [N_seq, seq_len, d_model] tensor
        max_d: maximum distance to compute
    
    Returns:
        dict with 'by_d', 'decay_rate', 'xi'
    """
    N_seq, seq_len, d_model = layer_acts.shape
    
    # Center across (N_seq, seq_len) dimensions
    centered = layer_acts - layer_acts.mean(dim=(0, 1), keepdim=True)
    
    # L2-normalize vectors along d_model dimension
    norms = torch.norm(centered, dim=-1, keepdim=True)
    normalized = centered / (norms + 1e-8)
    
    # Compute mean cosine similarity between positions t and t+d for each d
    max_d_actual = min(max_d, seq_len - 1)
    by_d = []
    
    for d in range(1, max_d_actual + 1):
        # For each sequence, compute dot product between position t and t+d
        # normalized[:, :seq_len-d, :] * normalized[:, d:, :] gives [N_seq, seq_len-d, d_model]
        products = normalized[:, :seq_len - d, :] * normalized[:, d:, :]
        cos_sim = products.sum(dim=-1)  # [N_seq, seq_len-d]
        mean_cos = cos_sim.mean().item()
        by_d.append(mean_cos)
    
    # Fit exp(-d / xi) to the autocorrelation values
    d_values = np.arange(1, max_d_actual + 1, dtype=np.float64)
    acf_values = np.array(by_d, dtype=np.float64)
    
    def exp_decay(d, xi):
        return np.exp(-d / xi)
    
    # Initial guess for xi
    initial_xi = max(1.0, seq_len / 2.0)
    
    try:
        popt, _ = curve_fit(exp_decay, d_values, acf_values, p0=[initial_xi], maxfev=5000)
        xi = float(popt[0])
    except Exception:
        # Fallback: estimate xi from where ACF drops to 1/e
        threshold = np.exp(-1.0)
        idx = np.argmax(acf_values < threshold) if np.any(acf_values < threshold) else len(acf_values) - 1
        xi = float(d_values[idx]) if idx > 0 else 1.0
    
    decay_rate = 1.0 / xi if xi != 0 else 0.0
    
    return {
        'by_d': by_d,
        'decay_rate': decay_rate,
        'xi': xi
    }
