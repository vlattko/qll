"""QTL analysis: single-locus scan, Ridge/GBLUP, epistasis, depth-share test, and H3 reproducibility."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from mosaic.build import list_loci


def unpack_genotypes(df: pd.DataFrame) -> np.ndarray:
    """Convert bitstring column 'genotype' into [N, n_loci] float64 matrix."""
    return np.array([[int(ch) for ch in g] for g in df["genotype"].tolist()], dtype=np.float64)


def locus_layer_map(
    granularity: str,
    num_layers: int = 16,
    num_heads: int = 8,
    num_kv_heads: int | None = None,
    model_type: str = "gpt_neox",
) -> list[int | None]:
    """Return layer index per locus (None for embed_in / final_out)."""
    return [loc.get("layer") for loc in list_loci(num_layers, num_heads, granularity, num_kv_heads=num_kv_heads, model_type=model_type)]


def single_locus_lods(X: np.ndarray, y: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Compute LOD = (N/2)*log10(RSS_0 / RSS_1) for each locus with f_b covariate."""
    n = len(y)
    X0 = np.column_stack([np.ones(n), fb])
    b0, *_ = np.linalg.lstsq(X0, y, rcond=None)
    r0 = y - X0 @ b0
    rss0 = float(np.dot(r0, r0))
    if rss0 <= 1e-18:
        return np.zeros(X.shape[1], dtype=np.float64)

    # Orthogonalize y and X against [1, fb] for fast vectorized permutation & scan
    Q, _ = np.linalg.qr(X0)
    y_perp = y - Q @ (Q.T @ y)
    X_perp = X - Q @ (Q.T @ X)
    rss0 = float(np.dot(y_perp, y_perp))
    x_norm2 = np.sum(X_perp * X_perp, axis=0)
    xy = X_perp.T @ y_perp
    valid = x_norm2 > 1e-12
    rss1 = np.full(X.shape[1], rss0, dtype=np.float64)
    rss1[valid] = np.maximum(rss0 - (xy[valid] ** 2) / x_norm2[valid], 1e-18)
    lods = (n / 2.0) * np.log10(np.maximum(rss0 / rss1, 1.0))
    return lods


def permutation_threshold(
    X: np.ndarray, y: np.ndarray, fb: np.ndarray, n_perm: int = 1000, seed: int = 42
) -> float:
    """Freedman-Lane conditional permutation threshold."""
    rng = np.random.default_rng(seed)
    n = len(y)
    X0 = np.column_stack([np.ones(n), fb])
    
    # Fit null model y ~ X0
    b0, *_ = np.linalg.lstsq(X0, y, rcond=None)
    y_hat0 = X0 @ b0
    e0 = y - y_hat0
    
    # QR decomposition of X0 for orthogonalization
    Q, _ = np.linalg.qr(X0)
    
    # Precompute orthogonalized X against X0
    X_perp = X - Q @ (Q.T @ X)
    x_norm2 = np.sum(X_perp * X_perp, axis=0)
    valid = x_norm2 > 1e-12
    
    max_lods = np.zeros(n_perm, dtype=np.float64)

    for p in range(n_perm):
        # Permute residuals
        e_perm = rng.permutation(e0)
        y_star = y_hat0 + e_perm
        
        # Orthogonalize y_star against Q (X0)
        y_star_perp = y_star - Q @ (Q.T @ y_star)
        
        rss0 = float(np.dot(y_star_perp, y_star_perp))
        if rss0 <= 1e-18:
            continue
            
        xy = X_perp.T @ y_star_perp
        rss1 = np.full(X.shape[1], rss0, dtype=np.float64)
        rss1[valid] = np.maximum(rss0 - (xy[valid] ** 2) / x_norm2[valid], 1e-18)
        
        lods = (n / 2.0) * np.log10(np.maximum(rss0 / rss1, 1.0))
        max_lods[p] = float(np.max(lods))

    return float(np.percentile(max_lods, 95))


def epistasis_scan(
    X: np.ndarray, y: np.ndarray, fb: np.ndarray, top_idx: np.ndarray, n_perm: int = 200, seed: int = 42
) -> dict:
    """Two-locus interaction scan on top_idx loci."""
    n = len(y)
    k = len(top_idx)
    mat = np.zeros((k, k), dtype=np.float64)
    pairs = []
    for a in range(k):
        for b in range(a + 1, k):
            i, j = int(top_idx[a]), int(top_idx[b])
            xa, xb = X[:, i], X[:, j]
            X_add = np.column_stack([np.ones(n), fb, xa, xb])
            b_add, *_ = np.linalg.lstsq(X_add, y, rcond=None)
            r_add = y - X_add @ b_add
            rss_add = float(np.dot(r_add, r_add))
            X_full = np.column_stack([X_add, xa * xb])
            b_full, *_ = np.linalg.lstsq(X_full, y, rcond=None)
            r_full = y - X_full @ b_full
            rss_full = max(float(np.dot(r_full, r_full)), 1e-18)
            lod = (n / 2.0) * np.log10(max(rss_add / rss_full, 1.0)) if rss_add > 1e-18 else 0.0
            mat[a, b] = mat[b, a] = lod
            pairs.append((i, j, float(lod)))

    rng = np.random.default_rng(seed)
    max_perm = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        best = 0.0
        for a in range(k):
            for b in range(a + 1, k):
                i, j = int(top_idx[a]), int(top_idx[b])
                xa, xb = X[:, i], X[:, j]
                X_add = np.column_stack([np.ones(n), fb, xa, xb])
                b_add, *_ = np.linalg.lstsq(X_add, yp, rcond=None)
                r_add = yp - X_add @ b_add
                rss_add = float(np.dot(r_add, r_add))
                X_full = np.column_stack([X_add, xa * xb])
                b_full, *_ = np.linalg.lstsq(X_full, yp, rcond=None)
                r_full = yp - X_full @ b_full
                rss_full = max(float(np.dot(r_full, r_full)), 1e-18)
                if rss_add > 1e-18:
                    best = max(best, (n / 2.0) * np.log10(max(rss_add / rss_full, 1.0)))
        max_perm.append(best)
    thresh = float(np.percentile(max_perm, 95)) if max_perm else 0.0
    return {"top_indices": [int(i) for i in top_idx], "lod_matrix": mat.tolist(), "threshold_95": thresh, "pairs": pairs}


def depth_share_test(
    effects: np.ndarray, layers: list[int | None], num_layers: int, n_perm: int = 1000, seed: int = 42
) -> dict:
    """Test whether shallow loci (layer < floor(L/4)) explain disproportionate variance via whole-layer permutation."""
    shallow_cut = max(1, num_layers // 4)
    layer_mask = np.array([l is not None for l in layers], dtype=bool)
    eff_layers = np.abs(effects[layer_mask]) ** 2
    l_vals = np.array([layers[i] for i in range(len(layers)) if layer_mask[i]], dtype=int)
    shallow_mask = l_vals < shallow_cut
    tot = float(np.sum(eff_layers))
    obs_share = float(np.sum(eff_layers[shallow_mask]) / tot) if tot > 1e-18 else 0.0
    exp_share = float(np.mean(shallow_mask)) if len(shallow_mask) else 0.0

    # Aggregate variance per layer so correlated loci within a layer move together in permutations
    unique_layers = np.unique(l_vals)
    layer_effs = np.array([np.sum(eff_layers[l_vals == l]) for l in unique_layers], dtype=np.float64)
    n_shallow_layers = int(np.sum(unique_layers < shallow_cut))

    rng = np.random.default_rng(seed)
    exceed = 0
    if tot > 1e-18 and len(unique_layers) > 0 and n_shallow_layers > 0:
        for _ in range(n_perm):
            idx = rng.choice(len(unique_layers), size=n_shallow_layers, replace=False)
            sh = float(np.sum(layer_effs[idx]) / tot)
            if sh >= obs_share:
                exceed += 1
    p_val = (exceed + 1) / (n_perm + 1)
    return {
        "observed_share": obs_share,
        "expected_share": exp_share,
        "shallow_cut": shallow_cut,
        "n_unique_layers": int(len(unique_layers)),
        "p_value": float(p_val),
    }


def h3_reproducibility(sig_sets_by_seed: dict[int, set[int]], n_loci: int, n_perm: int = 1000, seed: int = 42) -> dict:
    """Compute mean pairwise Jaccard overlap across seeds vs random-set null."""
    seeds = sorted(sig_sets_by_seed.keys())
    if len(seeds) < 2:
        return {"mean_jaccard": 0.0, "null_jaccard": 0.0, "p_value": 1.0}
    obs_j = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            s1, s2 = sig_sets_by_seed[seeds[i]], sig_sets_by_seed[seeds[j]]
            u = len(s1 | s2)
            obs_j.append(len(s1 & s2) / u if u > 0 else 0.0)
    mean_obs = float(np.mean(obs_j))

    rng = np.random.default_rng(seed)
    null_j = []
    sizes = [len(sig_sets_by_seed[s]) for s in seeds]
    for _ in range(n_perm):
        rand_sets = [set(rng.choice(n_loci, size=min(sz, n_loci), replace=False).tolist()) for sz in sizes]
        pj = []
        for i in range(len(rand_sets)):
            for j in range(i + 1, len(rand_sets)):
                u = len(rand_sets[i] | rand_sets[j])
                pj.append(len(rand_sets[i] & rand_sets[j]) / u if u > 0 else 0.0)
        null_j.append(float(np.mean(pj)))
    p_val = (sum(1 for v in null_j if v >= mean_obs) + 1) / (n_perm + 1)
    return {"mean_jaccard": mean_obs, "null_jaccard": float(np.mean(null_j)), "p_value": float(p_val)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run recombinant QTL scans on results/mosaics.parquet")
    ap.add_argument("--input", default="results/mosaics.parquet")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--num-layers", type=int, default=24)
    ap.add_argument("--num-heads", type=int, default=14)
    ap.add_argument("--num-kv-heads", type=int, default=2)
    ap.add_argument("--model-type", default="qwen2")
    ap.add_argument("--phenotypes", default="reward,lm_loss,kl", help="Comma-separated phenotype columns to scan")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.input)

    phenotypes = [p.strip() for p in args.phenotypes.split(",") if p.strip()]
    if "kl" in phenotypes and "kl" not in df.columns and "kl_to_pa" in df.columns:
        phenotypes = ["kl_to_pa" if p == "kl" else p for p in phenotypes]
    phenotypes = [p for p in phenotypes if p in df.columns]

    qtl_rows = []
    epi_rows = []
    summary = {"scans": [], "h3_reproducibility": {}}

    for (cross, gran), cg_df in df.groupby(["cross", "granularity"]):
        layers = locus_layer_map(gran, args.num_layers, args.num_heads, num_kv_heads=args.num_kv_heads, model_type=args.model_type)
        for pheno in phenotypes:
            sig_by_seed: dict[int, set[int]] = {}
            for seed_val, sub in cg_df.groupby("seed"):
                X = unpack_genotypes(sub)
                assert len(layers) == X.shape[1], (
                    f"Locus count mismatch for {cross} {gran}: len(layers)={len(layers)} != X.shape[1]={X.shape[1]} "
                    f"(check --num-layers={args.num_layers}, --num-heads={args.num_heads}, --num-kv-heads={args.num_kv_heads}, --model-type={args.model_type})"
                )
                y = sub[pheno].to_numpy(dtype=np.float64)
                fb = X.mean(axis=1)
                lods = single_locus_lods(X, y, fb)
                thresh = permutation_threshold(X, y, fb, n_perm=args.n_perm, seed=args.seed + int(seed_val))

                # 5-fold CV R2 for Ridge
                kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
                cv_scores = []
                for train_idx, test_idx in kf.split(X):
                    X_train, X_test = X[train_idx], X[test_idx]
                    y_train, y_test = y[train_idx], y[test_idx]
                    
                    # Fit RidgeCV on training fold
                    ridge_cv = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X_train, y_train)
                    score = ridge_cv.score(X_test, y_test)
                    cv_scores.append(score)
                
                r2_add = float(np.mean(cv_scores)) if cv_scores else 0.0

                # Full fit for effects and SE/sign info
                ridge_full = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X, y)
                effects = ridge_full.coef_
                
                # Compute OLS/Ridge SE or sign: Using standard errors from OLS on full data as proxy for significance direction/magnitude context
                # Note: Ridge doesn't have simple closed-form SEs like OLS. We compute OLS coefficients and their SEs to provide 'effect' context if needed, 
                # but the prompt asks to keep ridge.coef_ as 'effect'. It also asks to "compute OLS/Ridge SE or sign".
                # Let's compute OLS SEs for reference/significance of individual effects in a simple linear model context.
                n = len(y)
                p = X.shape[1]
                if n > p + 1:
                    X_ols = np.column_stack([np.ones(n), X])
                    b_ols, *_ = np.linalg.lstsq(X_ols, y, rcond=None)
                    resid = y - X_ols @ b_ols
                    rss_ols = float(np.dot(resid, resid))
                    sigma2 = rss_ols / (n - p - 1) if n > p + 1 else 0.0
                    try:
                        cov_mat = sigma2 * np.linalg.inv(X_ols.T @ X_ols)
                        se_ols = np.sqrt(np.diag(cov_mat))[1:] # Exclude intercept
                    except np.linalg.LinAlgError:
                        se_ols = np.zeros(p)
                else:
                    se_ols = np.zeros(p)

                ds_res = depth_share_test(effects, layers, args.num_layers, n_perm=args.n_perm, seed=args.seed)
                top_k = X.shape[1] if X.shape[1] <= 30 else min(20, X.shape[1])
                top_idx = np.argsort(lods)[-top_k:]
                epi = epistasis_scan(X, y, fb, top_idx, n_perm=min(200, args.n_perm), seed=args.seed)

                for i, j, e_lod in epi["pairs"]:
                    li, lj = layers[i], layers[j]
                    ldist = abs(li - lj) if (li is not None and lj is not None) else None
                    epi_rows.append(
                        {
                            "cross": cross,
                            "granularity": gran,
                            "seed": int(seed_val),
                            "phenotype": pheno,
                            "locus_i": int(i),
                            "locus_j": int(j),
                            "layer_i": li,
                            "layer_j": lj,
                            "layer_dist": ldist,
                            "lod": float(e_lod),
                            "threshold_95": float(epi["threshold_95"]),
                        }
                    )

                sig_set = set()
                for loc_idx in range(X.shape[1]):
                    sig = bool(lods[loc_idx] > thresh)
                    if sig:
                        sig_set.add(loc_idx)
                    qtl_rows.append(
                        {
                            "cross": cross,
                            "granularity": gran,
                            "seed": int(seed_val),
                            "phenotype": pheno,
                            "locus": loc_idx,
                            "layer": layers[loc_idx],
                            "lod": float(lods[loc_idx]),
                            "effect": float(effects[loc_idx]),
                            "se": float(se_ols[loc_idx]),
                            "threshold": thresh,
                            "significant": sig,
                        }
                    )
                sig_by_seed[int(seed_val)] = sig_set
                summary["scans"].append(
                    {
                        "cross": cross,
                        "granularity": gran,
                        "seed": int(seed_val),
                        "phenotype": pheno,
                        "threshold_95": thresh,
                        "n_significant": len(sig_set),
                        "ridge_r2": r2_add,
                        "depth_share": ds_res,
                        "epistasis": epi if int(seed_val) == 0 else {"threshold_95": epi["threshold_95"]},
                    }
                )
            h3 = h3_reproducibility(sig_by_seed, len(layers), n_perm=args.n_perm, seed=args.seed)
            summary["h3_reproducibility"][f"{cross}|{gran}|{pheno}"] = h3

    pd.DataFrame(qtl_rows).to_parquet(out_dir / "qtl.parquet", index=False)
    if epi_rows:
        pd.DataFrame(epi_rows).to_parquet(out_dir / "epistasis_pairs.parquet", index=False)
    (out_dir / "qtl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(qtl_rows)} QTL rows to {out_dir / 'qtl.parquet'}")


if __name__ == "__main__":
    main()
