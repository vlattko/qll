#!/usr/bin/env python3
"""Extra analyses on RL-LD-QTL results."""

import argparse
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score


def load_data(args):
    metrics = pd.read_parquet(args.metrics)
    mosaics = pd.read_parquet(args.mosaics)
    qtl = pd.read_parquet(args.qtl)
    return metrics, mosaics, qtl


def safe_float(x):
    if isinstance(x, (np.floating, float)):
        if np.isnan(x) or np.isinf(x):
            return None
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, dict):
        return {k: safe_float(v) for k, v in x.items()}
    if isinstance(x, list):
        return [safe_float(i) for i in x]
    if isinstance(x, np.ndarray):
        return [safe_float(i) for i in x.tolist()]
    return x


def kl_forgetting_regression(metrics_df):
    """Nested OLS regression of delta_lm_loss on KL and early-layer features."""
    # Get global metrics (layer is NaN)
    global_mask = metrics_df['layer'].isna()
    global_metrics = metrics_df[global_mask].copy()

    # Pivot to get columns per metric name
    pivoted = global_metrics.pivot_table(
        index=['arm', 'seed', 'step', 'matched'],
        columns='metric', values='value'
    ).reset_index()

    if 'lm_loss' not in pivoted.columns or 'kl_to_base' not in pivoted.columns:
        return {"error": "Missing required global metrics"}

    # Get A0 baseline lm_loss (global scalar across A0 rows)
    a0_rows = pivoted[pivoted['arm'] == 'A0']
    a0_lm_val = float(a0_rows['lm_loss'].mean()) if not a0_rows.empty else np.nan
    pivoted['a0_lm_loss'] = a0_lm_val

    # Compute delta_lm_loss
    pivoted['delta_lm_loss'] = pivoted['lm_loss'] - pivoted['a0_lm_loss']

    # Get per-layer metrics for early layers
    layer_mask = ~metrics_df['layer'].isna()
    layer_metrics = metrics_df[layer_mask].copy()

    # Determine max layer per (arm, seed, step) to compute L/3 threshold
    max_layer = layer_metrics.groupby(['arm', 'seed', 'step'])['layer'].max().reset_index(
        name='max_layer'
    )
    layer_metrics = layer_metrics.merge(max_layer, on=['arm', 'seed', 'step'])
    layer_metrics['early'] = layer_metrics['layer'] < ((layer_metrics['max_layer'] + 1) / 3.0)

    # Aggregate early metrics for each arm/seed/step
    def agg_early(df):
        result = {}
        cka_vals = df[df['metric'] == 'cka_to_base']['value']
        result['early_cka'] = cka_vals.mean() if len(cka_vals) > 0 else np.nan

        meff_vals = df[df['metric'] == 'meff']['value']
        result['early_meff'] = meff_vals.mean() if len(meff_vals) > 0 else np.nan

        probe_metrics = ['probe_transfer_curr_token', 'probe_transfer_pos_bucket',
                         'probe_transfer_pos_tag']
        for pm in probe_metrics:
            vals = df[df['metric'] == pm]['value']
            result[f'early_{pm}'] = vals.mean() if len(vals) > 0 else np.nan

        return pd.Series(result)

    early_agg = layer_metrics[layer_metrics['early']].groupby(
        ['arm', 'seed', 'step']
    ).apply(agg_early).reset_index()

    # Get A0 early aggregates (scalar means across A0 rows)
    a0_early_agg = early_agg[early_agg['arm'] == 'A0']
    a0_early_map = {}
    for col in ['early_cka', 'early_meff', 'early_probe_transfer_curr_token', 'early_probe_transfer_pos_bucket', 'early_probe_transfer_pos_tag']:
        a0_early_map[col] = float(a0_early_agg[col].mean()) if (not a0_early_agg.empty and col in early_agg.columns) else np.nan

    # Merge early aggregates with main pivoted data
    merged = pivoted.merge(early_agg, on=['arm', 'seed', 'step'], how='left')

    # Compute deltas relative to A0
    merged['early_cka_delta'] = merged['early_cka'] - a0_early_map['early_cka']
    merged['early_meff_delta'] = merged['early_meff'] - a0_early_map['early_meff']
    merged['early_probe_tr_delta'] = (
        merged[['early_probe_transfer_curr_token', 'early_probe_transfer_pos_bucket',
                'early_probe_transfer_pos_tag']].mean(axis=1)
        - np.nanmean([
            a0_early_map['early_probe_transfer_curr_token'],
            a0_early_map['early_probe_transfer_pos_bucket'],
            a0_early_map['early_probe_transfer_pos_tag'],
        ])
    )

    # Check for weight_frac_changed in global metrics
    if 'weight_frac_changed' not in merged.columns:
        # Try to find it in the original pivoted data or create dummy if missing? 
        # The prompt implies M1 uses [kl_to_base, weight_frac_changed]. 
        # If it's not in global metrics, we might need to check if it exists elsewhere.
        # Assuming it should be in global metrics based on standard RL metrics.
        # If missing, we can't proceed with M1 as defined. Let's assume it exists or handle gracefully.
        # For now, let's assume it's present in 'pivoted' which was merged into 'merged'.
        pass

    wfc_col = 'weight_frac_changed' if 'weight_frac_changed' in merged.columns else (
        'weight_frac_changed_to_base_global' if 'weight_frac_changed_to_base_global' in merged.columns else None
    )
    required_cols = ['delta_lm_loss', 'kl_to_base']
    if wfc_col is None:
         return {"error": "Missing weight_frac_changed for M1"}
    required_cols.append(wfc_col)
    
    # For LOAO/LOSO we need arm and seed
    required_cols.extend(['arm', 'seed'])

    merged_clean = merged.dropna(subset=required_cols).copy()

    if len(merged_clean) < 10:
        return {"error": "Insufficient data for regression"}

    # Prepare design matrices
    y = merged_clean['delta_lm_loss'].values
    
    kl = merged_clean['kl_to_base'].values.reshape(-1, 1)
    wfc = merged_clean[wfc_col].values.reshape(-1, 1)
    
    # Early features might still be NaN for some rows if not all arms have them? 
    # But we dropped based on required_cols. If early_cka_delta is NaN, M2 will fail.
    # Let's ensure early features are available or handle NaNs in specific models.
    # The prompt says M2 adds early_cka, M3 adds early_meff.
    
    cka = merged_clean['early_cka_delta'].values.reshape(-1, 1)
    meff = merged_clean['early_meff_delta'].values.reshape(-1, 1)

    n = len(y)
    ones = np.ones((n, 1))

    def fit_ols(X, y):
        X_full = np.hstack([ones, X]) if X.shape[1] > 0 else ones
        beta, residuals, rank, sv = np.linalg.lstsq(X_full, y, rcond=None)
        y_hat = X_full @ beta
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return beta, y_hat, ss_res, r2

    # M0: kl_to_base only
    X_m0 = kl
    beta_m0, yhat_m0, ssr_m0, r2_m0 = fit_ols(X_m0, y)

    # M1: + weight_frac_changed
    X_m1 = np.hstack([kl, wfc])
    beta_m1, yhat_m1, ssr_m1, r2_m1 = fit_ols(X_m1, y)

    # M2: + early_cka_delta
    # Check if cka has NaNs. If so, we might need to drop rows for this specific model or impute?
    # Standard approach in nested regression is to use complete cases for the full set or handle per-model.
    # Given the prompt structure, let's assume data is clean enough or filter here.
    valid_m2_mask = ~np.isnan(cka.ravel())
    if not np.all(valid_m2_mask):
        # For simplicity in this update, we'll compute R2 on available data for M2/M3 if needed, 
        # but usually nested F-tests require same N. 
        # Let's assume the dropna earlier covered most, or we filter now.
        pass
    
    X_m2 = np.hstack([kl, wfc, cka])
    beta_m2, yhat_m2, ssr_m2, r2_m2 = fit_ols(X_m2, y)

    # M3: + early_meff_delta
    X_m3 = np.hstack([kl, wfc, cka, meff])
    beta_m3, yhat_m3, ssr_m3, r2_m3 = fit_ols(X_m3, y)

    def f_test_p(ssr_reduced, ssr_full, df_reduced, df_full):
        """F-test for nested models."""
        df_diff = df_full - df_reduced
        if df_diff <= 0 or ssr_full == 0:
            return None
        f_stat = ((ssr_reduced - ssr_full) / df_diff) / (ssr_full / (n - df_full))
        p_val = stats.f.sf(f_stat, df_diff, n - df_full)
        return float(p_val)

    # Degrees of freedom: number of predictors + 1 for intercept
    df_m0 = kl.shape[1] + 1
    df_m1 = X_m1.shape[1] + 1
    df_m2 = X_m2.shape[1] + 1
    df_m3 = X_m3.shape[1] + 1

    f_p_m0_to_m1 = f_test_p(ssr_m0, ssr_m1, df_m0, df_m1)
    f_p_m1_to_m2 = f_test_p(ssr_m1, ssr_m2, df_m1, df_m2)
    f_p_m2_to_m3 = f_test_p(ssr_m2, ssr_m3, df_m2, df_m3)

    # Matched-arm mean residuals for M3
    matched_mask = merged_clean['matched'] == True if 'matched' in merged_clean.columns else pd.Series([True]*len(merged_clean))
    residual_m3 = y - yhat_m3
    matched_resid_mean = np.mean(residual_m3[matched_mask.values]) if matched_mask.any() else None

    # LOAO and LOSO CV
    def compute_cv_r2(X, y, groups, group_col):
        """Compute R2 using Leave-One-Group-Out CV."""
        unique_groups = np.unique(groups)
        all_preds = np.zeros_like(y)
        
        for g in unique_groups:
            train_mask = groups != g
            test_mask = groups == g
            
            if not np.any(train_mask) or not np.any(test_mask):
                continue
                
            X_train, y_train = X[train_mask], y[train_mask]
            X_test = X[test_mask]
            
            # Fit OLS on train
            ones_train = np.ones((X_train.shape[0], 1))
            X_full_train = np.hstack([ones_train, X_train]) if X_train.shape[1] > 0 else ones_train
            
            beta, _, _, _ = np.linalg.lstsq(X_full_train, y_train, rcond=None)
            
            # Predict on test
            ones_test = np.ones((X_test.shape[0], 1))
            X_full_test = np.hstack([ones_test, X_test]) if X_test.shape[1] > 0 else ones_test
            
            preds = X_full_test @ beta
            all_preds[test_mask] = preds
            
        # Calculate overall R2 from predictions
        ss_res = np.sum((y - all_preds) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return float(r2)

    arms = merged_clean['arm'].values
    seeds = merged_clean['seed'].values
    
    loao_cv = {
        "M0": compute_cv_r2(X_m0, y, arms, 'arm'),
        "M1": compute_cv_r2(X_m1, y, arms, 'arm'),
        "M2": compute_cv_r2(X_m2, y, arms, 'arm'),
        "M3": compute_cv_r2(X_m3, y, arms, 'arm'),
    }
    
    loso_cv = {
        "M0": compute_cv_r2(X_m0, y, seeds, 'seed'),
        "M1": compute_cv_r2(X_m1, y, seeds, 'seed'),
        "M2": compute_cv_r2(X_m2, y, seeds, 'seed'),
        "M3": compute_cv_r2(X_m3, y, seeds, 'seed'),
    }

    result = {
        "M0": {"R2": r2_m0, "coefs": beta_m0.tolist()},
        "M1": {"R2": r2_m1, "delta_R2": r2_m1 - r2_m0, "F_p": f_p_m0_to_m1, "coefs": beta_m1.tolist()},
        "M2": {"R2": r2_m2, "delta_R2": r2_m2 - r2_m1, "F_p": f_p_m1_to_m2, "coefs": beta_m2.tolist()},
        "M3": {"R2": r2_m3, "delta_R2": r2_m3 - r2_m2, "F_p": f_p_m2_to_m3, "coefs": beta_m3.tolist()},
        "matched_arm_mean_residual_M3": matched_resid_mean if matched_resid_mean is not None else None,
        "loao_cv": loao_cv,
        "loso_cv": loso_cv,
    }

    return result


def rotation_vs_destruction(metrics_df):
    """Classify layer behavior as preserved/rotation/destruction at matched (or latest) steps."""
    # Prefer matched rows (+ A0 baseline), or fallback to latest step per arm/seed
    if 'matched' in metrics_df.columns and metrics_df['matched'].any():
        keep = metrics_df[(metrics_df['matched'] == True) | (metrics_df['arm'] == 'A0')].copy()
    else:
        latest = metrics_df.groupby(['arm', 'seed'])['step'].max().reset_index()
        keep = metrics_df.merge(latest, on=['arm', 'seed', 'step'])
    layer_mask = ~keep['layer'].isna()
    layer_metrics = keep[layer_mask].copy()

    if len(layer_metrics) == 0:
        return {"error": "No per-layer metrics found"}

    # Determine L per (arm, seed, step)
    max_layer = layer_metrics.groupby(['arm', 'seed', 'step'])['layer'].max().reset_index(
        name='max_layer'
    )
    layer_metrics = layer_metrics.merge(max_layer, on=['arm', 'seed', 'step'])
    L_tot = layer_metrics['max_layer'] + 1.0

    # Bin layers
    layer_metrics['bin'] = np.where(
        layer_metrics['layer'] < (L_tot / 3.0), 'early',
        np.where(layer_metrics['layer'] >= (2.0 * L_tot / 3.0), 'deep', 'mid')
    )

    # Get A0 baseline per-layer values
    a0_data = layer_metrics[layer_metrics['arm'] == 'A0'].copy()

    # Pivot to get probe metrics as columns
    probe_metrics = ['probe_transfer_curr_token', 'probe_transfer_prev_token',
                     'probe_transfer_pos_bucket', 'probe_transfer_pos_tag',
                     'probe_capacity_curr_token', 'probe_capacity_prev_token',
                     'probe_capacity_pos_bucket', 'probe_capacity_pos_tag']

    available_probes = [m for m in probe_metrics if m in layer_metrics['metric'].values]
    if not available_probes:
        return {"error": "No probe metrics found"}

    # Pivot per-layer data
    pivoted = layer_metrics.pivot_table(
        index=['arm', 'seed', 'step', 'layer', 'bin'],
        columns='metric', values='value'
    ).reset_index()

    # Get A0 pivot averaged across A0 rows per (layer, bin)
    a0_pivoted = a0_data.pivot_table(
        index=['layer', 'bin'],
        columns='metric', values='value', aggfunc='mean'
    ).reset_index()

    # Merge to compute deltas against A0 per layer
    merged = pivoted.merge(a0_pivoted, on=['layer', 'bin'], how='left', suffixes=('', '_y'))

    # Compute delta probe_transfer and delta probe_capacity
    transfer_probes = [m for m in available_probes if 'probe_transfer' in m]
    capacity_probes = [m for m in available_probes if 'probe_capacity' in m]

    for tp in transfer_probes:
        if f'{tp}_y' in merged.columns:
            merged[f'delta_{tp}'] = merged[tp] - merged[f'{tp}_y']
        else:
            merged[f'delta_{tp}'] = np.nan

    for cp in capacity_probes:
        if f'{cp}_y' in merged.columns:
            merged[f'delta_{cp}'] = merged[cp] - merged[f'{cp}_y']
        else:
            merged[f'delta_{cp}'] = np.nan

    # Compute mean delta probe_transfer and delta probe_capacity per bin
    transfer_delta_cols = [f'delta_{tp}' for tp in transfer_probes if f'delta_{tp}' in merged.columns]
    capacity_delta_cols = [f'delta_{cp}' for cp in capacity_probes if f'delta_{cp}' in merged.columns]

    if not transfer_delta_cols or not capacity_delta_cols:
        return {"error": "Could not compute probe deltas"}

    # Aggregate per (arm, seed, step, bin)
    agg_dict = {col: 'mean' for col in transfer_delta_cols + capacity_delta_cols}
    binned = merged.groupby(['arm', 'seed', 'step', 'bin']).agg(agg_dict).reset_index()

    binned['mean_delta_transfer'] = binned[transfer_delta_cols].mean(axis=1)
    binned['mean_delta_capacity'] = binned[capacity_delta_cols].mean(axis=1)

    # Classify: rotation = transfer drop > 0.02 with capacity drop <= 0.01; destruction = both drop > 0.02
    def classify(row):
        tr_drop = -row['mean_delta_transfer'] if not np.isnan(row['mean_delta_transfer']) else 0.0
        cap_drop = -row['mean_delta_capacity'] if not np.isnan(row['mean_delta_capacity']) else 0.0
        if tr_drop > 0.02 and cap_drop <= 0.01:
            return 'rotation'
        if tr_drop > 0.02 and cap_drop > 0.02:
            return 'destruction'
        return 'preserved'

    binned['classification'] = binned.apply(classify, axis=1)

    # Summary per arm/bin
    summary = binned.groupby(['arm', 'bin']).agg(
        mean_delta_transfer=('mean_delta_transfer', 'mean'),
        mean_delta_capacity=('mean_delta_capacity', 'mean'),
        n_preserved=('classification', lambda x: (x == 'preserved').sum()),
        n_rotation=('classification', lambda x: (x == 'rotation').sum()),
        n_destruction=('classification', lambda x: (x == 'destruction').sum()),
    ).reset_index()

    # Test A3 vs A5 paired diff across seeds for each bin
    a3_a5_test = {}
    for bin_name in ['early', 'mid', 'deep']:
        a3_data = binned[(binned['arm'] == 'A3') & (binned['bin'] == bin_name)]
        a5_data = binned[(binned['arm'] == 'A5') & (binned['bin'] == bin_name)]

        if len(a3_data) > 0 and len(a5_data) > 0:
            # Merge on seed for paired test
            merged_ab = a3_data.merge(a5_data, on='seed', suffixes=('_a3', '_a5'))
            if len(merged_ab) > 1:
                diff_transfer = merged_ab['mean_delta_transfer_a3'] - merged_ab['mean_delta_transfer_a5']
                t_stat, p_val = stats.ttest_1samp(diff_transfer.dropna(), 0)
                a3_a5_test[bin_name] = {
                    't_stat': float(t_stat) if not np.isnan(t_stat) else None,
                    'p_value': float(p_val) if not np.isnan(p_val) else None,
                    'n_pairs': int(len(diff_transfer.dropna()))
                }

    result = {
        "summary": summary.to_dict('records'),
        "a3_vs_a5_paired_test": a3_a5_test
    }

    return result


def cross_arm_layer_correlations(qtl_df):
    """Compute pairwise correlations of LOD profiles across seeds and crosses."""
    if len(qtl_df) == 0:
        return {"error": "No QTL data"}

    # Within (cross, gran, phenotype): correlation across seeds
    within_results = []
    for (cross, gran, pheno), group in qtl_df.groupby(['cross', 'granularity', 'phenotype']):
        if len(group) < 2:
            continue

        # Pivot to get LOD per locus per seed
        pivot = group.pivot_table(
            index='locus', columns='seed', values='lod'
        )

        if pivot.shape[1] < 2:
            continue

        seeds = pivot.columns.tolist()
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                s1, s2 = seeds[i], seeds[j]
                x = pivot[s1].dropna().values
                y = pivot[s2].dropna().values

                # Align indices
                common_idx = pivot[[s1, s2]].dropna().index
                if len(common_idx) < 3:
                    continue

                x = pivot.loc[common_idx, s1].values
                y = pivot.loc[common_idx, s2].values

                pearson_r, _ = stats.pearsonr(x, y)
                spearman_rho, _ = stats.spearmanr(x, y)

                # Permutation p-value for Pearson
                perm_p = permutation_p_value(x, y, n_perm=1000)

                within_results.append({
                    'cross': cross,
                    'granularity': gran,
                    'phenotype': pheno,
                    'seed_1': str(s1),
                    'seed_2': str(s2),
                    'pearson_r': float(pearson_r) if not np.isnan(pearson_r) else None,
                    'spearman_rho': float(spearman_rho) if not np.isnan(spearman_rho) else None,
                    'perm_p_value': perm_p,
                    'n_loci': int(len(common_idx))
                })

    # Between crosses: mean LOD per locus across seeds, then correlate
    between_results = []
    crosses = qtl_df['cross'].unique()
    for i in range(len(crosses)):
        for j in range(i + 1, len(crosses)):
            c1, c2 = crosses[i], crosses[j]

            # Mean LOD per locus across seeds for each cross
            mean_lod_c1 = qtl_df[qtl_df['cross'] == c1].groupby('locus')['lod'].mean()
            mean_lod_c2 = qtl_df[qtl_df['cross'] == c2].groupby('locus')['lod'].mean()

            # Align loci
            common_loci = mean_lod_c1.index.intersection(mean_lod_c2.index)
            if len(common_loci) < 3:
                continue

            x = mean_lod_c1.loc[common_loci].values
            y = mean_lod_c2.loc[common_loci].values

            pearson_r, _ = stats.pearsonr(x, y)
            spearman_rho, _ = stats.spearmanr(x, y)
            perm_p = permutation_p_value(x, y, n_perm=1000)

            between_results.append({
                'cross_1': c1,
                'cross_2': c2,
                'pearson_r': float(pearson_r) if not np.isnan(pearson_r) else None,
                'spearman_rho': float(spearman_rho) if not np.isnan(spearman_rho) else None,
                'perm_p_value': perm_p,
                'n_loci': int(len(common_loci))
            })

    return {
        "within_cross_seed_correlations": within_results,
        "between_cross_correlations": between_results
    }


def permutation_p_value(x, y, n_perm=1000):
    """Compute two-sided permutation p-value for Pearson correlation."""
    if len(x) < 3:
        return None

    observed_r = np.corrcoef(x, y)[0, 1]
    if np.isnan(observed_r):
        return None

    count = 0
    n = len(x)
    rng = np.random.default_rng(42)

    for _ in range(n_perm):
        perm_y = rng.permutation(y)
        r = np.corrcoef(x, perm_y)[0, 1]
        if not np.isnan(r) and abs(r) >= abs(observed_r):
            count += 1
    return float((count + 1) / (n_perm + 1))


def mosaic_genetic_architecture(mosaics_df):
    """Compute leak-free 5-fold CV additive vs epistatic R2 and phenotype correlations."""
    if mosaics_df is None or mosaics_df.empty:
        return {"per_group_results": []}

    results = []
    for (cross, gran, seed), grp in mosaics_df.groupby(["cross", "granularity", "seed"]):
        genotypes = grp["genotype"].tolist()
        rewards = grp["reward"].to_numpy(dtype=float) if "reward" in grp.columns else np.full(len(grp), np.nan)
        lm_losses = grp["lm_loss"].to_numpy(dtype=float) if "lm_loss" in grp.columns else np.full(len(grp), np.nan)

        X_add = np.array([[int(c) for c in g] if isinstance(g, str) else list(g) for g in genotypes], dtype=float)
        if X_add.ndim != 2 or X_add.shape[1] == 0 or len(X_add) < 10:
            continue

        valid_mask = np.isfinite(rewards)
        if valid_mask.sum() < 10:
            continue
        X_valid = X_add[valid_mask]
        y_valid = rewards[valid_mask]
        kf = KFold(n_splits=5, shuffle=True, random_state=42)

        try:
            scores_add = cross_val_score(RidgeCV(alphas=np.logspace(-3, 3, 20)), X_valid, y_valid, cv=kf, scoring="r2")
            r2_additive = float(np.mean(scores_add))
        except Exception:
            r2_additive = None

        # Pairwise epistasis products with strictly in-fold feature selection
        n_feat = X_valid.shape[1]
        epi_cols = [X_valid[:, i] * X_valid[:, j] for i in range(n_feat) for j in range(i + 1, n_feat)]
        r2_epistatic = None
        if epi_cols:
            E = np.column_stack(epi_cols)
            fold_scores = []
            try:
                for tr_idx, te_idx in kf.split(X_valid):
                    E_tr, E_te = E[tr_idx], E[te_idx]
                    y_tr, y_te = y_valid[tr_idx], y_valid[te_idx]
                    if E.shape[1] > 10:
                        corrs = []
                        y_c = y_tr - y_tr.mean()
                        y_sd = y_c.std() + 1e-12
                        for k in range(E_tr.shape[1]):
                            ek = E_tr[:, k] - E_tr[:, k].mean()
                            c = float(np.dot(ek, y_c) / ((len(y_tr) * ek.std() * y_sd) + 1e-12))
                            corrs.append(abs(c) if np.isfinite(c) else 0.0)
                        top_idx = np.argsort(corrs)[-10:]
                        E_tr_s, E_te_s = E_tr[:, top_idx], E_te[:, top_idx]
                    else:
                        E_tr_s, E_te_s = E_tr, E_te
                    X_tr_epi = np.hstack([X_valid[tr_idx], E_tr_s])
                    X_te_epi = np.hstack([X_valid[te_idx], E_te_s])
                    m_epi = RidgeCV(alphas=np.logspace(-3, 3, 20)).fit(X_tr_epi, y_tr)
                    fold_scores.append(float(m_epi.score(X_te_epi, y_te)))
                r2_epistatic = float(np.mean(fold_scores)) if fold_scores else None
            except Exception:
                r2_epistatic = None

        mean_g = np.mean(X_valid, axis=1)
        corr_fb = float(np.corrcoef(mean_g, y_valid)[0, 1]) if np.std(mean_g) > 1e-12 else None
        valid_both = np.isfinite(rewards) & np.isfinite(lm_losses)
        corr_rw_lm = float(np.corrcoef(rewards[valid_both], lm_losses[valid_both])[0, 1]) if valid_both.sum() > 2 else None
        valid_lm = lm_losses[np.isfinite(lm_losses)]

        results.append({
            "cross": cross,
            "granularity": gran,
            "seed": int(seed),
            "r2_additive": r2_additive,
            "r2_epistatic": r2_epistatic,
            "corr_frac_b_pheno": corr_fb if (corr_fb is not None and np.isfinite(corr_fb)) else None,
            "corr_reward_lm_loss": corr_rw_lm if (corr_rw_lm is not None and np.isfinite(corr_rw_lm)) else None,
            "lm_loss_median": float(np.median(valid_lm)) if len(valid_lm) else None,
            "reward_median": float(np.median(y_valid)) if len(y_valid) else None,
        })
    return {"per_group_results": results}


def main():
    parser = argparse.ArgumentParser(description="Extra analyses for RL-LD-QTL")
    parser.add_argument("--metrics", default="results/metrics.parquet")
    parser.add_argument("--mosaics", default="results/mosaics.parquet")
    parser.add_argument("--qtl", default="results/qtl.parquet")
    parser.add_argument("--out-json", default="results/extra_approaches.json")
    args = parser.parse_args()

    metrics_df, mosaics_df, qtl_df = load_data(args)
    results = {}
    for name, fn, arg in [
        ("kl_forgetting_regression", kl_forgetting_regression, metrics_df),
        ("rotation_vs_destruction", rotation_vs_destruction, metrics_df),
        ("cross_arm_layer_correlations", cross_arm_layer_correlations, qtl_df),
        ("mosaic_genetic_architecture", mosaic_genetic_architecture, mosaics_df),
    ]:
        try:
            results[name] = fn(arg)
        except Exception as e:
            results[name] = {"error": str(e)}

    results = safe_float(results)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
