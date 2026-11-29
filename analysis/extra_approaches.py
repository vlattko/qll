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

    # Drop rows with NaN in key columns
    required_cols = ['delta_lm_loss', 'kl_to_base', 'early_cka_delta',
                     'early_meff_delta', 'early_probe_tr_delta']
    merged_clean = merged.dropna(subset=required_cols).copy()

    if len(merged_clean) < 10:
        return {"error": "Insufficient data for regression"}

    # Prepare design matrices
    y = merged_clean['delta_lm_loss'].values
    kl = merged_clean['kl_to_base'].values.reshape(-1, 1)
    cka = merged_clean['early_cka_delta'].values.reshape(-1, 1)
    meff = merged_clean['early_meff_delta'].values.reshape(-1, 1)
    probe = merged_clean['early_probe_tr_delta'].values.reshape(-1, 1)

    # Add intercept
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

    # M1: + early_cka_delta
    X_m1 = np.hstack([kl, cka])
    beta_m1, yhat_m1, ssr_m1, r2_m1 = fit_ols(X_m1, y)

    # M2: + early_meff_delta
    X_m2 = np.hstack([kl, cka, meff])
    beta_m2, yhat_m2, ssr_m2, r2_m2 = fit_ols(X_m2, y)

    # M3: + early_probe_tr_delta
    X_m3 = np.hstack([kl, cka, meff, probe])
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

    result = {
        "M0": {"R2": r2_m0, "coefs": beta_m0.tolist()},
        "M1": {"R2": r2_m1, "delta_R2": r2_m1 - r2_m0, "F_p": f_p_m0_to_m1, "coefs": beta_m1.tolist()},
        "M2": {"R2": r2_m2, "delta_R2": r2_m2 - r2_m1, "F_p": f_p_m1_to_m2, "coefs": beta_m2.tolist()},
        "M3": {"R2": r2_m3, "delta_R2": r2_m3 - r2_m2, "F_p": f_p_m2_to_m3, "coefs": beta_m3.tolist()},
        "matched_arm_mean_residual_M3": matched_resid_mean if matched_resid_mean is not None else None,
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
        perm_r = np.corrcoef(x, perm_y)[0, 1]
        if abs(perm_r) >= abs(observed_r):
            count += 1

    return float((count + 1) / (n_perm + 1))


def mosaic_genetic_architecture(mosaics_df):
    """Ridge CV comparison of additive vs epistatic models."""
    if len(mosaics_df) == 0:
        return {"error": "No mosaics data"}

    results = []

    for (cross, gran, seed), group in mosaics_df.groupby(['cross', 'granularity', 'seed']):
        if len(group) < 10:
            continue

        # Parse genotype into numeric features
        genotypes = group['genotype'].values
        rewards = group['reward'].values
        lm_losses = group['lm_loss'].values

        # Convert genotype strings to binary vectors
        X_additive = []
        for g in genotypes:
            if isinstance(g, str):
                # Assume format like "0101" or similar binary string
                vec = [int(c) if c in '01' else 0 for c in g]
            elif isinstance(g, (list, np.ndarray)):
                vec = list(g)
            else:
                vec = []
            X_additive.append(vec)

        X_additive = np.array(X_additive, dtype=float)

        if X_additive.shape[1] == 0 or len(X_additive) < 5:
            continue

        # Target: use reward as phenotype proxy (or lm_loss)
        y = rewards.copy()

        # Replace NaN/inf in y
        valid_mask = np.isfinite(y)
        if valid_mask.sum() < 5:
            continue

        X_valid = X_additive[valid_mask]
        y_valid = y[valid_mask]

        # Additive model with RidgeCV + 5-fold CV
        try:
            ridge_add = RidgeCV(alphas=np.logspace(-3, 3, 20))
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            scores_add = cross_val_score(ridge_add, X_valid, y_valid, cv=kf, scoring='r2')
            r2_additive = float(np.mean(scores_add)) if len(scores_add) > 0 else None
        except Exception:
            r2_additive = None

        # Epistatic model: additive + top-10 pairwise products
        n_features = X_valid.shape[1]
        epistasis_products = []
        for i in range(n_features):
            for j in range(i + 1, n_features):
                prod = X_valid[:, i] * X_valid[:, j]
                epistasis_products.append(prod)

        if len(epistasis_products) > 0:
            E = np.column_stack(epistasis_products)
            # Select top-10 by variance or correlation with y
            if E.shape[1] > 10:
                # Rank by absolute correlation with y
                corrs = []
                for k in range(E.shape[1]):
                    c = np.corrcoef(E[:, k], y_valid)[0, 1]
                    corrs.append(abs(c) if not np.isnan(c) else 0)
                top_indices = np.argsort(corrs)[-10:]
                E_top = E[:, top_indices]
            else:
                E_top = E

            X_epistatic = np.hstack([X_valid, E_top])

            try:
                ridge_epi = RidgeCV(alphas=np.logspace(-3, 3, 20))
                scores_epi = cross_val_score(ridge_epi, X_epistatic, y_valid, cv=kf, scoring='r2')
                r2_epistatic = float(np.mean(scores_epi)) if len(scores_epi) > 0 else None
            except Exception:
                r2_epistatic = None
        else:
            r2_epistatic = None

        # Correlations
        # frac_b: fraction of b alleles? Assume genotype encodes this somehow
        # For now, compute corr between mean genotype value and phenotype
        if X_valid.shape[1] > 0:
            mean_genotype = np.mean(X_valid, axis=1)
            corr_frac_b_pheno = float(np.corrcoef(mean_genotype, y_valid)[0, 1]) if len(y_valid) > 2 else None
        else:
            corr_frac_b_pheno = None

        # corr(reward, lm_loss)
        valid_both = np.isfinite(rewards) & np.isfinite(lm_losses)
        if valid_both.sum() > 2:
            corr_reward_lmloss = float(np.corrcoef(rewards[valid_both], lm_losses[valid_both])[0, 1])
        else:
            corr_reward_lmloss = None

        # Median/p10/p90 of lm_loss and reward
        valid_lm = lm_losses[np.isfinite(lm_losses)]
        valid_rw = rewards[np.isfinite(rewards)]

        result_entry = {
            'cross': cross,
            'granularity': gran,
            'seed': seed,
            'r2_additive': r2_additive,
            'r2_epistatic': r2_epistatic,
            'corr_frac_b_pheno': corr_frac_b_pheno if not np.isnan(corr_frac_b_pheno) else None,
            'corr_reward_lm_loss': corr_reward_lmloss if not np.isnan(corr_reward_lmloss) else None,
            'lm_loss_median': float(np.median(valid_lm)) if len(valid_lm) > 0 else None,
            'lm_loss_p10': float(np.percentile(valid_lm, 10)) if len(valid_lm) > 0 else None,
            'lm_loss_p90': float(np.percentile(valid_lm, 90)) if len(valid_lm) > 0 else None,
            'reward_median': float(np.median(valid_rw)) if len(valid_rw) > 0 else None,
            'reward_p10': float(np.percentile(valid_rw, 10)) if len(valid_rw) > 0 else None,
            'reward_p90': float(np.percentile(valid_rw, 90)) if len(valid_rw) > 0 else None,
        }

        results.append(result_entry)

    return {"per_group_results": results}


def main():
    parser = argparse.ArgumentParser(description='Extra analyses for RL-LD-QTL')
    parser.add_argument('--metrics', default='results/metrics.parquet')
    parser.add_argument('--mosaics', default='results/mosaics.parquet')
    parser.add_argument('--qtl', default='results/qtl.parquet')
    parser.add_argument('--out-json', default='results/extra_approaches.json')
    args = parser.parse_args()

    metrics_df, mosaics_df, qtl_df = load_data(args)

    results = {}

    # 1. KL forgetting regression
    try:
        results['kl_forgetting_regression'] = kl_forgetting_regression(metrics_df)
    except Exception as e:
        results['kl_forgetting_regression'] = {"error": str(e)}

    # 2. Rotation vs destruction
    try:
        results['rotation_vs_destruction'] = rotation_vs_destruction(metrics_df)
    except Exception as e:
        results['rotation_vs_destruction'] = {"error": str(e)}

    # 3. Cross-arm layer correlations
    try:
        results['cross_arm_layer_correlations'] = cross_arm_layer_correlations(qtl_df)
    except Exception as e:
        results['cross_arm_layer_correlations'] = {"error": str(e)}

    # 4. Mosaic genetic architecture
    try:
        results['mosaic_genetic_architecture'] = mosaic_genetic_architecture(mosaics_df)
    except Exception as e:
        results['mosaic_genetic_architecture'] = {"error": str(e)}

    # Convert NaN/inf to None recursively
    results = safe_float(results)

    with open(args.out_json, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Results saved to {args.out_json}")


if __name__ == '__main__':
    main()
