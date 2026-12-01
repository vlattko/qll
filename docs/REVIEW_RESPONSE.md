# Review Response & Causal Follow-up (branch `feat/causal-selection-and-rigor`)

This addendum responds to the external scientific review of `REPORT.md`. It supersedes any conflicting number in `REPORT.md` / `README.md`. All numbers below come from files in `results/` produced on this branch.

## 1. Statistical fixes implemented

| Review item | Fix | Status |
| :--- | :--- | :--- |
| QTL permutation ignored the `f_b` covariate | `analysis/qtl.py`: Freedman–Lane residual permutation | Done, QTL rerun |
| In-sample ridge R² | 5-fold out-of-sample CV R² (`ridge_r2` is now CV R²) | Done |
| Unsigned LOD | Signed ridge `effect` and OLS `se` saved per locus | Done |
| Epistasis feature-selection leakage | Top-10 pair selection moved inside each CV fold (`extra_approaches.py`) | Done |
| KL regression M1 mismatch / no external validation | M1 = KL + weight fraction changed; added leave-one-arm-out and leave-one-seed-out CV | Done |
| Uniform null for weight overlap | Added tensor-stratified null (`*_strat_null`, `*_fe_strat_*`) conditioned on per-tensor top-k hits (`k_a`, `k_b`) | Done, rerun |
| KL completion mask ignored `\n\n` stop | `metrics/kl.py` now stops at first EOS or `\n\n` | Done; **P3 metrics recomputed** (caveat: `mosaics.parquet` KL predates fix) |
| Probe baselines | `metrics/probe_val.py`: raw-input baseline, layer-0 probe, balanced accuracy, AUROC, grouped CV | Done, rerun |

## 2. Corrected numbers

**Cross-validated R² replaces in-sample R².** Examples (A0xA2 G-block): reward CV R² = 0.033 / 0.656 / 0.227 for seeds 0 / 1 / 2 (previously reported in-sample 0.18 / 0.79 / 0.45). Crossover RIL (G-layer, seed 0): reward CV R² = **0.308** (i2d: 0.082), not 0.265 → 0.376. The reward QTL signal is seed-dependent and weak out of sample; `lm_loss` and `kl` remain well predicted (CV R² ≈ 0.77–0.99).

**KL regression with external validation** (`extra_approaches.json`, updated with fixed-mask `metrics.parquet`): M0 (KL alone) in-sample R² = 0.8814, leave-one-arm-out (LOAO) 0.8296, leave-one-seed-out (LOSO) 0.8682. Adding weight-fraction-changed (M1) gives 0.8945 in-sample (F p = 0.0586) / 0.7790 LOAO / 0.8765 LOSO. Adding early CKA (M2) raises in-sample R² to 0.9434 (ΔR² = 0.0489, F p = 1.81e-5), LOAO to 0.8437, and LOSO to 0.8767. **The earlier statement that early-layer metrics add nothing is not supported once M1 is specified correctly**, though M2's external gain over M0 on LOAO is modest (+0.014). Early M_eff adds nothing (M3 F p = 0.829).

**Probe controls** (`probe_val.json`): the raw numeric-input baseline (nums + target features) reaches accuracy 0.723, balanced accuracy 0.671, AUROC 0.761. Retrained hidden-state probes reach at best balanced accuracy 0.733 / AUROC 0.821 (layer 15) and fall to 0.630 / 0.740 at layer 24. The "internal solvability survives RL" claim is therefore **only weakly supported**: the deep-layer probe barely exceeds an arithmetic-shortcut baseline. Layer-0 probe is at chance (balanced accuracy 0.500).

**KL mask recheck & P3 recomputation**: `kl_recheck.json` (64 prompts) gave A1 0.219, A2 0.065, A3 0.236, A4 0.077. P3 metrics have now been recomputed with the fixed `\n\n` + EOS mask and merged into `results/metrics.parquet` (15,708 rows) and `results/metrics_qwen15.parquet` (`A0_15B`: reward 0.2809, lm_loss 2.2159; `A2_15B`: reward 0.4945, lm_loss 2.2167). Note that `results/mosaics.parquet` (generated 2026-11-30T16:59) predates the `metrics/kl.py` fix (2026-11-30T21:53), so full-cross mosaic `kl` values in `mosaics.parquet` used the old mask, whereas `metrics.parquet` and `mosaics_l2l3_aligned.parquet` use the fixed mask.

## 3. New causal experiment: reciprocal transplantation (`mosaic/reciprocal_transplant.py`)

Evaluated on untouched prompts 128–511 (n = 384). `rescue` = RL child with the listed loci reverted to the parent; `transfer` = parent with only those loci taken from the child.

**A0xA2, loci 6 + 8 (layer 2 and layer 3 MLPs), three seeds** (parent A: acc 0.078, lm_loss 2.4863):

| Seed | Child acc / lm_loss | Rescue acc / lm_loss | Transfer acc / lm_loss |
| :--- | :--- | :--- | :--- |
| 0 | 0.253 / 2.4881 | 0.273 / 2.4873 | 0.096 / 2.4868 |
| 1 | 0.297 / 2.4876 | 0.284 / 2.4868 | 0.102 / 2.4869 |
| 2 | 0.281 / 2.4880 | 0.287 / 2.4870 | 0.102 / 2.4871 |

Reverting the L2/L3 MLPs removes roughly 45–60% of the pretraining-loss increase (Δ lm_loss 0.0018 → 0.0010, 0.0013 → 0.0005, 0.0017 → 0.0007) with **no loss of task accuracy**. Transplanting them alone gives almost no task gain. So in pure GRPO these modules carry part of the forgetting but not the reward, which **does not support linkage drag between reward and forgetting at this locus**; the earlier reward co-localization (seed 1 only) was not causal.

**A1xA3_final, locus 44 (layer 21 MLP), seed 0** (parent A: acc 0.287, lm_loss 2.4988): child 0.370 / 2.5028; rescue 0.367 / 2.4997; transfer 0.287 / 2.5012. Reverting this one module removes about 78% of the lm_loss increase while keeping essentially all of the accuracy gain; transplanting it alone reproduces about 60% of the loss increase with no accuracy gain. This is the cleanest decoupling result so far: **a single MLP carries most of the forgetting but none of the reward**.

Caveats: lm_loss differences are about 1e-3 on a single probe set with no confidence intervals; one seed for A1xA3; rescue/transfer used loci chosen from the same mosaics that identified them (selection on a different prompt range, but the same models). Pareto-best mosaics did not beat the child on accuracy (0.21–0.27).

## 4. Other findings and caveats

1. **Crossover RIL** inflates the QTL count through marker correlation (adjacent correlation about 0.7 at r = 0.15). It supports "contiguous blocks matter", not "better resolution".
2. **L2/L3 MLP subdivision** (`mosaic/mlp_subdivide.py`, `results/mosaics_l2l3_aligned.parquet`, n = 128 in `A0` background): updated to **16 neuron-aligned chunks** (8 chunks/layer, where `gate_proj`, `up_proj`, and `down_proj` share one locus per intermediate-neuron block). Five-fold Ridge CV R² is **0.9217** (`kl`), **0.5991** (`lm_loss`), and **0.1942** (`reward`). The effect concentrates in specific blocks rather than uniformly across all 4,864 neurons: **L2 chunk 1** (`[608:1216]`) has `r = +0.7950` (`kl`), `+0.6255` (`lm_loss`), and `-0.4926` (`reward`); **L3 chunks 3 and 4** (loci 11 and 12) have `r = +0.5237` / `+0.4267` (`lm_loss`) and `+0.3954` / `+0.4094` (`kl`).
3. **Linkage drag vs pleiotropy** is not distinguishable from co-localization; the transplantation results favour reward and forgetting being carried by different modules.
4. **Stratified weight-overlap null** (`analysis/weight_overlap.py`, `results/weight_overlap.json`): fixed `compute_stratified_expected_jaccard` to use slice-relative offsets and actual per-tensor top-k hit counts (`k_a`, `k_b`). Across `early`/`mid`/`deep` bands, the top-5% stratified null is `0.0259–0.0270` (`fe_strat_top0.05 = 10.08×–23.08×`), and the top-10% stratified null is `0.0533–0.0693` (`fe_strat_top0.1 = 9.67×–13.82×` for `A1, A3, A4, A5`; `A2` top-10% is `0.0000` because its sparse updates are <10% nonzero).
5. Everything is a single base model (Qwen2.5-0.5B, plus two `Qwen2.5-1.5B` checkpoints in `metrics_qwen15.parquet`) and a single synthetic task. Generalisation is not demonstrated.

## 5. Remaining work

Recompute `mosaics.parquet` KL under the fixed mask if KL-QTLs on the full crosses are needed; confidence intervals for transplantation (more eval prompts, multiple seeds for A1xA3); comparison with KL-regularized GRPO and task arithmetic; second model family.
