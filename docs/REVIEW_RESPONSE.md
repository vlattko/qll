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
| Uniform null for weight overlap | Added tensor-stratified null (`*_strat_null`, `*_fe_strat_*`) | Done (see caveat 4) |
| KL completion mask ignored `\n\n` stop | `metrics/kl.py` now stops at first EOS or `\n\n` | Done; **P3 metrics being recomputed** |
| Probe baselines | `metrics/probe_val.py`: raw-input baseline, layer-0 probe, balanced accuracy, AUROC, grouped CV | Done, rerun |

## 2. Corrected numbers

**Cross-validated R² replaces in-sample R².** Examples (A0xA2 G-block): reward CV R² = 0.033 / 0.656 / 0.227 for seeds 0 / 1 / 2 (previously reported in-sample 0.18 / 0.79 / 0.45). Crossover RIL (G-layer, seed 0): reward CV R² = **0.308** (i2d: 0.082), not 0.265 → 0.376. The reward QTL signal is seed-dependent and weak out of sample; `lm_loss` and `kl` remain well predicted (CV R² ≈ 0.77–0.99).

**KL regression with external validation** (`extra_approaches.json`): M0 (KL alone) in-sample R² = 0.892, leave-one-arm-out 0.816, leave-one-seed-out 0.885. Adding weight-fraction-changed (M1) gives 0.911 in-sample / 0.826 LOAO. Adding early CKA (M2) raises LOAO to 0.876. **The earlier statement that early-layer metrics add nothing is not supported once M1 is specified correctly** (M2 ΔR² = 0.039, F p = 2.4e-6). Early M_eff adds nothing (p = 0.87).

**Probe controls** (`probe_val.json`): the raw numeric-input baseline (nums + target features) reaches accuracy 0.723, balanced accuracy 0.671, AUROC 0.761. Retrained hidden-state probes reach at best balanced accuracy 0.733 / AUROC 0.821 (layer 15) and fall to 0.630 / 0.740 at layer 24. The "internal solvability survives RL" claim is therefore **only weakly supported**: the deep-layer probe barely exceeds an arithmetic-shortcut baseline. Layer-0 probe is at chance (balanced accuracy 0.500).

**KL mask recheck** (`kl_recheck.json`, 64 prompts): A1 0.219, A2 0.065, A3 0.236, A4 0.077. The ordering matches the earlier metric but magnitudes are much smaller than the values in `metrics.parquet` (A1 ≈ 1.45, A3 ≈ 2.2). Every KL-based result (H2 regression, KL QTLs) is provisional until P3 is recomputed with the fixed mask (in progress).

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
2. **L2/L3 MLP subdivision** (`mosaic/mlp_subdivide.py`): 48 loci were produced (gate/up/down chunks inherited independently), not the 16 intended neuron-aligned chunks. Gate/up/down chunks of the same neurons are separated, which is functionally questionable. Treat the results (e.g. loci 17, 43, 44 correlating with lm_loss/KL; reward effects |r| ≤ 0.2) as exploratory until neuron-aligned chunking is implemented.
3. **Linkage drag vs pleiotropy** is not distinguishable from co-localization; the transplantation results favour reward and forgetting being carried by different modules.
4. The stratified weight-overlap null returned 0.0256 for every layer band, identical to the uniform null; it is probably not stratifying correctly and should be reviewed before being cited.
5. Everything is a single base model (Qwen2.5-0.5B) and a single synthetic task. Generalisation is not demonstrated.

## 5. Remaining work

Recompute P3 with the fixed KL mask and rerun the KL regression and KL QTLs; neuron-aligned MLP subdivision; confidence intervals for transplantation (more eval prompts, multiple seeds for A1xA3); comparison with KL-regularized GRPO and task arithmetic; second model family; fix or drop the stratified null.
