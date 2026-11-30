# QLM: Quantitative Genetic Mapping of RL Fine-Tuning & Linkage Drag in LLMs

> **Quantitative genetics meets mechanistic interpretability:** Treating post-trained LLM checkpoints as parental strains in a Recombinant Inbred Line (RIL) population to map where task-reward gains and pretraining forgetting reside—and whether shallow-layer degradation is driven by **linkage drag**.

[![Phase](https://img.shields.io/badge/Phase-P6%20Complete-brightgreen)](#4-verified-findings-phases-p0p6-complete)
[![Gates](https://img.shields.io/badge/Gates%20G0%20%7C%20G1%20%7C%20G2%20%7C%20G4-PASSED-brightgreen)](#4-verified-findings-phases-p0p6-complete)
[![White Paper](https://img.shields.io/badge/Manuscript-REPORT.md-blue)](REPORT.md)

---

## 1. Scientific Motivation & Linkage Drag

A recurring hypothesis in LLM post-training (e.g., debated in the Dwarkesh Patel podcast) claims that **reinforcement learning (RL) overwrites or wipes out shallow-layer representations**, especially when RL shifts strategies away from prior supervised fine-tuning (SFT).

In quantitative genetics and breeding, this phenomenon maps directly onto **linkage drag**: when selection for a beneficial allele (task reward) inadvertently pulls along unfavorable alleles (pretraining forgetting) located on the same tightly linked genomic segment (high physical linkage disequilibrium / autocorrelation).

This project tests whether shallow-layer wiping / linkage drag actually occurs—or whether RL updates target sparse, deeper, or genetically separable subnetworks—by combining **five complementary analytical lenses**:

1. **Recombinant QTL Mapping (`mosaic/`, `analysis/qtl.py`)**: Construct `4,608` weight-swapped mosaic models (`G-layer`, `G-block`, `G-head`) between parental checkpoints (`A0 x A2` and `A1 x A3`) and run single-locus + two-locus epistasis scans with Churchill–Doerge `1,000`-permutation thresholds.
2. **Representation Linkage Disequilibrium (`metrics/cka.py`, `autocorr.py`, `meff.py`)**: Measure depth-wise CKA decay ($\lambda_{\text{CKA}}$), token-position autocorrelation ($\lambda_{\text{pos}}$), and Li–Ji spectral effective rank ($M_{\text{eff}}$), plus Pythia-1B pretraining LD formation (`analysis/pretrain_ld.py`).
3. **Rotation vs. Destruction Linear Probes (`metrics/probes.py`)**: Distinguish coordinate *rotation* (frozen base `probe_transfer` drops while retrained `probe_capacity` holds) from irreversible *destruction* across `token_id`, `pos`, and `syntax_role`.
4. **KL Mediation (`metrics/kl.py`, `analysis/extra_approaches.py`)**: Test RL's Razor (*Shenfeld et al., 2026*)—whether policy KL to base predicts forgetting across all arms and whether shallow representation metrics add explanatory variance.
5. **Sparse Subnetwork Overlap (`analysis/weight_overlap.py`)**: Measure cross-seed and cross-arm cosine similarity, top-$k\%$ Jaccard overlap, and fold enrichment (*Mukherjee et al., 2025*).

---

## 2. Experimental Architecture & Treatment Arms

```mermaid
flowchart TD
    A0["A0: Base (Qwen2.5-0.5B)"] -->|"SFT Style A (forward check+steps)"| A1["A1: SFT Parent (step 50 matched)"]
    A0 -->|"Pure GRPO (lr=5e-6, kl=0.0)"| A2["A2: Pure RL (3 seeds)"]
    A1 -->|"GRPO + length penalty"| A3["A3: SFT-then-GRPO (3 seeds)"]
    A1 -->|"GRPO + KL beta=0.04"| A3KL["A3_kl04: Regularized SFT-then-RL"]
    A2 -->|"SFT on A2 verified rollouts"| A4["A4: On-Policy SFT Control"]
    A1 -->|"SFT Style B (goal-first)"| A5["A5: Non-RL Strategy-Shift Control"]

    A0 -.->|"Weight-swap cross A0 x A2"| M["Recombinant Mosaics (G-layer / G-block / G-head)"]
    A2 -.->|"Weight-swap cross A0 x A2"| M
    A1 -.->|"Weight-swap cross A1 x A3"| M
    A3 -.->|"Weight-swap cross A1 x A3"| M

    M -->|"Reward, Pile LM Loss, KL"| QTL["QTL Scans & Epistasis (1,000 Permutations)"]
    A1 & A2 & A3 & A3KL & A4 & A5 --> P3["P3 Battery (CKA, Autocorr, M_eff, Probes, KL)"]
```

### Hypotheses
| ID | Hypothesis | Falsification / Support Criterion |
| :--- | :--- | :--- |
| **H0** *(Null)* | RL updates are sparse, deeper/distributed, and do **not** wipe shallow layers | Shallow CKA, probes, $M_{\text{eff}}$, and forgetting QTL show no signal beyond controls |
| **H1** *(Linkage Drag)* | RL after SFT wipes shallow layers when strategies differ | Shallow CKA/probe transfer/$M_{\text{eff}}$ drop & forgetting QTL map to shallow loci **beyond** `A5` |
| **H2** *(KL Law)* | Forgetting tracks policy $\text{KL}(\pi_{\text{ft}} \| \pi_{\text{base}})$ regardless of depth | KL explains $\Delta\text{LM Loss}$ across arms; early-layer metrics add no significant $R^2$ |
| **H3** *(Subnetwork Reproducibility)* | RL modifies a reproducible sparse subnetwork across seeds | Cross-seed QTL sets & top-$k\%$ weight-delta Jaccard exceed permutation/random null |

---

## 3. Repository Map & Documentation

| Path | Purpose |
| :--- | :--- |
| **[`REPORT.md`](REPORT.md)** | **Full publication-grade white paper** covering Track 1, Track 2, Tests 1–3, and embedded figures (`fig1`–`fig11`) |
| [`docs/METHODS.md`](docs/METHODS.md) | Mathematical formulations (CKA, $M_{\text{eff}}$, QTL LOD, Churchill–Doerge, untied Qwen2 mosaics) & script inventory |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | Founding experimental protocol & acceptance gates |
| [`DECISIONS.md`](DECISIONS.md) | Gate evaluations, cross refinements, and engineering logs |
| [`STATUS.md`](STATUS.md) | Phase & gate execution tracker (all phases P0–P6 complete) |
| `train/` | `sft.py` (`style A/B/R`) and `grpo.py` (with `--conflict-honesty` & verified sample dumping) |
| `mosaic/` | `qwen2_mosaic.py` (`ensure_untied_for_mosaic`, `26`/`50`/`410` loci), `build.py` (i.i.d. + crossover RIL), `verify.py`, `phenotype.py`, `phenotype_val.py` |
| `metrics/` | `eval_checkpoint.py`, `eval_cka_clean.py`, `eval_strategy.py`, `probe_val.py`, `cka.py`, `autocorr.py`, `meff.py`, `probes.py`, `kl.py`, `weights.py` |
| `analysis/` | `qtl.py` (whole-layer `depth_share_test`, all-pairs epistasis), `extra_approaches.py`, `weight_overlap.py`, `pretrain_ld.py`, `plots.py`, `plots_extra.py` |
| `results/` | Verified parquets, JSON summaries, and publication figures (`results/figures/*.png`) |

---

## 4. Verified Findings (Phases P0–P6 Complete)

See **[`REPORT.md`](REPORT.md)** for the full multi-approach analysis and all 11 figures. Key verified results:

* **Shallow Layers Are Not Wiped (`H0` Supported, `H1 Mechanistic` Rejected):** Even after stripping token-0 outlier massive activations (`Test 1`, `clean_lambda = 10.61` vs `raw_lambda = 17.6`), `clean_cka_to_base_shallow > 0.999` across every arm (`A1`–`A5`) and early linear probes vary by `< 0.0003`.
* **Linkage Drag in `A0xA2` vs. Deep Shift in `A1xA3_final`:** In pure GRPO (`A0xA2`, `2,304` mosaics), **Layer 2 & Layer 3 MLPs** (`L6`/`L8`, `L51`/`L68`) co-localize `reward` (`LOD 9.8–16.5`), `lm_loss` (`LOD 20.2–38.6`), and `kl` (`LOD 11.7–16.7`), with cross-seed `G-head` Jaccard = `0.522` (`lm_loss`, `p = 0.001`) and `0.518` (`kl`, `p = 0.001`). In `A1xA3_final` (`768` mosaics), the primary forgetting hotspot shifts to **Layer 21 (`L44`/`L374`, `lm_loss LOD 117.0–128.3`)**.
* **Adjacent-Layer Epistasis (`Test 2`) & Crossover RIL (`Test 3`):** In `A0xA2 G-layer`, two-locus `reward` interaction LOD peaks at adjacent layers (`d=1` mean `0.581` / max `6.178`, `d=2` max `5.386` vs `d>=3` flat), and Markov haplotype blocks (`crossover_rate=0.15`) boost `reward` QTL detections from `3` to `12` (`R² 0.265 -> 0.376`).
* **Behavioral "Shallow Values" (`Track 2`, Kokotajlo & Erdil 2026):** Conflicting RL (`A3_val_conflict`) wipes `A1_val` honesty (`63.5% -> 0.0%`, `100%` fabrication) while leaving internal solvability `capacity_acc` intact (`0.77–0.82` across layers `14–24`), rotating only the deep readout (`transfer_acc`, layers `19–22`). Value adherence maps to **Layer 13 (`L28`, `LOD = 4.85`)**, separate from shallow `L1–3` forgetting.
* **KL Law (`H2` Supported):** `kl_to_base` alone explains `R² = 0.892` of forgetting (`M0`), rising to `R² = 0.949` with `weight_frac_changed` (`M1`); early CKA (`F_p = 0.692`) and early `M_eff` (`F_p = 0.082`) add no significant variance.

![Track 1 QTL Linkage Drag](results/figures/fig5_qtl_lod_A0xA2_G-block_lm_loss.png)
![Tests 1-3 Clean CKA, Epistasis Distance, and Crossover RIL](results/figures/fig10_tests_1_2_3.png)
![Track 2 Behavioral Shallow Values](results/figures/fig11_track2_shallow_values.png)

---

## 5. Reproducibility Quickstart

```bash
# 1. Generate cd3_easy dataset & held-out Pile probe set
python data/cd3_easy_run.py
python data/probe_set.py

# 2. Verify mosaic weight swapping (Gate G0/G4)
python mosaic/verify.py --pa-path Qwen/Qwen2.5-0.5B --pb-path results/arms/A2_s2/checkpoint-300 --n-mosaics 32

# 3. Run QTL mapping & complementary analyses once mosaics.parquet is assembled
python analysis/qtl.py --input results/mosaics.parquet --out-dir results --num-layers 24 --num-heads 14 --num-kv-heads 2 --model-type qwen2 --n-perm 1000 --seed 42
python analysis/extra_approaches.py --metrics results/metrics.parquet --mosaics results/mosaics.parquet --qtl results/qtl.parquet --out-json results/extra_approaches.json
python analysis/plots.py --results-dir results
python analysis/plots_extra.py --results-dir results
```
