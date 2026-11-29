# QLM: Quantitative Genetic Mapping of RL Fine-Tuning & Linkage Drag in LLMs

> **Quantitative genetics meets mechanistic interpretability:** Treating post-trained LLM checkpoints as parental strains in a Recombinant Inbred Line (RIL) population to map where task-reward gains and pretraining forgetting reside—and whether shallow-layer degradation is driven by **linkage drag**.

[![Phase](https://img.shields.io/badge/Phase-P5%20Mosaics%20Running-blue)](#current-status)
[![Gates](https://img.shields.io/badge/Gates%20G0%20%7C%20G1%20%7C%20G2%20%7C%20G4-PASSED-brightgreen)](#current-status)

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
| [`docs/METHODS.md`](docs/METHODS.md) | Mathematical formulations (CKA, $M_{\text{eff}}$, QTL LOD, Churchill–Doerge, untied Qwen2 mosaics) & script inventory |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | Founding experimental protocol & acceptance gates |
| [`DECISIONS.md`](DECISIONS.md) | Gate evaluations (Pythia-1B/1.4B fallback -> `Qwen/Qwen2.5-0.5B` + `1.5B`), hyperparameters, and engineering fixes |
| [`STATUS.md`](STATUS.md) | Live phase & gate execution tracker |
| `train/` | `sft.py` (`style A/B/R`) and `grpo.py` (with verified sample dumping) |
| `mosaic/` | `qwen2_mosaic.py` (`ensure_untied_for_mosaic`, `26`/`50`/`410` loci), `build.py`, `verify.py`, `phenotype.py` |
| `metrics/` | `eval_checkpoint.py`, `cka.py`, `autocorr.py`, `meff.py`, `probes.py`, `kl.py`, `weights.py` |
| `analysis/` | `qtl.py`, `extra_approaches.py`, `weight_overlap.py`, `pretrain_ld.py`, `plots.py`, `plots_extra.py` |
| `results/` | Verified Phase P3 parquets (`metrics.parquet`, `metrics_qwen15.parquet`, `pretrain_ld.parquet`) & Gate G4 JSONs |

---

## 4. Current Status & Early Verified Findings (Phases P0–P4 Complete)

* **Gate G0 & G4 (Mosaic Integrity):** `mosaic/verify.py` passed with `0.00e+00` numerical discrepancy across all 3 granularities (`G-layer=26`, `G-block=50`, `G-head=410`) on both `A0 x A2_s2` (`med_loss=2.8582 <= 3.0033`) and `A1_s0 x A3_s0` (`med_loss=2.8697 <= 3.0134`).
* **Phase P3 (43 `Qwen2.5-0.5B` checkpoints + `Qwen2.5-1.5B` scale check):**
  * **Base (`A0`)**: `reward=0.1717`, Pile `lm_loss=2.4863`, $\lambda_{\text{CKA}}=17.58$.
  * **Pure GRPO (`A2`, matched)**: achieves matched task reward (`0.352–0.385`) with minimal forgetting ($\Delta\text{LM Loss} = +0.0013$ to $+0.0018$), low $\text{KL}_{\text{base}} = 0.236\text{–}0.267$, and sparse parameter updates (`5.7%–6.6%` changed).
  * **SFT (`A1`, matched)**: incurs **~8× larger forgetting** ($\Delta\text{LM Loss} = +0.0122$ to $+0.0126$) and $\text{KL}_{\text{base}} = 1.45\text{–}1.54$.
  * **SFT-then-GRPO (`A3`, matched)**: stays tightly anchored in `early` layers (`cka_to_base = 0.999952`) while shifting ~10× more in `deep` layers (`0.999508`).
  * **Scale Comparison (`Qwen2.5-1.5B`)**: GRPO raises reward `0.2809 -> 0.4945` while modifying only `2.43%` of parameters ($\text{KL}_{\text{base}}=0.0604$, $\Delta\text{LM Loss}=+0.0008$).
* **Phase P5 (In Progress):** Both GB10 nodes (`HDC4EU1`, `HDC4EU2`) are actively phenotyping all `4,608` recombinant mosaics, after which QTL scans (`qtl.py`), sparse subnetwork overlap (`weight_overlap.py`), figures (`fig1`–`fig9`), and the full white paper (`REPORT.md`) will be generated and pushed.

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
