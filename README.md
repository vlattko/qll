# QLL: Quantitative Language Loci for Causal Dissection of RL Fine-Tuning

> **Quantitative genetics meets mechanistic interpretability:** Treating post-trained LLM checkpoints as parental strains in a Recombinant Inbred Line (RIL) population to map where task reward and pretraining forgetting reside—test causality via **reciprocal transplantation**—and build **selection-theory model soups** that beat uniform 50/50 weight averaging.

[![License: Apache 2.0 + CC BY 4.0](https://img.shields.io/badge/License-Apache%202.0%20%2B%20CC%20BY%204.0-blue)](#6-license--attribution)
[![arXiv Preprint](https://img.shields.io/badge/Manuscript-qll__arxiv.pdf-b31b1b)](paper/qll_arxiv.pdf)
[![bioRxiv Preprint](https://img.shields.io/badge/Preprint-qll__biorxiv.pdf-green)](paper/qll_biorxiv.pdf)
[![Review Addendum](https://img.shields.io/badge/Rigor%20Audit-REVIEW__RESPONSE.md-brightgreen)](docs/REVIEW_RESPONSE.md)

---

## 1. Scientific Motivation: Linkage Drag vs. Modularity in Post-Training

A recurring claim in LLM post-training (e.g., on the Dwarkesh Patel podcast) is that **reinforcement learning (RL) overwrites shallow-layer representations** or wipes out lightly instilled values when strategies shift away from supervised fine-tuning (SFT).

In quantitative genetics, when selecting for a beneficial allele (task reward) inadvertently pulls along unfavorable alleles (pretraining forgetting) on the same tightly linked chromosome segment, we call it **linkage drag**. In LLMs, co-localization in a naive scan cannot separate **linkage drag / pleiotropy** from **separable loci**. **QLL** resolves this using five complementary lenses plus causal transplantation:

1. **Recombinant Mosaic QTL Mapping (`mosaic/`, `analysis/qtl.py`)**: Cross parental checkpoints (`A0×A2`, `A1×A3`, `A1×A5`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `SmolLM2-1.7B`) across `G-layer`, `G-block`, `G-head`, and neuron-aligned MLP subdivisions (`mosaic/mlp_subdivide.py`) using Freedman–Lane `1,000`-permutation tests and 5-fold out-of-sample CV $R^2$.
2. **Reciprocal Transplantation (`mosaic/reciprocal_transplant.py`)**: Interventional **Rescue** (revert only suspect forgetting loci in the RL child back to base/SFT) and **Transfer** (transplant only those loci into the parent) on untouched prompts ($n=384$).
3. **Representation LD & Outlier-Cleaned CKA (`metrics/eval_cka_clean.py`)**: Strip token-0 massive activations before measuring $\lambda_{\text{CKA}}$, spectral effective rank ($M_{\text{eff}}$), and coordinate rotation vs. destruction probes (`metrics/probe_val.py`).
4. **KL Mediation & Tensor-Stratified Overlap (`analysis/extra_approaches.py`, `weight_overlap.py`)**: Test RL's Razor with leave-one-arm-out (LOAO) / leave-one-seed-out (LOSO) external CV and per-tensor stratified overlap nulls.
5. **Selection-Theory Model Soups (`docs/PLATO_KEY_AND_SELECTION_SOUP.md`)**: Construct Smith–Hazel index soups $S_j(\lambda) = \tilde{\beta}_{R,j} - \lambda \tilde{\beta}_{L,j}$ and benchmark against uniform 50/50 weight averaging.

---

## 2. Key Verified Findings (Post-Review Rigor Baseline)

> **Canonical Reference:** [`docs/REVIEW_RESPONSE.md`](docs/REVIEW_RESPONSE.md) and [`paper/qll_arxiv.pdf`](paper/qll_arxiv.pdf) supersede pre-review numbers in [`REPORT.md`](REPORT.md).

* **Shallow Layers Are Conserved (`CKA > 0.999`):** After stripping token-0 massive activations (`clean_lambda = 10.61` vs `raw_lambda = 17.6`), `clean_cka_to_base_shallow > 0.999` across every arm (`A1`–`A5`).
* **Reciprocal Transplantation Refutes Causal Linkage Drag:**
  * **`Qwen2.5-0.5B` Pure GRPO (`A0×A2`, L2/L3 MLPs, 3 seeds):** Reverting L2+L3 MLPs (**Rescue**) removes **45–60%** of pretraining LM-loss increase with **no loss of task accuracy** (`0.273–0.287` vs `0.253–0.297` child); transplanting them alone (**Transfer**) yields minimal task gain (`0.096–0.102` vs `0.078` base).
  * **SFT-then-GRPO (`A1×A3_final`, L21 MLP):** Reverting one MLP (`locus 44`) removes **~78%** of LM-loss increase while keeping accuracy intact (`0.367` vs `0.370`); transferring it reproduces ~60% of forgetting with **zero** accuracy gain (`0.287`).
  * **Neuron-Aligned Subdivision (`mosaics_l2l3_aligned.parquet`):** Forgetting concentrates in specific neuron chunks, notably **L2 Chunk 1 (`[608:1216]`)** ($r = +0.7950$ KL, $+0.6255$ LM loss, $-0.4926$ reward).
* **Behavioral Honesty vs. Probe Baselines (`Track 2`):** Conflicting RL collapses SFT honesty (`63.5% → 0.0%`, `100%` fabrication) and maps to **Layer 13** (`LOD ≈ 4.85`), separate from L1–L3 forgetting—but raw numeric-input shortcuts already reach `AUROC = 0.761` vs Layer-15 `0.821`, so strong internal preservation claims are tempered.
* **Cross-Architecture Scaling & Null Check (`Gemma-2-2B`, `Qwen2.5-1.5B`, `SmolLM2-1.7B`):**
  * **`Qwen2.5-1.5B`:** KL localizes to L2–L3 MLPs (`kl` CV $R^2 = 0.892$; L2 `LOD = 16.77`).
  * **`Gemma-2-2B` (`2.6B`):** Forgetting/KL shifts to mid-depth **Layers 12–14** (`kl` CV $R^2 = 0.728$); Rescue removes ~17% of LM-loss increase and ~25.5% of KL drift while retaining `96.6%` of accuracy.
  * **`SmolLM2-1.7B` (Null Check):** Failed GRPO produces `0` QTLs (`lm_loss` CV $R^2 = -0.047$), confirming no false positives.
* **Selection-Theory Model Soups Beat Uniform 50/50 Souping ($n=384$ held-out):**
  * **`Qwen2.5-0.5B A1×A3`:** QLL Selection ($\lambda=1.0$) reaches **`0.4307` acc / `2.4992` loss** vs. Uniform **`0.3549 / 2.5003`** (`+0.0758` accuracy, reverting `16/50` memory loci).
  * **`Qwen2.5-1.5B`:** **`0.4307 / 2.2162`** vs. Uniform `0.4099 / 2.2163`.
  * **`Gemma-2-2B`:** **`0.3477`** accuracy ($\lambda=0.25$) vs. Uniform `0.3299`, and `4.8175` LM loss ($\lambda=2.0$) below `parent_a` (`4.8187`).

![Reciprocal Transplantation](results/figures/fig12_reciprocal_transplant.png)
![Selection-Theory Model Soups](results/figures/fig14_selection_soups.png)

---

## 3. Repository Map & Manuscripts

| Path | Contents |
| :--- | :--- |
| [`paper/qll_arxiv.pdf`](paper/qll_arxiv.pdf) · [`paper/qll_biorxiv.pdf`](paper/qll_biorxiv.pdf) | Preprint manuscripts (arXiv & bioRxiv formatting + LaTeX sources) |
| [`paper/qll_substack_ready.md`](paper/qll_substack_ready.md) · [`paper/qll_hacker_news.txt`](paper/qll_hacker_news.txt) | Substack essay and plain-text Hacker News submission |
| [`docs/REVIEW_RESPONSE.md`](docs/REVIEW_RESPONSE.md) | External review statistical fixes, LOAO/LOSO CV, and causal caveats |
| [`docs/PLATO_KEY_AND_SELECTION_SOUP.md`](docs/PLATO_KEY_AND_SELECTION_SOUP.md) | Smith–Hazel selection soups and cross-architecture scaling |
| [`REPORT.md`](REPORT.md) · [`docs/METHODS.md`](docs/METHODS.md) | Original Track 1/2 report and mathematical derivations |
| `train/` · `mosaic/` · `metrics/` · `analysis/` | Training (`sft.py`, `grpo.py`), recombination/transplantation, CKA/probes/KL, Freedman–Lane QTL |
| `results/` | Verified parquets, JSON summaries, and all 14 figures (`results/figures/`) |

---

## 4. Reproducibility Quickstart

```bash
# 1. Generate synthetic Countdown datasets & held-out Pile probe set
python data/cd3_easy_run.py
python data/probe_set.py

# 2. Verify mosaic weight swapping (Gate G0/G4)
python mosaic/verify.py --pa-path Qwen/Qwen2.5-0.5B --pb-path results/arms/A2_s2/checkpoint-300 --n-mosaics 32

# 3. Run Freedman-Lane QTL scans & complementary analyses
python analysis/qtl.py --input results/mosaics.parquet --out-dir results --num-layers 24 --num-heads 14 --num-kv-heads 2 --model-type qwen2 --n-perm 1000 --seed 42
python analysis/extra_approaches.py --metrics results/metrics.parquet --mosaics results/mosaics.parquet --qtl results/qtl.parquet --out-json results/extra_approaches.json
python analysis/plots.py --results-dir results
```

---

## 5. Limitations

- **Task & Scale Scope:** Experiments cover synthetic Countdown arithmetic/honesty tasks across `0.5B–2.6B` models (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `SmolLM2-1.7B`, `Gemma-2-2B`); frontier scale and open-ended RLHF remain future work.
- **Common Ancestry Requirement:** Weight recombination requires checkpoints sharing a common pretraining initialization (bi-parental cross assumption).

---

## 6. License & Attribution

- **Code** (`train/`, `mosaic/`, `metrics/`, `analysis/`, `data/`, `configs/`): **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- **Manuscripts, Figures & Results** (`paper/`, `docs/`, `results/`, `REPORT.md`): **Creative Commons Attribution 4.0 International (CC BY 4.0)** ([`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md)).

If you build on this code, methodology, or results, please retain the attribution notice and cite [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{galic2026qll,
  title  = {QLL: Quantitative Language Loci for Causal Dissection of Reinforcement Learning Fine-Tuning},
  author = {Galic, Vlatko},
  year   = {2026},
  url    = {https://github.com/vlattko/qll}
}
```
