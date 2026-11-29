# Technical Methodology: Recombinant Linkage Disequilibrium and QTL Mapping in RL-Fine-Tuned LLMs

## 1. Experimental Design & Treatment Arms

This study treats fine-tuned language models sharing a common pretraining initialization as parental strains in a recombinant inbred line (RIL) population. By swapping modular weights between parents at layer, block, and attention-head resolution, we localize performance gains and pretraining forgetting along depth using Quantitative Trait Locus (QTL) interval mapping, while comparing representation-level Linkage Disequilibrium (LD), activation probes, KL divergence, and sparse parameter subnetwork overlap across matched-accuracy checkpoints.

**Linkage Drag Hypothesis:** In quantitative breeding, *linkage drag* occurs when selection for a beneficial allele inadvertently pulls along tightly linked deleterious alleles residing on the same physical chromosome segment (high LD / autocorrelation). Translated to neural architectures, if shallow layers or coarse transformer modules exhibit high parameter/activation autocorrelation and harbor both task-reward and pretraining-forgetting effects within the same parameter loci, RL optimization could drag forgetting along with reward—or conversely, finer recombination (`G-layer` $\to$ `G-block` $\to$ `G-head`) can separate beneficial reasoning QTLs from forgetting QTLs.

**Base Model & Task (Gate G1 Selection):**
* **Primary Model:** `Qwen/Qwen2.5-0.5B` ($L=24$ layers, $H=14$ attention heads, $H_{\text{kv}}=2$ GQA key-value heads). Selected after fallback evaluation of `EleutherAI/pythia-1b-deduped` and `pythia-1.4b-deduped`, which failed to improve over base under pure GRPO on Countdown and modular arithmetic.
* **Cross-Scale Comparison:** `Qwen/Qwen2.5-1.5B` under pure GRPO.
* **Pretraining LD Reference:** `EleutherAI/pythia-1b-deduped` historical checkpoints (`results/pretrain_ld.parquet`).
* **Primary Task (`cd3_easy`):** 3-number Countdown Chain-of-Thought (`nums` in $1..12$, `target` in $5..60$), `20,000` training / `1,000` disjoint evaluation prompts, `\n\n` stop token (`271`), `max_new_tokens=80`.
* **Matched-Accuracy Target:** $T_{\text{acc}} = 0.28$ ($T_{\text{reward}} = 0.38$), calibrated cleanly above base (`0.0723`, `reward=0.1732`) across 3 random seeds ($s \in \{0, 1, 2\}$).

### Treatment Arms
| Arm | Parent Checkpoint | Objective & Strategy | Key Role in Experimental Design |
| :--- | :--- | :--- | :--- |
| **A0** | Base (`Qwen/Qwen2.5-0.5B`) | Untrained baseline | Reference for forgetting (`lm_loss`), KL, CKA, $M_{\text{eff}}$, and probes |
| **A1** | Base | SFT on `style_a` CoT (`lr=1.5e-5`, step 50 matched / 200 final) | Supervised baseline & intermediate warm-start parent for A3/A5 |
| **A2** | Base | Pure GRPO (`lr=5e-6`, `kl_coef=0.0`, `group_size=8`, `\n\n` stop) | Pure on-policy RL treatment (A0 $\times$ A2 QTL cross) |
| **A3** | `A1/checkpoint-50` | GRPO with length penalty (`length_threshold` 28/38, `kl_coef=0.0`) | Strategy-shifting SFT-then-RL treatment (A1 $\times$ A3 QTL cross) |
| **A3_kl04** | `A1/checkpoint-50` | GRPO with KL penalty ($\beta = 0.04$) | Regularized SFT-then-RL ablation |
| **A4** | Base | SFT on A2's own verified correct samples (`style R`, `dump_correct_samples`) | Controls for on-policy data distribution vs. the RL objective |
| **A5** | `A1/checkpoint-50` | SFT on distinct concise `style_b` CoT (goal-first) | Non-RL strategy-shift control |

### Experimental & Analysis DAG

```mermaid
flowchart TD
    A0["A0: Untrained Base (Qwen2.5-0.5B)"] --> A1["A1: SFT Style A (forward check+steps)"]
    A0 --> A2["A2: Pure GRPO (lr=5e-6, kl=0.0)"]
    A1 -->|"checkpoint-50 warm start"| A3["A3: SFT-then-GRPO (length penalty)"]
    A1 -->|"checkpoint-50 warm start"| A3KL["A3_kl04: SFT-then-GRPO (kl=0.04)"]
    A2 -->|"Verified correct rollouts (style R)"| A4["A4: SFT on RL Samples"]
    A1 -->|"checkpoint-50 warm start"| A5["A5: SFT Style B (goal-first control)"]

    A0 -.->|"Cross A0 x A2 (3 seeds x 3 granularities)"| MPool["4,608 Weight-Swapped Mosaics"]
    A2 -.->|"Cross A0 x A2"| MPool
    A1 -.->|"Cross A1 x A3 (3 seeds x 3 granularities)"| MPool
    A3 -.->|"Cross A1 x A3"| MPool

    MPool --> Pheno["Mosaic Phenotyping (reward, lm_loss, kl_to_pa)"]
    Pheno --> QTL["1-Locus & 2-Locus QTL Scans + Churchill-Doerge Permutations"]
    A1 & A2 & A3 & A4 & A5 --> Eval["P3 Battery (CKA, Autocorr, M_eff, Probes, KL, Deltas)"]
    Eval & QTL --> Multi["KL Mediation, Rotation vs Destruction, Sparse Subnetwork Overlap"]
```

## 2. Recombinant Mosaic Construction via Weight Swapping

Mosaics are built solely by exact module-level weight swapping (`build_mosaic_state_dict` in `mosaic/build.py` and `mosaic/qwen2_mosaic.py`) without adapter blending or gradient steps. For binary genotype $g_j \in \{0, 1\}$, locus $j$ takes weights from Parent A ($g_j=0$) or Parent B ($g_j=1$), sampled i.i.d. with Bernoulli mixing probability $p_B \sim \mathcal{U}(0, 1)$ per mosaic or fixed $p_B=0.5$ in balanced sweeps.

### Qwen2 Weight-Untying Precondition
In `Qwen/Qwen2.5-0.5B`, `lm_head.weight` is tied to `model.embed_tokens.weight`. Prior to recombination, `ensure_untied_for_mosaic` clones `lm_head.weight` into an independent `nn.Parameter` and sets `tie_word_embeddings = False`, allowing independent assignment of the input embedding locus (`0`) and output LM-head locus (`N_loci - 1`) with `0.00e+00` numerical discrepancy against the unswapped parent models (`mosaic/verify.py`).

### Locus Granularities (`Qwen/Qwen2.5-0.5B`, $L=24, H=14, H_{\text{kv}}=2$)
1. **G-layer (`26` loci):** `embed_tokens` ($1$) $+$ $24$ full transformer blocks $+$ `lm_head` ($1$).
2. **G-block (`50` loci):** `embed_tokens` ($1$) $+$ $24 \times 2$ (`self_attn`, `mlp`) $+$ `lm_head` ($1$).
3. **G-head (`410` loci):** `embed_tokens` ($1$) $+$ $24 \times (14\text{ query/output heads} + 2\text{ GQA KV heads} + 1\text{ MLP})$ $+$ `lm_head` ($1$).
   * For attention query/key/value projections (`q_proj`, `k_proj`, `v_proj`), rows $[h \cdot d_{\text{head}} : (h+1) \cdot d_{\text{head}}]$ are sliced per head.
   * For `o_proj`, input columns $[:, h \cdot d_{\text{head}} : (h+1) \cdot d_{\text{head}}]$ are sliced per head.

## 3. Representation Linkage Disequilibrium (LD)

Because hidden neuron indexing is permutation-invariant, LD cannot be defined over raw neuron coordinates. We measure LD along two physical axes plus a coordinate-free spectral axis on $N=256$ held-out Pile sequences ($T=256$ tokens):

### CKA Depth Decay ($\lambda_{\text{CKA}}$)
In `metrics/cka.py`, linear Centered Kernel Alignment between centered activation matrices $X, Y \in \mathbb{R}^{N \times D}$ is computed as:
$$\text{CKA}(X, Y) = \frac{\| X^\top Y \|_F^2}{\| X^\top X \|_F \| Y^\top Y \|_F + \epsilon}$$
Averaging $\text{CKA}(\ell, \ell+k)$ across all layer pairs at depth lag $k \in \{1, \dots, 8\}$ yields the depth decay curve, fitted via non-linear least squares (`scipy.optimize.curve_fit`, log-linear OLS fallback) to $\text{CKA}(k) = \exp(-k / \lambda_{\text{CKA}})$, where $\lambda_{\text{CKA}}$ is the characteristic inter-layer correlation length.

### Token-Position Autocorrelation ($\lambda_{\text{pos}}$)
In `metrics/autocorr.py`, within each layer we measure mean cosine similarity (or centered correlation) between hidden representations at token positions $t$ and $t+d$ across lags $d \in \{1, \dots, 64\}$, fitting $\text{ACF}(d) = \exp(-d / \lambda_{\text{pos}})$.

### Spectral Effective Number of Loci ($M_{\text{eff}}$)
In `metrics/meff.py`, after standardizing non-constant activation columns of $X \in \mathbb{R}^{N \times D}$ to correlation matrix $R = \frac{1}{N-1} Z^\top Z$, eigenvalues $\{\lambda_i\}_{i=1}^{n_{\text{dims}}}$ are computed via `torch.linalg.eigvalsh`. Effective independent dimensionality follows Li & Ji (2005):
$$M_{\text{eff}} = \sum_{i=1}^{n_{\text{dims}}} \Big[ \mathbb{I}(\lambda_i \ge 1) + (\lambda_i - \lfloor \lambda_i \rfloor) \Big]$$
accompanied by the participation ratio $\text{PR} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}$ and top-eigenvalue variance fraction $\lambda_1 / \sum_i \lambda_i$.

## 4. Linear Probes, KL Divergence & Weight Deltas

### Rotation vs. Destruction Probes (`metrics/probes.py`)
At every layer, linear classifiers are evaluated on three structural tasks: `token_id`, token `pos`, and `syntax_role`:
1. **`probe_transfer` (Frozen Base Classifier):** Trained on `A0` base activations and evaluated without retraining on the fine-tuned model's activations. Sensitive to orthogonal/non-orthogonal feature rotations.
2. **`probe_capacity` (Retrained Classifier):** Fresh linear classifier fitted directly on the fine-tuned model's activations. Sensitive only to irreversible loss of encoded information.

Classification logic in `analysis/extra_approaches.py`:
* **Rotation:** $\Delta \text{Transfer} < -0.02$ and $\Delta \text{Capacity} > -0.01$ relative to `A0`.
* **Destruction:** $\Delta \text{Transfer} < -0.02$ and $\Delta \text{Capacity} < -0.02$ relative to `A0`.

### Policy KL Divergence & Sparse Weight Deltas
* **KL Divergence (`metrics/kl.py`):** Token-averaged forward KL against both `A0` (`kl_to_base`) and the warm-start parent (`kl_to_parent`) on held-out sequences.
* **Weight Deltas (`metrics/weights.py`):** Per-layer and global relative Frobenius norm $\|\Delta W\|_F / (\|W_{\text{ref}}\|_F + 10^{-12})$ and changed-parameter fraction $\text{mean}(|\Delta W| > \epsilon (|W_{\text{ref}}| + 1))$, evaluated both against `parent` and against `A0` base.

## 5. QTL Mapping & Churchill-Doerge Thresholds (`analysis/qtl.py`)

For a mosaic population of size $N$ with binary locus design matrix $X \in \{0, 1\}^{N \times M}$ and parent-B ancestry fraction covariate $f_b = \frac{1}{M}\sum_j X_{\cdot j}$, each phenotype $y \in \{\text{reward}, \Delta\text{lm\_loss}, \text{kl\_to\_pa}\}$ is tested cleanly against the null model $y \sim 1 + f_b$:
* **Single-Locus Scan:** $\text{LOD}_j = \frac{N}{2} \log_{10}\!\left(\frac{\text{RSS}_0}{\text{RSS}_{1,j}}\right)$, adjusting linearly for overall parental ancestry $f_b$ so localized modular effects are separated from global polygenic drift.
* **Churchill-Doerge Permutation Threshold:** Shuffling phenotypes within $f_b$ strata (or globally after residualization) across $n_{\text{perm}}=1{,}000$ permutations yields the 95th percentile family-wise threshold $\text{LOD}_{0.05} = Q_{0.95}(\max_j \text{LOD}_j^{\text{perm}})$.
* **Two-Locus Epistasis Scan:** For pairs $(i, j)$ among top loci, interaction LOD compares $y \sim 1 + f_b + x_i + x_j + x_i x_j$ against the additive model $y \sim 1 + f_b + x_i + x_j$.

## 6. Complementary Multi-Approach Analyses

1. **KL Mediation & Early-Layer Increment (`analysis/extra_approaches.py`):** Tests via nested OLS and partial F-tests whether early-layer CKA/probe/$M_{\text{eff}}$ changes explain significant forgetting ($\Delta\text{lm\_loss}$) variance beyond $\text{KL}_{\text{to\_base}}$ alone.
2. **Cross-Seed & Cross-Arm LOD Correlation (`analysis/extra_approaches.py`):** Computes Pearson/Spearman congruence of QTL LOD profiles across seeds $s \in \{0,1,2\}$ and between `A0xA2` and `A1xA3`.
3. **Sparse Subnetwork Overlap (`analysis/weight_overlap.py`):** Extracts transformer weight update vectors $\Delta W$, computing cross-seed/cross-arm cosine similarity, top-$k\%$ magnitude Jaccard overlap ($k \in \{5\%, 10\%, 20\%\}$), and fold enrichment over chance ($\text{Jaccard}_{\text{obs}} / \text{Jaccard}_{\text{rand}}$, where $\text{Jaccard}_{\text{rand}} = \frac{p}{2-p}$) across `early`, `mid`, and `deep` layer bands.

## 7. Script Inventory & Reproduction Order

| Stage | Script | Key Arguments / Purpose |
| :--- | :--- | :--- |
| Data generation | `data/cd3_easy_run.py`, `data/probe_set.py` | Generate `cd3_easy` (`20k`/`1k` split) and held-out Pile `probe_set.pt` |
| Arm training | `train/sft.py`, `train/grpo.py` | Train SFT (`--style A/B/R`) and GRPO (`--kl-coef`, `--length-penalty`) arms |
| Mosaic sanity | `mosaic/verify.py` | Gate G0/G4: verify $0.00$ swap error and mosaic stability (`>= 32` mosaics) |
| P3 metrics | `metrics/eval_checkpoint.py` | Evaluate reward, `lm_loss`, KL, CKA, autocorr, $M_{\text{eff}}$, probes, and weight deltas |
| Pretraining LD | `analysis/pretrain_ld.py` | Trace $\lambda_{\text{CKA}}$ and $M_{\text{eff}}$ across Pythia-1B pretraining steps |
| P5 mosaics | `mosaic/phenotype.py` | Phenotype `G-layer`/`G-block`/`G-head` mosaic populations (`n-mosaics 256`) |
| QTL & stats | `analysis/qtl.py`, `analysis/extra_approaches.py`, `analysis/weight_overlap.py` | Single/two-locus QTL scans, KL mediation, rotation probes, subnetwork overlap |
| Figures | `analysis/plots.py`, `analysis/plots_extra.py` | Render `fig1`–`fig9` into `results/figures/` |
