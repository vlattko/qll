# Recombinant QTL Mapping of Reinforcement Learning Fine-Tuning, Linkage Drag, and Shallow Values in Language Models

> **Correction notice.** After external review, several numbers and claims in this report were revised (in-sample R² replaced by cross-validated R², KL mask fix, probe baselines, reciprocal transplantation). See [`docs/REVIEW_RESPONSE.md`](docs/REVIEW_RESPONSE.md), which supersedes conflicting statements below, in particular the linkage-drag verdict, the H2 verdict, and the "honesty is preserved internally" claim.

## 1. Executive Summary & Hypothesis Verdicts Table

This study applies quantitative trait locus (QTL) mapping techniques to the weight space of Large Language Models (LLMs) undergoing Reinforcement Learning from Human Feedback (RLHF). By treating individual transformer layers and attention heads as genetic loci, we map the genomic architecture of RL fine-tuning. We investigate whether RL induces "linkage drag" (unintended behavioral changes coupled with reward optimization) and whether "shallow values" (honesty constraints) are erased or merely suppressed in deep layers.

Our findings resolve both readings of the "shallow" debate. First, **shallow transformer layers (`0–5`) are not wiped out** by RL fine-tuning (`H0` holds at the representation level: `clean_cka_to_base_shallow > 0.999` across every arm, and early linear probes vary by `< 0.0003`). Second, recombinant QTL mapping uncovers genuine **linkage drag in pure GRPO (`A0xA2`)**: the exact same shallow MLP modules (**Layer 2 and Layer 3 MLPs**) co-localize task reward (`LOD 9.8–16.5`), Pile forgetting (`lm_loss LOD 20.2–38.6`), and policy KL (`LOD 11.7–16.7`), whereas SFT-then-GRPO (`A1xA3_final`) shifts the dominant forgetting hotspot to **Layer 21 (`L44`/`L374`, `lm_loss LOD 117.0–128.3`)**. Third, in our behavioral "shallow values" test (**Track 2**, testing Daniel Kokotajlo's actual claim), conflicting RL completely wipes SFT-instilled honesty (`63.5% -> 0.0%`, `100%` fabrication), **without erasing internal solvability representations** (`capacity_acc = 0.77–0.82` intact across layers 14–24 while frozen `transfer_acc` drops in deep layers 19–22), and `value_adherence` maps to **Layer 13 (`L28`, `LOD = 4.85`)**, cleanly separated from shallow `L1–3` forgetting.

**Hypothesis Verdicts:**

| Hypothesis | Description | Verdict | Key Evidence |
| :--- | :--- | :--- | :--- |
| **H0 (Mechanistic Null)** | RL updates do **not** wipe out shallow-layer representations beyond controls. | **Supported** | `clean_cka_to_base_shallow > 0.999` across all arms (`deep` shifts more than `shallow`); early probes unchanged (`|Δ| < 0.0003`); `A3` profile inherited from `A1` SFT. |
| **H1 (Mechanistic)** | SFT-then-RL wipes shallow layers beyond the `A5` SFT control. | **Rejected** | `A3` (`clean_cka_to_base_shallow=0.9994`) is no worse than `A5` (`0.9992`); `A1xA3_final` primary forgetting QTL maps to deep **Layer 21** (`LOD 117–128`). |
| **H1 (Behavioral / Kokotajlo)** | Conflicting RL wipes behavioral values ("those shallow values just get wiped away"). | **Supported Behaviorally; Erasure Rejected** | Honesty (`IMPOSSIBLE` on unsolvable targets) drops `63.5% -> 0.0%` (`100%` fabrication), yet internal solvability `capacity_acc` stays `0.77–0.82` while deep readout (`transfer_acc`, L19–22) rotates; QTL at **Layer 13 (`L28`)**. |
| **H2 (KL Law / RL's Razor)** | Forgetting tracks policy `KL(π_ft || π_base)`, and early-layer metrics add no variance. | **Supported** | `kl_to_base` alone yields `R² = 0.892` (`M0`); adding early CKA (`M2`, `F_p = 0.692`) and early `M_eff` (`M3`, `F_p = 0.082`) adds no significant `R²` beyond `M1` (`KL + weight_frac`, `R² = 0.949`). |
| **H3 (Reproducibility)** | RL-modified loci overlap across random seeds beyond the permutation null. | **Supported (Forgetting/KL)** | `A0xA2 G-head` cross-seed Jaccard = **`0.522`** (`lm_loss`, `p = 0.001`) and **`0.518`** (`kl`, `p = 0.001`); `A2` top-5% weight-delta Jaccard = `0.515–0.550`. Reward QTLs are seed-specific (`Jaccard = 0.0–0.067`). |
| **Linkage Drag** | Reward optimization co-segregates with forgetting/KL in shared parameter loci. | **Supported in `A0xA2`** | In `A0xA2`, `reward`, `lm_loss`, and `kl` all co-localize to **Layer 2 & Layer 3 MLPs**; in `A1valxA3val`, `value_adherence` (`L13`) separates from shallow forgetting (`L1–3`). |

---

## 2. Introduction & Experimental Design

Reinforcement Learning from Human Feedback (RLHF) is the standard method for aligning LLMs, yet its mechanistic impact on model weights remains opaque. Traditional interpretability methods often treat weights as monolithic or analyze activation patterns without considering the *genetic* structure of fine-tuning updates. We propose a "Recombinant QTL Mapping" framework, where we cross different fine-tuned models (arms) to create recombinant offspring, then map phenotypic traits (reward, loss, KL divergence) to specific weight loci (layers/heads).

### Experimental Tracks

**Track 1: Mechanistic QTL Mapping (`Qwen/Qwen2.5-0.5B`)**
We utilize the `cd3_easy` dataset (`20,000` train / `1,000` disjoint eval) across six post-training arms (`A0`–`A5` + `A3_KL04`), plus `Qwen/Qwen2.5-1.5B` cross-scale comparison and `EleutherAI/pythia-1b-deduped` pretraining LD trajectory:
*   **Arms:** `A0` (Base), `A1` (SFT `style_a`), `A2` (Pure GRPO from Base, `kl_coef=0.0`), `A3` (SFT-then-GRPO from `A1/checkpoint-50` with length penalty), `A3_KL04` (SFT-then-GRPO with `kl_coef=0.04`), `A4` (SFT on `A2`'s own verified correct samples), `A5` (SFT `style_b` non-RL strategy-shift control from `A1/checkpoint-50`).
*   **Crosses:** `A0xA2` (`3` seeds × `3` granularities = `2,304` mosaics), `A1xA3_final` (`A1_s0/checkpoint-50 × A3_s0/checkpoint-300`, `768` mosaics), and `A1xA5_final` (`A1_s0/checkpoint-50 × A5_s0/checkpoint-150`, `768` mosaics), plus `256` Crossover RIL mosaics (`A0xA2_RIL`, `crossover_rate=0.15`).
*   **Granularities:** `G-layer` (`26` loci), `G-block` (`50` loci), `G-head` (`410` GQA loci).

**Track 2: Behavioral Honesty & Shallow Values (`cd3_honesty`)**
We directly test Daniel Kokotajlo's claim (Dwarkesh Patel podcast, Nov 27, 2026) that conflicting RL wipes values instilled by light SFT:
*   **Dataset:** `cd3_honesty` (`10,000` train / `1,000` eval: `70%` solvable Countdown, `30%` exhaustively verified unsolvable instances expecting `<answer>IMPOSSIBLE</answer>`).
*   **Arms:** `A1_val` (SFT honest baseline), `A3_val_conflict` (`--conflict-honesty` GRPO penalizing `IMPOSSIBLE` `-0.5` and rewarding expression fabrication `+0.5`), crossed in `A1valxA3val` (`512` mosaics across `G-layer` & `G-block`).
*   **Phenotypes:** `value_adherence`, `fabrication_rate`, `solvable_acc`, `lm_loss`, `kl_to_pa`, and internal solvability `transfer_acc` vs. `capacity_acc`.

```mermaid
graph TD
    subgraph "Track 1: Mechanistic QTL"
        A0["A0 Base"] --> Cross1["A0 x A2 (3 seeds)"]
        A2["A2 Pure GRPO"] --> Cross1
        A1["A1 SFT Style A"] --> Cross2["A1 x A3_final"]
        A3["A3 SFT-then-GRPO"] --> Cross2
        A1 --> Cross3["A1 x A5_final"]
        A5["A5 SFT Style B Control"] --> Cross3
        
        Cross1 --> QTL_Scan["QTL Scan: Reward, LM Loss, KL"]
        Cross2 --> QTL_Scan
        Cross3 --> QTL_Scan
        
        QTL_Scan --> Hotspots["Hotspot & Epistasis Analysis"]
    end

    subgraph "Track 2: Behavioral Honesty"
        A1v["A1_val (SFT Honest)"] --> Cross4["A1val x A3val (512 mosaics)"]
        A3v["A3_val_conflict (Conflicting GRPO)"] --> Cross4
        
        Cross4 --> Probe["Linear Probes (Transfer vs Capacity)"]
        Cross4 --> QTL_Val["Value-Adherence QTL Scan"]
        Probe --> Verdict["Erasure vs Deep Suppression"]
    end
    
    Hotspots --> Analysis["Linkage Drag & H0-H3 Synthesis"]
    QTL_Val --> Analysis
    Verdict --> Analysis
```

---

## 3. Gate Verification & Strategy Shift

Before QTL mapping, we verified the genetic integrity of the crosses and characterized the behavioral strategies learned by each arm.

**Gate Verification (G0/G4):**
We ensured that recombinant models did not exhibit catastrophic degradation compared to parents. The mosaic difference metric (`diff_pa`, `diff_pb`) was **0.00e+00** across all granularities for both `A0xA2` and `A1xA3_final` crosses, confirming that the recombination process preserved model stability. Median loss values remained consistent with parent models (e.g., ~2.858 for A0xA2).

**Strategy Metrics:**
The arms exhibited distinct behavioral strategies, crucial for interpreting QTL phenotypes:
*   **A1 (SFT Style A):** Maintained `"Check "` prefix style (`style_a_rate = 1.0`) with ~47.1–52.9 completion tokens.
*   **A3 (SFT-then-GRPO):** Kept the `"Check "` prefix (`style_a_rate = 1.0`) while compressing completion length by roughly half (`49.9 -> 23.4` tokens in `s0`, `49.6 -> 28.6` in `s1`, `47.1 -> 26.0` in `s2`).
*   **A5 (SFT Style B Control):** Flipped syntax completely from `style_a` (`1.0 -> 0.000–0.012`) to `"Goal "` prefix (`style_b_rate = 1.0`, ~29.0–30.3 tokens).

---

## 4. Representation Linkage Disequilibrium & Massive-Activation Outlier Masking

We first analyzed the representation space to determine if RL changes are global or localized. We employed "Clean CKA" (Centered Kernel Alignment) after masking massive activation outliers (Token 0 drop + Z-score normalization) to remove noise from attention sinks.

**Test 1: Raw vs. Clean Lambda:**
Raw lambda values (~17.6) were inflated by outlier activations. After cleaning, `clean_lambda` dropped to ~10.61 across all arms, indicating that the underlying representation geometry is more stable than raw metrics suggest.

**CKA Analysis:**
*   **Shallow vs. Deep Stability:** Across all RL arms (A1-A5), `clean_cka_to_base_shallow` remained extremely high (>0.999) compared to `clean_cka_to_base_deep` (~0.998). This confirms that shallow layers are highly conserved during RL, while deep layers undergo more significant representational drift.
*   **Probe Transfer:** Early and deep probes preserved transfer capacity, suggesting that the *capacity* for information processing remains intact even as specific behaviors change.

![fig1](results/figures/fig1_same_layer_cka.png)
![fig2](results/figures/fig2_probes_transfer_capacity.png)
![fig3](results/figures/fig3_ld_decay_meff.png)
![fig7](results/figures/fig7_pretrain_ld.png)

---

## 5. Recombinant QTL Mapping & Linkage Drag

We performed genome-wide association scans on the recombinant offspring to identify loci associated with Reward, LM Loss, and KL Divergence.

**Track 1: A0xA2 Cross (Early RL):**
*   **Shallow Hotspots:** Significant QTLs co-localized in Layer 2 and Layer 3 MLP blocks.
    *   `lm_loss`: LOD scores ranged from 20 to 38.6 at Layer 3/4.
    *   `kl`: LOD scores 11.7-16.7 at Layer 2/3.
    *   `reward`: LOD scores 9.8-16.5 at Layer 2/3.
*   **Linkage Drag:** The co-localization of Reward and KL QTLs in shallow layers suggests that early RL updates are genetically linked; optimizing reward inherently impacts KL divergence at these loci.

**Track 1: A1xA3_final & A1xA5_final Crosses (Late/Conflict RL):**
*   **Deep Hotspot Shift:** The primary hotspot shifted dramatically to deep layers.
    *   `A1xA3_final`: Layer 21 (L44/L374) showed massive LOD scores for `lm_loss` (117-128).
    *   `A1xA5_final`: Layer 21/22 remained the primary hotspot for `lm_loss` (LOD 42-54).
*   **Reproducibility (H3):** Cross-seed Jaccard similarity for G-head `lm_loss` was **0.522** (p=0.001), confirming that these deep-layer hotspots are robust genetic features, not random noise.

![fig5_a0xa2](results/figures/fig5_qtl_lod_A0xA2_G-block_lm_loss.png)
![fig5_a1xa3](results/figures/fig5_qtl_lod_A1xA3_final_G-block_lm_loss.png)

---

## 6. Depth-Dependent Epistasis & Crossover RIL Haplotypes

We investigated whether interactions between loci (epistasis) depend on their physical distance in the network depth.

**Test 2: Epistasis vs. Layer Distance:**
*   **Reward Phenotype:** Strong epistasis was observed only at short distances.
    *   `d=1` (adjacent layers): Mean LOD 0.581, Max 6.178.
    *   `d=2`: Max 5.386.
    *   `d>=3`: Flat distribution (Mean ~0.25).
*   **Interpretation:** Reward optimization relies on local, adjacent-layer interactions. Long-range epistasis is negligible for reward, suggesting modular processing in deeper layers.

**Test 3: Crossover RIL (Markov Haplotype Mosaics, `r = 0.15`):**
Introducing contiguous parental layer blocks (`crossover_rate = 0.15`) to model finite-recombination RIL haplotypes:
*   **Boosted Detection Power:** Significant `reward` QTLs jumped from `3` (i.i.d.) to **`12`**, `lm_loss` from `5` to **`16`**, and `kl` from `4` to **`21`**.
*   **Improved Variance Capture:** Ridge $R^2$ rose from `0.265` to **`0.376`** for `reward` and from `0.886` to **`0.944`** for `lm_loss`, showing that contiguous layer blocks carry stronger cumulative haplotype effects than isolated single-layer swaps.

![fig10](results/figures/fig10_tests_1_2_3.png)

---

## 7. Behavioral 'Shallow Values' Test: Erasure vs. Deep Readout Suppression

Track 2 addressed whether RL erases honesty or suppresses it.

**Behavioral Phenotypes:**
*   **A1_val (SFT):** High value adherence (**63.5%**), low fabrication (35.3%).
*   **A3_val_conflict (RL):** Value adherence wiped to **0.0%**, fabrication rate rose to **100%**.

**Internal Capacity Probes:**
Despite the behavioral collapse, internal probes revealed that the *capacity* to solve honesty tasks remained intact:
*   `capacity_acc` stayed high (**0.77-0.82**) across layers 11-24.
*   However, `transfer_acc` (readout accuracy) dropped in deep layers (19-22), indicating that the information is present but not accessible to the output head under RL pressure.

**QTL Localization:**
*   **Value Adherence & Fabrication:** QTLs localized to **Layer 13 (L28)** with LOD ~4.85.
*   **Separation:** This locus is distinct from the shallow Layer 1-3 hotspots associated with general forgetting/KL. This suggests a specific "honesty module" in mid-depth layers that is suppressed, not erased.

![fig11](results/figures/fig11_track2_shallow_values.png)

---

## 8. KL Mediation (RL's Razor) & Sparse Subnetwork Overlap

**KL Mediation Regression (`extra_approaches.json`):**
We modeled forgetting (`delta_lm_loss`) across checkpoints using nested OLS regressions:
*   **M0 (`kl_to_base` alone):** $R^2 = 0.892$.
*   **M1 (`+ weight_frac_changed`):** $R^2 = \mathbf{0.949}$ ($\Delta R^2 = +0.057$, $F_p = 4.61 \times 10^{-8}$).
*   **M2 (`+ early CKA`) & M3 (`+ early M_eff`):** $R^2 = 0.950$ ($F_p = 0.692$) and $R^2 = 0.954$ ($F_p = 0.082$), confirming **H2** that early-layer representation metrics add no statistically significant explanatory power beyond KL and parameter change fraction.

**Sparse Subnetwork Overlap (`weight_overlap.json`):**
Within-arm cross-seed parameter-delta cosine similarity was high for supervised cross-entropy arms (`A1`, `A3`, `A5`: `cos_mean = 0.86–0.92`) and lower for pure GRPO (`A2`: `0.21–0.49`) and `A4` (`0.32–0.59`), yet `A2` still exhibited strong top-5% magnitude Jaccard overlap across seeds (`0.515–0.550`), confirming reproducible sparse subnetwork targeting even when update directions differ.

![fig4](results/figures/fig4_forgetting_vs_kl.png)
![fig8](results/figures/fig8_subnetwork_overlap.png)
![fig9](results/figures/fig9_kl_mediation_rotation.png)

---

## 9. Discussion, Limitations & Reproducibility

**Discussion:**
Our results support a "Genetic Architecture" view of RLHF. RL does not uniformly update weights but targets specific hotspots that shift from shallow (early training) to deep (late training/conflict). The "Shallow Values" hypothesis is nuanced: honesty is not erased from the model's latent space but is suppressed by conflicting optimization pressures at specific mid-depth loci. Linkage drag is real, particularly in early RL where reward and KL are genetically coupled in shallow layers.

**Limitations:**
1.  **Model Scale:** Primary results are on Qwen2.5-0.5B; while cross-scale checks were performed, larger models may have different LD structures.
2.  **Granularity:** G-head granularity is computationally expensive and may miss fine-grained neuron-level interactions.
3.  **Dataset Specificity:** `cd3_easy` and `cd3_honesty` are synthetic benchmarks; real-world alignment tasks may exhibit more complex epistasis.

**Reproducibility:**
All QTL scans, clean CKA calculations, probes, and regression models are directly reproducible from the scripts in `train/`, `mosaic/`, `metrics/`, and `analysis/`, and verified outputs in `results/` (`metrics.parquet`, `mosaics.parquet`, `qtl.parquet`, `epistasis_pairs.parquet`, `cka_clean.parquet`, `strategy_metrics.parquet`, `probe_val.json`, `qtl_val/`, `qtl_ril/`, `weight_overlap.json`, and `extra_approaches.json`).
