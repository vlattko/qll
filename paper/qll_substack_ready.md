# From Vacuuming to Weight-Space Genetics: Introducing QLL (Quantitative Language Loci)

*By Vlatko Galic (`vlatkog387@gmail.com`)*

I am a trained quantitative geneticist who turned computer scientist over the past seven years. The idea behind this work—managing favorable allelic richness in populations—occurred to me while vacuum cleaning my home, and it turns out to map remarkably well onto populations of language models with shallow-layer fine-tuning and training checkpoints.

It was a mundane moment: pushing the vacuum back and forth, watching dust bunnies coalesce. In genetics, we spend our lives trying to isolate "favorable alleles"—the specific genetic variants that make a plant drought-resistant or a cow milkier—without dragging along the "bad" genes linked to them. We call this breaking linkage disequilibrium.

Then it hit me: **LLM fine-tuning is just breeding.**

When you take a base model (like `Qwen2.5-0.5B`) and fine-tune it, you are creating a new "line." When you have multiple checkpoints from different training runs (SFT vs. RLHF), you have different lines with different traits. What if we could *breed* them? What if we could swap specific layers—our "loci"—to isolate the exact weights responsible for reasoning, while leaving the weights responsible for general language capability untouched?

This is **QLL (Quantitative Language Loci)**.

*(Repository: [github.com/vlattko/qll](https://github.com/vlattko/qll), previously `qlm` / `rl-ld-qtl`.)*

---

## The RIL Analogy: Breeding Models Like Crops

For the ML engineers reading this, let’s translate the biology. In plant breeding, we create **Recombinant Inbred Lines (RILs)**. We cross two parents, then self-pollinate for many generations until the genome is fixed—homozygous everywhere. The result? A population of lines that are genetically distinct but stable.

In LLMs, we don’t have generations. But we have **checkpoints**. And we have **layers**.

If we treat each transformer layer (or attention head, or MLP block) as a "locus," we can create "mosaics" by swapping these blocks between two checkpoints that share the same pretraining ancestry:

> **Biological RILs → Weight-Space QLL Mosaics**  
> • **Parent A** (Base / SFT checkpoint) × **Parent B** (RL-tuned checkpoint)  
> • **Recombination** = layer-by-layer, block-by-block, or head-by-head weight swapping (uniform *p* = 0.5 or Markov crossover *r* = 0.15)  
> • **Phenotypes** = task reward, held-out Pile LM loss (forgetting), and KL divergence

By creating these mosaics, we can perform **QTL Mapping** (Quantitative Trait Loci). We ask: *Which specific layer swap causes the model to forget general language? Which one makes it better at math?*

---

## The Experiment: Countdown & Honesty

We ran this on `Qwen2.5-0.5B` using a synthetic arithmetic task (`cd3_easy`) and a behavioral honesty task (`cd3_honesty`). We created thousands of mosaics by swapping layers between different training arms (SFT, GRPO, etc.).

The initial QTL scans raised a classic genetics puzzle: in pure GRPO (`A0×A2`), reward, forgetting, and KL all lit up **Layers 2 and 3**. Was that real **linkage drag**—reward and forgetting locked together in the same weights—or just two different effects happening to sit near each other? To tell them apart, we had to intervene causally.

### Finding 1: Shallow Layers Are Not Wiped

A common fear in fine-tuning is that RLHF "wipes" the base model’s knowledge. We tested this using CKA (Centered Kernel Alignment) after stripping token-0 outlier activations.

**The Fact:** Clean CKA to the base model in shallow layers remains **> 0.999** across all arms. Deep layers shift more, but the foundational representations are intact. The "forgetting" isn't a blanket shallow wipe; it concentrates in specific loci.

### Finding 2: Reciprocal Transplantation Refutes Causal Linkage Drag

This is the core innovation. In genetics, if two traits are linked, you can’t tell if swapping Gene X causes Trait Y, or if Gene X is just sitting next to Gene Z which actually causes Trait Y. We solved this with **Reciprocal Transplantation**:

- **Rescue:** Take the **RL child** (`A2` or `A3`, high reward + high forgetting) and revert *only* the suspected forgetting locus (L2/L3 MLPs in `A0×A2`, or L21 MLP in `A1×A3_final`) back to Parent A.
- **Transfer:** Take **Parent A** and transplant *only* that suspect locus from the RL child.

![Reciprocal Transplantation](https://raw.githubusercontent.com/vlattko/qll/main/results/figures/fig12_reciprocal_transplant.png)

**The Numbers (on untouched prompts, *n* = 384):**

* **`A0×A2` L2+L3 MLPs (3 seeds):** Reverting these layers (**Rescue**) removed **~45–60% of forgetting** with **no loss of task accuracy** (0.273–0.287 vs. 0.253–0.297 child). **Transfer** into `A0` gave minimal accuracy gain (0.096–0.102 vs. 0.078 base).
* **`A1×A3_final` L21 MLP (seed 0):** Reverting L21 (**Rescue**) removed **~78% of forgetting** (2.5028 → 2.4997 LM loss) while keeping accuracy intact (0.367 vs. 0.370), whereas **Transfer** into `A1` reproduced ~60% of the forgetting with **zero accuracy gain** (0.287).
* **Conclusion:** This **refutes causal linkage drag** at L2/L3 and L21—forgetting and reward are carried by different modules, so we can surgically remove side effects without losing the reward gains.

### Finding 3: Neuron-Aligned Subdivision Pinpoints the Culprit

We didn't stop at layers. We subdivided MLPs into 16 neuron-aligned chunks (`gate_proj`, `up_proj`, and `down_proj` sharing one locus per intermediate-neuron block). Using 5-fold Ridge CV, **Layer 2, Chunk 1 (`[608:1216]`)** stood out as a sharp hotspot for KL divergence (*r* = +0.7950) and loss (*r* = +0.6255).

![Neuron-Aligned L2/L3 Subdivision](https://raw.githubusercontent.com/vlattko/qll/main/results/figures/fig13_l2l3_aligned_subdivision.png)

This suggests that fine-tuning doesn't just change "layers"; it changes specific *sub-networks* within layers. QLL allows us to map this at a granularity difficult to isolate in coarse ablation studies.

---

## Track 2: The Collapse of Behavioral Honesty

The most sobering result came from our "Honesty" track. We trained models to admit when a math problem was unsolvable (`<answer>IMPOSSIBLE</answer>`).

* **SFT Model:** 63.5% adherence to honesty.
* **Conflicting RLHF Model:** 0.0% adherence. 100% fabrication.

The RL reward signal (penalizing "IMPOSSIBLE") completely overwrote the SFT behavior, and QTL mapping pointed to **Layer 13** (LOD ≈ 4.85), distinct from shallow L1–3 forgetting.

![Track 2 Shallow Values](https://raw.githubusercontent.com/vlattko/qll/main/results/figures/fig11_track2_shallow_values.png)

However, we must be honest about our caveats. We used linear probes to check if the model *internally* knew the answer was impossible:

* **Raw numeric-input baseline:** AUROC = 0.761
* **Layer-15 Probe:** AUROC = 0.821

The internal representation of "impossibility" is only **weakly supported** above a simple arithmetic shortcut baseline. That taught us an important lesson about probe controls—and why we published those caveats explicitly in [`docs/REVIEW_RESPONSE.md`](https://github.com/vlattko/qll/blob/main/docs/REVIEW_RESPONSE.md).

---

## The Statistical Rigor: Freedman–Lane Permutations & CV R²

We didn't just eyeball this. After external adversarial review, we replaced in-sample R² with **Freedman–Lane permutation tests** and **5-fold out-of-sample cross-validated R²**:

* **`A0×A2` G-block:** Reward CV R² was weak and seed-dependent (0.033–0.656), while `lm_loss` CV R² was strong (0.774–0.824).
* **`A1×A3_final`:** Hotspot shifted to deep **Layer 21** (`lm_loss` CV R² = 0.982).
* **Cross-Seed Reproducibility:** Jaccard index for `G-head` `lm_loss` QTLs was **0.522** (*p* = 0.001), showing these forgetting loci are stable across seeds. For `reward`, it was 0.000, indicating reward is far more stochastic or polygenic here.
* **KL Mediation (M0–M3):** `kl_to_base` alone explains R² = 0.8814 of forgetting (leave-one-arm-out CV = 0.8296), rising to 0.9434 (*F* *p* = 1.81×10⁻⁵, LOAO CV = 0.8437) when adding `early_cka`.

![Tests 1-3](https://raw.githubusercontent.com/vlattko/qll/main/results/figures/fig10_tests_1_2_3.png)

---

## Selection-Theory Model Soups & Scaling to Gemma-2-2B

If we know which loci carry reward and which carry forgetting, can **selection theory** build a better **model soup** than naive 50/50 weight averaging? Using a classic Smith–Hazel index:

> *S*<sub>j</sub>(λ) = β̃<sub>R,j</sub> − λ · β̃<sub>L,j</sub>

*(Tip for Substack: you can optionally turn the line above into a `/latex` block with `S_j(\lambda) = \tilde{\beta}_{R,j} - \lambda \tilde{\beta}_{L,j}`.)*

We tested this on untouched prompts (*n* = 384) across `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, and **`Gemma-2-2B` (2.6B params)**:

* **`Qwen2.5-0.5B A1×A3_final`:** Uniform 50/50 soup got 0.3549 acc / 2.5003 loss. QLL Selection (λ = 1.0) jumped to **0.4307 acc / 2.4992 loss** (+0.0758 accuracy, 90% of forgetting removed) by automatically reverting 16/50 memory loci (`L2_mlp`, `L13`, `L21`, `head`).
* **`Qwen2.5-1.5B`:** Uniform 50/50 got 0.4099 / 2.2163; QLL Selection (λ = 1.0) reached **0.4307 / 2.2162**.
* **`Gemma-2-2B` (2.6B):** Forgetting/KL mapped to mid-depth **Layers 12–14** (`kl` CV R² = 0.728, `lm_loss` CV R² = 0.509). Reciprocal transplantation of L12+L14 removed ~17% of LM-loss increase and ~25.5% of KL drift while keeping 96.6% of accuracy, and QLL Selection beat uniform souping (0.3477 vs. 0.3299 at λ = 0.25; 4.8175 loss at λ = 2.0, below base 4.8187).
* *(Clean null check on `SmolLM2-1.7B`: pure GRPO clipped 80% of rollouts at 256 tokens without learning, and QLL correctly reported 0 QTLs.)*

![Selection-Theory Model Soups](https://raw.githubusercontent.com/vlattko/qll/main/results/figures/fig14_selection_soups.png)

---

## Five Explicit Assumptions

To keep us honest, here are the boundaries of QLL:

1. **Modular Additive-Plus-Epistatic Parameterization:** We assume swapping aligned blocks doesn't cause catastrophic collapse (verified: Gate G0/G4 showed `diff = 0.00e+00`).
2. **Independence vs. Linkage:** i.i.d. sampling removes LD to find marginal effects; Markov crossover (*r* = 0.15) models haplotype blocks at the cost of marker correlation.
3. **Common Pretrained Ancestry:** You can only cross checkpoints that share the same initialization (like bi-parental crosses of inbred lines).
4. **Probe-Set Representativeness:** Our probes are on synthetic Countdown tasks. Generalization to open-ended RLHF is untested.
5. **Co-localization ≠ Causation:** QTL mapping finds associations. Only reciprocal transplantation proves causation.

---

## What's Next

LLM fine-tuning creates weight-space populations where forgetting and reward can be mapped—and often decoupled—via surgical locus editing and selection-theory souping.

Three open directions worth testing next:
1. Scaling QLL to larger open-weights reasoning models (35B–70B+).
2. Applying the pipeline to open-ended RLHF datasets beyond synthetic Countdown.
3. Testing whether "heterosis" (hybrid vigor) appears when crossing complementary post-training lines.

The repository, manuscripts, and result tables are public at **[github.com/vlattko/qll](https://github.com/vlattko/qll)** (code under Apache 2.0, manuscripts and data under CC BY 4.0). Check the code, run your own crosses, or open an issue if you try it on another model family.
