# docs/PLATO_KEY_AND_SELECTION_SOUP.md

## 1. Overview: Plato's Key and the QLL Flank

**Plato's Key** (Hazy Research, Nov 25, 2026; authors Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré) demonstrates that independently trained LLMs share a rotated/scaled representation space. By applying an orthogonal Procrustes rotation and a single global scale factor, hidden states from a donor LLM can be mapped into a recipient LLM. This technique achieves a median **41%** factual recall transfer (vs. 55% native baseline), with chained rotations retaining **99%** of performance and 256 principal components retaining **74%**. It also reveals "Dark Memories"—facts stored internally but suppressed from surfacing—which can be recovered (~**18%** latent facts) by feeding a rotated donor key without retraining.

**QLL Flanking Strategy:**
While Plato's Key operates in **activation space** at inference time to recover latent knowledge via Procrustes rotation, QLL operates in **weight space**. QLL maps parameter blocks carrying pretraining memory versus task reward and employs **selection theory** (Smith–Hazel index) to permanently rescue memory loci in model weights. This approach avoids inference-time adapters, focusing instead on permanent weight editing to balance reward optimization against catastrophic forgetting.

## 2. Pinpointed Memory Loci

QLL identifies specific parameter blocks ("loci") responsible for pretraining memory retention versus task-specific reward learning. The following table details identified loci and those reverted by Smith–Hazel selection ($\lambda=1.0$).

| Cross / Model | Identified Memory Loci | Details & Metrics |
| :--- | :--- | :--- |
| **A0xA2**<br>(Qwen2.5-0.5B, pure GRPO) | **L2–L3 MLPs**<br>**L2 Chunk 1** | `loci=[6,8]` carry **45–60%** of `lm_loss` forgetting.<br>Neuron-aligned subdivision pinpoints **L2 Chunk 1 (`[608:1216]`)** with $r=+0.7950$ (KL) and $+0.6255$ (`lm_loss`). |
| **A1xA3_final**<br>(SFT-then-GRPO) | **Layer 21 MLP** | `locus 44` carries ~**78%** of pretraining forgetting with zero reward contribution.<br>`lm_loss` CV $R^2=0.982$. |
| **A1valxA3val** | **Layer 13** | `locus 28` maps `value_adherence`, distinct from shallow L1–3 forgetting loci. |
| **A0xA2_gemma2**<br>(Gemma-2-2B, 2.6B GRPO) | **Layer 12–14 MLPs**<br>(`loci=[25,26,30]`) | `kl` CV $R^2=0.728$ (`L12 MLP` `LOD=5.26`), `lm_loss` CV $R^2=0.509$ (`L14 MLP` `LOD=3.44`).<br>Reciprocal transplant `rescue` removes ~17% of `lm_loss` increase and ~25.5% of KL drift while retaining 96.6% of accuracy (`0.2943` vs `0.3047`). |

**Loci Reverted by Smith–Hazel ($\lambda=1.0$):**
*   **A1xA3_final s0:** Automatically reverts **16/50** memory loci, including `L2_mlp`, `L13_attn/mlp`, `L21_attn/mlp`, and `head`.
*   **A0xA2_15B s0 (Qwen2.5-1.5B):** Reverts **26/58** loci, including `L0_attn/mlp`, `L2_attn`, and `L10_mlp–L19_mlp`.

## 3. Selection-Theory Model Soups vs. Uniform 50/50 Soups

QLL uses the Smith–Hazel Index $S_j(\lambda) = \tilde{\beta}_{R,j} - \lambda \tilde{\beta}_{L,j}$ on untouched prompts `[128:512]` to select model weights. Below are results across 5 completed crosses, comparing Uniform 50/50 Soups against QLL Continuous or Discrete selection.

| Cross / Model | Method | Accuracy | Loss ($lm\_loss$) | Delta (Acc / Loss) |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-0.5B A0xA2 s0** | Uniform 50/50 | `0.3109` | `2.4870` | - |
| | QLL Continuous ($\lambda=0.5$) | **`0.3318`** | **`2.4866`** | **+0.0209 / -0.0004** |
| **Qwen2.5-0.5B A0xA2 s1** | Uniform 50/50 | `0.3292` | `2.4868` | - |
| | QLL Discrete ($\lambda=1.0$) | **`0.3448`** | **`2.4865`** | **+0.0156 / -0.0003** |
| | *Note:* $\lambda=2.0$ yields `0.3370 / 2.4863` (zero net forgetting vs base `2.4863`). | | | |
| **Qwen2.5-0.5B A0xA2 s2** | Uniform 50/50 | `0.3214` | `2.4869` | - |
| | QLL Discrete ($\lambda=1.0$) | **`0.3552`** | **`2.4864`** | **+0.0338 / -0.0005** |
| **Qwen2.5-0.5B A1xA3_final s0** | Uniform 50/50 | `0.3549` | `2.5003` | - |
| | QLL Discrete ($\lambda=1.0$) | **`0.4307`** | **`2.4992`** | **+0.0758 / -0.0011** |
| **Qwen2.5-1.5B A0xA2_15B s0** | Uniform 50/50 | `0.4099` | `2.2163` | - |
| | QLL Discrete ($\lambda=1.0$) | **`0.4307`** | **`2.2162`** | **+0.0208 / -0.0001** |
| **Gemma-2-2B A0xA2_gemma2 s0** | Uniform 50/50 | `0.3299` | `4.8248` | - |
| | QLL Discrete ($\lambda=0.25$) | **`0.3477`** | `4.8255` | **+0.0178 / +0.0007** |
| | QLL Discrete ($\lambda=2.0$) | `0.3057` | **`4.8175`** | -0.0242 / **-0.0073** (below `parent_a` `4.8187`) |

## 4. Cross-Family Transfer Feasibility (`Qwen 27B -> Gemma 2B`) & Caveats

*   **Direct Weight Addition/Swapping Across Families Breaks:** Adding raw weights or task vectors ($\Delta W$) from `Qwen 27B` into `Gemma-2-2B` is infeasible due to incompatible tensor shapes (`hidden_size`/`intermediate_size`/`vocab`) and unaligned residual coordinate bases (the exact reason Plato's Key requires an orthogonal Procrustes rotation $R$ in activation space).
*   **Feasible QLL Bridge:** Use QLL on `Gemma-2-2B` to pinpoint memory loci (`L12–L14`) to freeze, then distill `Qwen 27B` teacher signals (or Plato's-Key-rotated hidden states) into a `Gemma-2-2B` $\Delta W$ restricted to the remaining non-forgetting loci before Selection-Index souping.
*   **Null Check (`SmolLM2-1.7B`):** Pure GRPO (`250` steps without SFT) clipped 80% of rollouts at 256 tokens and failed to improve over base (`0.2404 -> 0.2401`), and QLL cleanly detected `0` reward/loss QTLs (`lm_loss CV R² = -0.047`).
*   **Task Scope:** Results are derived from the synthetic **Countdown** task across `0.5B`, `1.5B`, `1.7B`, and `2.6B` models.
