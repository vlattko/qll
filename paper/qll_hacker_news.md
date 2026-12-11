# Hacker News Draft — QLL (Quantitative Language Loci)

## Title Options

- **Show HN:** `Show HN: QLL – Treating LLM checkpoints as inbred lines to map and revert RL forgetting`
- **Alt (Research):** `Quantitative Language Loci: Causal weight-space genetics for RL fine-tuning`

---

## Opening Comment (Author Post)

Hi HN — I'm a quantitative geneticist who works on ML/scientific computing, and I wanted to share a small experimental repo where I borrowed **Recombinant Inbred Line (RIL) QTL mapping** and **reciprocal transplantation** from plant breeding to dissect what reinforcement learning (GRPO) actually changes inside LLM weights.

Repo (Apache 2.0 code / CC BY 4.0 manuscripts & data): https://github.com/vlattko/qll  
Short writeup & origin story: `paper/qll_substack.md` | Preprint: `paper/qll_arxiv.pdf` | Adversarial review fixes: `docs/REVIEW_RESPONSE.md`

### The idea
People often debate whether RL fine-tuning "wipes shallow layers" or causes something akin to **linkage drag** (where selecting for task reward drags along pretraining forgetting in linked weights). Instead of only probing activations or averaging checkpoints 50/50, if two checkpoints share the same pretrained base (like two inbred lines from one founder), you can cross them layer-by-layer or MLP/attention-block-by-block into hundreds/thousands of "recombinant mosaics," score each mosaic for task reward, held-out Pile LM loss (forgetting), and KL drift, and run Freedman–Lane QTL permutation scans with 5-fold CV.

More importantly: co-localization in a scan doesn't prove causation. So we ran **reciprocal transplantation** on untouched prompts (`n = 384`):
- **Rescue:** Take the RL child and revert *only* the suspect forgetting loci back to the base/SFT parent.
- **Transfer:** Take the base/SFT parent and transplant *only* those suspect loci from the RL child.

### Main results (after external review fixes in `docs/REVIEW_RESPONSE.md`)
1. **Shallow representations are not wiped:** After stripping token-0 outlier activations, shallow-layer clean CKA to base stays `> 0.999` across every arm (`Qwen2.5-0.5B`).
2. **Causal linkage drag is refuted at the suspect loci:**
   - Pure GRPO (`A0×A2`, `Qwen2.5-0.5B`, 3 seeds): reverting L2+L3 MLPs removes **45–60%** of pretraining LM-loss increase with no drop in task accuracy (`0.273–0.287` vs `0.253–0.297` child); transferring L2+L3 alone gives almost no task gain (`0.096–0.102` vs `0.078` base).
   - SFT-then-GRPO (`A1×A3`): reverting **a single MLP (Layer 21)** removes **~78%** of LM-loss increase (`2.5028 -> 2.4997` vs `2.4988` SFT) while keeping accuracy intact (`0.367` vs `0.370`); transferring L21 alone reproduces ~60% of the loss increase with zero accuracy gain (`0.287`).
   - Neuron-aligned subdivision of L2/L3 shows forgetting concentrates in specific intermediate-neuron blocks (e.g., L2 chunk 1 `[608:1216]` has `r = +0.795` with KL and `+0.626` with LM loss).
3. **Cross-architecture checks (`Qwen2.5-1.5B`, `Gemma-2-2B`, `SmolLM2-1.7B`):**
   - `Qwen2.5-1.5B` also localizes KL to L2–L3 MLPs (`kl` CV $R^2 = 0.892$).
   - `Gemma-2-2B` (`2.6B`) shifts forgetting/KL to mid-depth **Layers 12–14** (`kl` CV $R^2 = 0.728$); Rescue removes ~17% of LM-loss increase and ~25.5% of KL drift while keeping 96.6% of accuracy.
   - `SmolLM2-1.7B` (null check where pure GRPO clipped 80% of rollouts and failed to learn) yields `0` QTLs (`lm_loss` CV $R^2 = -0.047$).
4. **Selection-Theory Model Soups beat uniform 50/50 souping:** Using a classic Smith–Hazel selection index ($S_j(\lambda) = \tilde{\beta}_{R,j} - \lambda \tilde{\beta}_{L,j}$) to revert forgetting loci while keeping reward loci outperforms 50/50 averaging on held-out prompts across `0.5B`, `1.5B`, and `Gemma-2-2B` (e.g. `Qwen2.5-0.5B A1×A3`: `0.4307` acc / `2.4992` loss vs `0.3549 / 2.5003` uniform).

### Caveats / what's NOT proven
- Everything here is on **0.5B–2.6B** models and synthetic **Countdown** arithmetic/honesty tasks—generalization to 70B+ models and open-ended RLHF isn't shown yet.
- In our Track 2 honesty experiment (`63.5% -> 0%` honesty under conflicting RL, QTL at Layer 13), a raw numeric-input baseline already got `AUROC = 0.761` vs `0.821` for the Layer-15 probe—so I downgraded the earlier "internal honesty is preserved" claim in `docs/REVIEW_RESPONSE.md`.

Would love feedback from folks working on model merging (TIES/DARE/task arithmetic), mechanistic interpretability, or RL post-training—especially whether anyone has tried block-level selection indices on larger reasoning models.
