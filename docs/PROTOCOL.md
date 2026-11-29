# Recombinant QTL Mapping of RL Fine-Tuning Effects in LLMs

Nov 29, 2026 · @Vlatko

## Purpose and hypotheses

The project tests whether RL fine-tuning erases structure in a language model's shallow layers. The claim comes from a debate on a Dwarkesh Patel podcast episode. It says that when the RL strategy differs from what earlier fine-tuning taught, RL overwrites the shallow layers.

The method borrows from quantitative genetics. Modules act as loci. Activation correlation stands in for linkage disequilibrium. Hybrid models built from two parent checkpoints form a recombinant inbred line (RIL) population, which supports QTL mapping of reward and forgetting along depth.

| ID | Hypothesis | Supported if |
| --- | --- | --- |
| H1 | RL after SFT wipes shallow layers when strategies differ | Shallow-layer CKA to parent drops, shallow probe transfer drops, shallow Meff shifts, and forgetting QTL concentrate in shallow loci. Every effect must exceed the SFT-only strategy-change control (A5). |
| H0 | RL updates are sparse and not biased toward shallow layers | None of the H1 signals beyond controls. Expected outcome. |
| H2 | Forgetting tracks KL to base, whatever the depth | Forgetting is fit by KL across all arms, and layer metrics add no explained variance. |
| H3 | The RL-modified subnetwork is reproducible | QTL locus sets overlap across seeds more than the permutation null. |

| Genetics term | Model analogue |
| --- | --- |
| Locus | Module, at three granularities (whole layer, attention or MLP block, single head) |
| Allele | Parent of origin, P\_a (base or SFT) or P\_b (RL child of P\_a) |
| Genotype | Binary vector of module origins in one hybrid |
| RIL population | 256 random mosaic models per cross |
| Phenotype | Task reward, held-out LM loss, KL to P\_a |
| Physical distance | Layer depth, and token position |
| LD and LD decay | Activation correlation (CKA between layers, autocorrelation across positions) as a function of distance |
| Meff | Effective number of independent features per layer, from the eigenspectrum of the activation correlation matrix |
| LOD threshold | Per-locus score with a genome-wide permutation threshold |

Shallow layers are defined as layers 0 to floor(L/4) − 1. For Pythia-1B (16 layers), that is layers 0 to 3.

## Prior evidence

Published work predicts H0. A null result is likely, and it is still worth reporting. The new contribution is the recombinant mapping method, not the verdict.

| Source | Finding | Bearing |
| --- | --- | --- |
| [Shenfeld, Pari, Agrawal, RL's Razor (ICLR 2026)](https://arxiv.org/abs/2509.04259) | RL forgets less than SFT at matched new-task accuracy. Forgetting is predicted by the KL between the fine-tuned and base policy, measured on the new task. | Motivates arms compared at matched accuracy, KL logging, and H2. |
| [Mukherjee, Yuan, Hakkani-Tur, Peng, RL Finetunes Small Subnetworks (NeurIPS 2025)](https://arxiv.org/abs/2505.11711) | RL updates 5 to 30% of parameters. Subnetworks overlap across seeds, data and algorithms more than chance. Updates are nearly full-rank. | Sparse deltas make mosaics plausible. Overlap predicts H3. |
| Dwarkesh Patel podcast | Debate claim that shallow layers get wiped during fine-tuning. | Episode and speakers not yet identified. See Open questions. |

Code for the subnetwork paper is at [github.com/SagnikMukherjee/sparsity\_in\_rl](https://github.com/SagnikMukherjee/sparsity_in_rl). Reuse its parameter-change measurement for comparability.

## Scope and autonomy

The agent runs phases P0 to P6 unattended on two GB10 machines. It stops only at the escalation points in Decision rules.

| In scope | Out of scope |
| --- | --- |
| Open-weight models of 1.5B parameters or less | Models above 1.5B |
| Full fine-tuning (SFT and GRPO) | LoRA or adapters, which confound layer locality |
| Synthetic verifiable tasks, with Countdown first | Human preference data and reward models |
| Mosaic construction by weight swapping, with no training | Training mosaics |
| Representation metrics, probes and QTL statistics | Pretraining from scratch (a later phase, needs approval) |
| Writing results, figures and REPORT.md in the repo | Publishing, posting or contacting anyone |

**Compute.** Two GB10 machines with 128 GB unified memory each. Machine 1 trains. Machine 2 computes metrics and evaluates mosaics in parallel.

**Autonomy.** The agent may tune hyperparameters within the ranges in the spec, pick task fallbacks in the listed order, and choose probe implementation details. Every such choice goes in DECISIONS.md with its reason. Anything else that changes the design is escalated.

**Reporting.** The agent updates STATUS.md after each phase in caveman-docs style. Each entry gives the phase, the gate result with its numbers, wall-clock time used, and the next step. Code that has not been run is labelled as a draft.

## Research plan

There are seven phases, run in order. Each phase ends at a gate. A failed gate triggers its fallback. A fallback that also fails stops the run and escalates.

1. **P0 Setup and smoke test.** Build the environment and repo skeleton. Load Pythia-1B-deduped. Run 50 GRPO steps and 50 SFT steps end to end, with checkpoint saving and the metric pipeline on one checkpoint.
   - Gate G0: all scripts run, and checkpoints reload with identical outputs.
2. **P1 Task calibration.** Generate the Countdown data. Measure base accuracy. Run short GRPO and SFT sweeps over the hyperparameter ranges in the spec.
   - Gate G1: base accuracy is between 5% and 60%, and GRPO gains at least 10 points absolute within 300 steps.
   - Fallback order: Countdown with 3 numbers, then modular arithmetic, then Pythia-1.4B, then Qwen2.5-0.5B. Qwen has no pretraining checkpoints, so the analysis of how the structure formed is lost. Log this in DECISIONS.md.
   - Set the matched-accuracy target T as base accuracy + 20 points, or the highest level both SFT and RL reach, whichever is lower.
3. **P2 Training arms.** Train arms A1 to A5 with 3 seeds each. Save checkpoints every 50 RL steps and every 100 SFT steps. Mark the first checkpoint at or above T as the matched checkpoint. Continue to the full step budget for over-training curves.
   - Gate G2: every arm reaches T within 2 points on at least 2 of 3 seeds. If not, compare arms at matched KL instead, and log the switch.
4. **P3 Representation metrics.** Compute every metric in the spec for every checkpoint, layer and seed. Produce per-layer curves by arm.
   - Deliverable: a first reading of H1, H0 and H2 in STATUS.md, with numbers.
5. **P4 Mosaic validity.** Build the cross P\_a = SFT and P\_b = SFT-then-RL (A3) at the matched checkpoint. Run verify.py, then build 32 random mosaics at each granularity.
   - Gate G4: the all-P\_a and all-P\_b genotypes reproduce their parents' logits exactly, and median mosaic LM loss is at most 1.05 times the worse parent's loss.
   - Fallback: drop to coarser granularity. If even whole-layer mosaics fail, replace binary origin with interpolation weight alpha in {0, 0.5, 1} per locus.
6. **P5 QTL scan.** Run 256 mosaics per cross and granularity, for the crosses base x A2 and SFT x A3, across 3 seeds. Run the single-locus scan, the multi-locus model, the epistasis scan and the depth-share test.
   - Deliverable: QTL maps by depth, and H1 and H3 verdicts with p-values.
7. **P6 Report.** Write REPORT.md with figures, verdicts for H0 to H3, and limitations, then stop.

## Technical spec

All values below are defaults. The agent may change values inside the stated ranges and logs each change in DECISIONS.md.

### Stack

Python 3.11, PyTorch, transformers, TRL (GRPOTrainer, SFTTrainer), datasets, accelerate, numpy, scipy, statsmodels, scikit-learn and spaCy. Results are stored as parquet. Experiment tracking needs no external service.

### Models

| Role | Model | Notes |
| --- | --- | --- |
| Primary | EleutherAI/pythia-1b-deduped | 16 layers, d\_model 2048, 8 heads. Pretraining checkpoints are available. |
| Fast iteration | EleutherAI/pythia-410m-deduped | 24 layers, d\_model 1024, 16 heads. Use for P0 and debugging. |
| Replication | OLMo 2 1B (allenai) | Run only after P5 succeeds on Pythia. |
| Fallback | Qwen2.5-0.5B | Use only if G1 fails on Pythia. |

Verify the architecture numbers from each model config at load time, and record them in STATUS.md.

### Task

Countdown. Each prompt gives 4 integers from 1 to 99 and a target from 10 to 999. The model must output an arithmetic expression that uses each number at most once. Reward is 1.0 if the expression is valid and equals the target, plus 0.1 for correct answer formatting, otherwise 0.

The data are 20,000 generated training problems and 1,000 held-out eval problems. All are guaranteed solvable by a brute-force solver, with fixed seeds.

Two solution styles create a strategy conflict.

- **Style A**: the solver's full search trace, then the answer. This is long and exhaustive.
- **Style B**: a direct answer with at most 2 lines of reasoning.

### Arms

| Arm | Start | Training | Purpose |
| --- | --- | --- | --- |
| A0 | Base | None | Reference |
| A1 | Base | SFT on style A | SFT control |
| A2 | Base | GRPO, correctness reward | RL without prior SFT |
| A3 | A1 | GRPO, correctness reward with a length penalty of −0.002 per token over 64 | The podcast scenario, where RL pushes away from the strategy SFT taught |
| A4 | Base | SFT on A2's own correct samples | Separates on-policy data from the RL objective |
| A5 | A1 | SFT on style B | Strategy change without RL. This is the key control for H1. |

Each arm runs with 3 seeds (0, 1, 2).

### Training defaults

| Setting | GRPO | SFT |
| --- | --- | --- |
| Learning rate | 1e-6 (range 5e-7 to 5e-6) | 1e-5 (range 5e-6 to 3e-5) |
| Batch | 64 prompts, group size 8 | 64 sequences |
| Max completion length | 256 tokens | 512 tokens |
| KL coefficient | 0.0, with an ablation at 0.04 on A3 seed 0 | Not applicable |
| Step budget | 1,000 | 3 epochs |
| Checkpoint interval | 50 steps | 100 steps |
| Precision | bf16 | bf16 |

### Probe set

The probe set is fixed once in P0 and reused for every checkpoint. It contains 2,000 sequences of 256 tokens from the Pile validation split, which matches Pythia's pretraining distribution, plus 500 Countdown eval prompts. Store the token ids in data/probe\_set.pt.

### Metrics

Compute each metric per checkpoint, and per layer where marked. Activations are the residual stream after each block.

| Metric | Definition | Per layer |
| --- | --- | --- |
| Task reward | Mean reward on 1,000 eval prompts with greedy decoding | No |
| LM loss | Mean token loss on the Pile part of the probe set. This is the forgetting measure. | No |
| KL to parent | Mean token KL(fine-tuned, parent) on completions sampled from the fine-tuned model for task prompts | No |
| Weight change | Relative Frobenius norm of delta W, and the fraction of entries changed by more than 1e-5 relative, per module | Yes |
| Same-layer CKA | Linear CKA between parent and checkpoint activations at layer l | Yes |
| Depth LD decay | CKA between layer l and layer l+k within one model, for k = 1 to 8, fitted to exp(−k/lambda). Report lambda per model. | Yes |
| Positional autocorrelation | Mean cosine similarity of centered residuals at positions t and t+d, for d = 1 to 64, fitted to a decay rate | Yes |
| Meff | Li and Ji (2005) effective number from the eigenvalues of the activation correlation matrix, plus the participation ratio | Yes |
| Probe transfer | Linear probes trained on base activations for current token (top 1,000 tokens), previous token, position bucket and spaCy POS tag, then evaluated frozen on checkpoint activations | Yes |
| Probe capacity | The same probes retrained on checkpoint activations | Yes |

Read the probes together. If transfer drops but capacity holds, the information was rotated. If both drop, it was destroyed. Only destruction counts as wiping for H1.

### Mosaic construction

A cross pairs a parent P\_a with its RL child P\_b. Mosaics are built by copying weights, with no training.

| Granularity | Loci for Pythia-1B |
| --- | --- |
| G-layer | 16 transformer layers, plus embedding and final norm with unembedding = 18 |
| G-block | Attention and MLP separately per layer, plus 2 = 34 |
| G-head | 8 heads per layer, plus 1 MLP per layer, plus 2 = 146 |

Genotypes are drawn independently, with each locus from P\_b at probability 0.5. Each mosaic's genotype is stored as a bitstring.

Pythia stores Q, K and V in one fused query\_key\_value matrix. Head slicing must follow the GPT-NeoX layout. Head h's output projection columns move together with its QKV rows. LayerNorm parameters travel with their block. verify.py must show that the all-P\_a and all-P\_b genotypes reproduce parent logits with a maximum absolute difference below 1e-4.

Each mosaic gets three phenotypes. They are task reward on 500 eval prompts, LM loss on 200 probe sequences, and KL to P\_a on 200 task prompts.

### Statistics

1. Single-locus scan. For each locus, regress the phenotype on that locus's genotype, with the total P\_b fraction as a covariate. Score each locus as LOD.
2. Threshold. Use 1,000 permutations of phenotypes against genotypes, and take the 95th percentile of the genome-wide maximum LOD (Churchill and Doerge 1994).
3. Multi-locus. Fit a ridge regression on all loci together, as in GBLUP. Report additive variance explained and per-locus effects.
4. Epistasis. Run a two-locus interaction scan on the top 20 loci, with a permutation threshold.
5. Depth-share test for H1. Compare the share of forgetting variance explained by shallow loci against the share expected from their locus count. Get the p-value from 1,000 permutations of layer labels.
6. Reproducibility for H3. Compute the Jaccard overlap of significant locus sets across seeds, against a null of random sets of the same size.

### Repo layout

```
rl-ld-qtl/
  configs/arms/*.yaml
  configs/metrics.yaml
  data/countdown_gen.py
  data/probe_set.py
  train/sft.py
  train/grpo.py
  metrics/{cka,autocorr,meff,probes,weights,kl}.py
  mosaic/build.py
  mosaic/verify.py
  mosaic/phenotype.py
  analysis/qtl.py
  analysis/plots.py
  results/
  STATUS.md
  DECISIONS.md
  REPORT.md
```

### Output schemas

| File | Columns |
| --- | --- |
| results/metrics.parquet | arm, seed, step, matched (bool), layer (null if global), metric, value |
| results/mosaics.parquet | cross, granularity, seed, mosaic\_id, genotype (bitstring), reward, lm\_loss, kl |
| results/qtl.parquet | cross, granularity, seed, phenotype, locus, layer, lod, effect, threshold, significant |

### Required figures

- Same-layer CKA by layer, one line per arm, at the matched checkpoint
- Probe transfer and capacity by layer, per arm
- Depth LD decay lambda and Meff by layer, per arm
- Forgetting against KL across all arms and checkpoints (H2)
- LOD by locus along depth, with the threshold line, per cross and phenotype
- Epistasis heatmap for the top 20 loci

## Decision rules

The agent acts alone unless one of the stop conditions below fires. When one fires, it writes the reason and the evidence to STATUS.md and waits.

| Situation | Action |
| --- | --- |
| A gate fails and its fallback succeeds | Continue. Log it in DECISIONS.md. |
| A gate fails and every fallback fails | Stop. Escalate to Vlatko. |
| A change to hypotheses, arms, the primary model or the task family is needed | Stop. Escalate. |
| P3 shows an H1 signal beyond A5 at any shallow layer | Continue to P4, and flag it at the top of STATUS.md |
| Projected total wall-clock time exceeds 14 days | Stop. Escalate with the projection. |
| Disk use goes above 80% | Delete non-matched intermediate checkpoints, keeping every 200th step. Log it. |
| A result contradicts a sanity check (for example, an all-P\_a mosaic differs from P\_a) | Stop work on that phase. Debug it before running anything that depends on it. |
| Network access beyond pip and the Hugging Face Hub | Not allowed |

To accept H1, three things must hold. The depth-share test gives p < 0.01. The probe pattern shows destruction, not rotation. The effect is larger in A3 than in A5 on at least 2 of 3 seeds. Anything weaker is reported as not supported.

## Risks

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Pythia-1B cannot learn Countdown under RL | No RL signal to map | Follow the G1 fallback order |
| Mosaics break because modules co-adapt | Phenotype variance reflects breakage, not QTL | Gate G4, coarser granularity, interpolation fallback |
| CKA is insensitive to small changes | A real shallow effect is missed | Probe transfer and weight-change metrics cover it |
| SFT and RL never reach the same accuracy | Unfair arm comparison | Compare at matched KL (G2 fallback) |
| Multiple testing at G-head (146 loci) | False QTL | Genome-wide permutation threshold |
| Neuron order is arbitrary | LD against neuron index means nothing | Distance is only depth or token position, by design |

## Open questions

- [ ] Which Dwarkesh Patel episode was it, and who made the shallow-layer claim? Vlatko to provide.
- [ ] Is 14 days the right wall-clock cap?
- [ ] What is the target venue (arXiv preprint, or an ML or genetics workshop)?
- [ ] Should a later phase pretrain a 100M to 300M model with dense checkpoints, to map how LD structure forms?
- [ ] Where does the repo live, and which GitHub account owns it?

## Sources

- [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259)
- [Reinforcement Learning Finetunes Small Subnetworks in Large Language Models](https://arxiv.org/abs/2505.11711)
- Churchill and Doerge (1994), empirical threshold values for quantitative trait mapping, Genetics 138:963–971. Cited from memory, not opened.
- Li and Ji (2005), adjusting multiple testing in multilocus analyses using the eigenvalues of a correlation matrix, Heredity 95:221–227. Cited from memory, not opened.
