# Status — Recombinant QTL Mapping (`qlm` / `rl-ld-qtl`)

## Current Phase: P6 COMPLETE (All Experiments, Tests 1–3, Track 2, Figures & White Paper Finalized)

| Phase | Gate | Status | Notes |
| :--- | :--- | :--- | :--- |
| P0 | G0 | **PASSED** | `mosaic/verify.py` `0.00e+00` diff across `G-layer` (`26`), `G-block` (`50`), `G-head` (`410`) on Pythia-1B and Qwen2.5-0.5B (`med_loss 2.8574`). |
| P1 | G1 | **PASSED** | Selected `Qwen/Qwen2.5-0.5B` on `cd3_easy` (`0.0723` base -> `0.3848` at 500 GRPO steps, `fmt=0.9980`); `T_acc=0.28` (`T_reward=0.38`). Cross-scale `Qwen/Qwen2.5-1.5B` retained. |
| P2 | G2 | **PASSED** | Completed 3 seeds across `A1`, `A2`, `A3`, `A3_kl04` (`s0`), `A4`, and `A5`; plus Pythia-1B pretraining LD trajectory (`results/pretrain_ld.parquet`, 605 rows). |
| P3 | — | **DONE** | Evaluated all 43 `0.5B` checkpoints (`results/metrics.parquet`, 19,866 rows), `Qwen2.5-1.5B` (`results/metrics_qwen15.parquet`), `strategy_metrics.parquet`, and Test 1 `cka_clean.parquet`. |
| P4 | G4 | **PASSED** | `mosaic/verify.py` passed all 3 granularities (`0.00e+00` diff) for both `A0xA2_s2` (`med_loss=2.8582 <= 3.0033`) and `A1_s0xA3_s0` (`med_loss=2.8697 <= 3.0134`). |
| P5 | — | **DONE** | Phenotyped `3,840` Track 1 mosaics (`A0xA2` 3 seeds, `A1xA3_final`, `A1xA5_final`), `512` Track 2 behavioral honesty mosaics (`A1valxA3val`), and `256` Test 3 Crossover RIL mosaics (`A0xA2_RIL`, `r=0.15`), plus `weight_overlap.json` and `probe_val.json`. |
| P6 | — | **DONE** | Ran `qtl.py` (`1,000` permutations, whole-layer `depth_share_test`, all-pairs Test 2 `epistasis_pairs.parquet`), `extra_approaches.py`, `fig1`–`fig11`, and `REPORT.md`. |
