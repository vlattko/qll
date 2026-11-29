# Status — Recombinant QTL Mapping (`qlm` / `rl-ld-qtl`)

## Current Phase: P5 (Mosaic Phenotyping & QTL Mapping — Running on Both GB10s)

| Phase | Gate | Status | Notes |
| :--- | :--- | :--- | :--- |
| P0 | G0 | **PASSED** | `mosaic/verify.py` `0.00e+00` diff across `G-layer` (`26`), `G-block` (`50`), `G-head` (`410`) on Pythia-1B and Qwen2.5-0.5B (`med_loss 2.8574`). |
| P1 | G1 | **PASSED** | Selected `Qwen/Qwen2.5-0.5B` on `cd3_easy` (`0.0723` base -> `0.3848` at 500 GRPO steps, `fmt=0.9980`); `T_acc=0.28` (`T_reward=0.38`). Cross-scale `Qwen/Qwen2.5-1.5B` retained. |
| P2 | G2 | **PASSED** | Completed 3 seeds across `A1`, `A2`, `A3`, `A3_kl04` (`s0`), `A4`, and `A5`; plus Pythia-1B pretraining LD trajectory (`results/pretrain_ld.parquet`, 605 rows). |
| P3 | — | **DONE** | Evaluated all 43 `0.5B` checkpoints (`results/metrics.parquet`, 19,866 rows) + `Qwen2.5-1.5B` (`results/metrics_qwen15.parquet`, 1,076 rows) on `n-eval 512`. |
| P4 | G4 | **PASSED** | `mosaic/verify.py` passed all 3 granularities (`0.00e+00` diff) for both `A0xA2_s2` (`med_loss=2.8582 <= 3.0033`) and `A1_s0xA3_s0` (`med_loss=2.8697 <= 3.0134`). |
| P5 | — | **IN_PROGRESS** | Evaluating `4,608` mosaics (`A0xA2`, `A1xA3` × `3` seeds × `G-layer, G-block, G-head` × `256`) across `HDC4EU1` and `HDC4EU2` + `weight_overlap.py`. |
| P6 | — | PENDING | Merge `mosaics.parquet`, run `analysis/qtl.py` (`1,000` permutations), `extra_approaches.py`, `fig1`–`fig9`, and finalize `REPORT.md`. |
