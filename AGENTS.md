# QLL Repository Guidelines (`vlattko/qll`)

- **Scope:** Weight-space Quantitative Language Loci (`QLL`) mapping, reciprocal transplantation, representation LD/CKA, and selection-theory model souping.
- **Canonical Results & Caveats:** [`docs/REVIEW_RESPONSE.md`](docs/REVIEW_RESPONSE.md) supersedes any older numbers in [`REPORT.md`](REPORT.md); always cite 5-fold CV $R^2$, Freedman–Lane permutations, fixed `\n\n` + EOS KL masks, and raw numeric probe baselines accurately.
- **Reproducibility:** Keep `data/*.parquet` and `results/arms/` gitignored; verify mosaic identity checks (`mosaic/verify.py`, Gate G0/G4 `diff = 0.00e+00`) before running QTL scans.
