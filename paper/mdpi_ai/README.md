# MDPI *AI* Submission Package

Files prepared for submission to **AI** (MDPI, `https://www.mdpi.com/journal/ai`):

- `main.docx` (and LaTeX source `main.tex`): Main manuscript formatted for single-author submission (`Vlatko Galic`), including embedded figures, academic tables, full CRediT roles, data availability, MDPI AI acknowledgment, and 31 sequentially numbered verified references.
- `supplementary.docx` (and `supplementary.tex`): Supplementary Tables S1–S3 and embedded Figures S1–S5.
- `cover_letter.docx` (and `cover_letter.md` / `cover_letter.tex`): Editorial Board cover letter including scope, originality confirmation, single-author statement, and MDPI AI disclosure.
- `references.bib` and `build_docx.py`: Verified BibTeX bibliography and reproducible `.docx` generator script.

## Compiling Locally or on Overleaf

1. Download the official MDPI LaTeX template package from MDPI (`https://www.mdpi.com/authors/latex`) or open the MDPI *AI* template on Overleaf.
2. Place the `Definitions/` directory (`mdpi.cls`, `mdpi.bst`, logos, fonts) inside `paper/mdpi_ai/` (or upload `main.tex`, `references.bib`, `supplementary.tex`, and the referenced `results/figures/fig*.png` files to Overleaf).
3. Update `\address{$^{1}$ \quad ...}` in `main.tex` and `supplementary.tex` (and signature in `cover_letter.*`) if you prefer your institutional affiliation instead of `Independent Researcher, Zagreb, Croatia`.
4. Compile `main.tex` and `supplementary.tex` with `pdflatex` + `bibtex`.
