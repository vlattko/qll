# MDPI *AI* Submission Package

Files prepared for submission to **AI** (MDPI, `https://www.mdpi.com/journal/ai`):

- `main.tex`: Main manuscript using the official `\documentclass[ai,article,submit,oneauthor]{Definitions/mdpi}` template structure.
- `references.bib`: Verified BibTeX bibliography formatted for `Definitions/mdpi` (all 30 references verified for authors, titles, venues/journals, years, DOIs/arXiv IDs).
- `supplementary.tex`: Supplementary Tables S1–S3 and Figures S1–S5.
- `cover_letter.md` / `cover_letter.tex`: Submission cover letter including scope statement, prior-submission confirmation, single-author statement, and MDPI AI disclosure.

## Compiling Locally or on Overleaf

1. Download the official MDPI LaTeX template package from MDPI (`https://www.mdpi.com/authors/latex`) or open the MDPI *AI* template on Overleaf.
2. Place the `Definitions/` directory (`mdpi.cls`, `mdpi.bst`, logos, fonts) inside `paper/mdpi_ai/` (or upload `main.tex`, `references.bib`, `supplementary.tex`, and the referenced `results/figures/fig*.png` files to Overleaf).
3. Update `\address{$^{1}$ \quad ...}` in `main.tex` and `supplementary.tex` (and signature in `cover_letter.*`) if you prefer your institutional affiliation instead of `Independent Researcher, Zagreb, Croatia`.
4. Compile `main.tex` and `supplementary.tex` with `pdflatex` + `bibtex`.
