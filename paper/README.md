# Manuscript & Supplementary Material (LaTeX Sources and Compiled PDFs)

This directory contains the clean, self-contained LaTeX sources and compiled
PDFs for the final **30-epoch Major Revision R1** manuscript (`INFSOF-D-26-01972`):

- `pdf/RARE_R1_working_manuscript.pdf` — Compiled 17-page main manuscript (Tables 1–6, Figures 1–9).
- `pdf/RARE_R1_supplement.pdf` — Compiled 11-page supplementary material (Sections 1–8, Figure S1, Tables S1–S16).
- `manuscript/` — Flat self-contained LaTeX source tree for `main.tex` containing **only** active `.tex`, `.bib`, `.cls`, `.sty`, `.bst`, `cas-email.jpeg`, and the 9 active figure PDFs.
- `supplement/` — Self-contained LaTeX source tree for `supplement_r1.tex`, `table_s16_companion_outcomes.tex`, and `Figure_S01_gaia_vote_trace.pdf`.

## Compiling from Source

### Using Tectonic (recommended single-command build)

```bash
cd paper/manuscript
tectonic main.tex

cd ../supplement
tectonic supplement_r1.tex
```

### Using pdfLaTeX / XeLaTeX + BibTeX

```bash
cd paper/manuscript
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

cd ../supplement
pdflatex supplement_r1.tex
pdflatex supplement_r1.tex
```

`paper/manuscript/main.bbl` is included as a bibliography fallback alongside
`references.bib`, `pace_newrefs.bib`, and `elsarticle-num.bst`. Standard CAS
dependencies plus `CharisSIL`, `microtype`, `xurl`, `balance`, `algorithm`,
and `algpseudocode` are required under TeX Live / MiKTeX.
