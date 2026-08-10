# Paper source

This directory is the minimal dependency closure copied byte-for-byte from the latest three-seed paper ZIP. Build `main.tex` first. `supplement.tex` directly inputs `main.bbl`, so that generated bibliography file is intentionally tracked as a required build dependency.

Auxiliary files (`aux`, `log`, `fls`, `fdb_latexmk`, `out`, rendered manuscript PDFs) are excluded. Referenced empirical PDF figures are tracked and are not ignored by the repository policy.
