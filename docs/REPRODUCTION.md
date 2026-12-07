# Step-by-Step Reproduction & Verification Guide

## 1. Environment Setup

Python `3.11+` is required (tested on Python `3.11.15`). Install the core offline dependencies:

```bash
pip install -r requirements.txt
```

Exact locked versions verified for clean-room numerical execution are recorded in [`requirements.lock.txt`](../requirements.lock.txt). PyTorch (`torch>=2.2,<3`) is only required for `src/rare/encoder.py`, `src/rare/training.py`, and `scripts/benchmark_runtime.py`.

## 2. Full Offline Verification Commands

Run from the repository root:

```bash
# Step A: Repository checksums, FILE_INVENTORY.csv, archive SHA-256s, and hygiene checks
python -B -X utf8 scripts/verify_repository.py --json

# Step B: Main Manuscript suite (Tables 2-6, Figures 3-9)
python -B -X utf8 scripts/reproduce_main.py

# Step C: Supplementary Material suite (Tables S1-S16, Figure 6b, Power/MDE, Screening)
python -B -X utf8 scripts/reproduce_supplement.py

# Step D: Isolated clean-room verification of all 4 standalone ZIP archives
python -B -X utf8 scripts/verify_all_archives.py

# Step E: Core library, causality, 10-rule, metric, and compliance unit tests
python -B -X utf8 -m unittest discover -s tests -v
```

Or run Steps B–D in one command:

```bash
python -B -X utf8 scripts/reproduce_all.py
```

## 3. CPU Latency Microbenchmark (Optional, Requires PyTorch)

```bash
python -B -X utf8 scripts/benchmark_runtime.py
```

## 4. Compiling the Manuscript & Supplement LaTeX Sources

See [`paper/README.md`](../paper/README.md) for single-command `tectonic` and standard `pdflatex` + `bibtex` commands covering both the 17-page main manuscript (`paper/manuscript/main.tex`) and 11-page supplementary material (`paper/supplement/supplement_r1.tex`).

## 5. Regenerating Inventory After Local Edits

If you modify files locally, regenerate `FILE_INVENTORY.csv` and `SHA256SUMS.txt` with:

```bash
python -B -X utf8 scripts/generate_inventory.py
```
