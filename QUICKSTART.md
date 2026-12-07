# Quick Start

All numerical verification and curve recomputation for the **RARE IST R1 (30-epoch primary)** manuscript and supplementary material run offline on Python 3.11+ without raw benchmark datasets or GPU hardware.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

(Optional: install `torch>=2.2,<3` only if you want to run the PyTorch Historical Context MQ encoder or `scripts/benchmark_runtime.py`.)

## 2. Inspect and run the experiment suites

```bash
# List all 11 registered experiment nodes (5 main + 6 supplement)
python -B -X utf8 scripts/run_experiments.py --list

# Preview exact commands without running
python -B -X utf8 scripts/run_experiments.py --suite all --dry-run

# Verify Main Manuscript experiments (Tables 1-6, Figures 1-9)
python -B -X utf8 scripts/reproduce_main.py

# Verify Supplementary Material experiments (Tables S1-S16, Figure S1)
python -B -X utf8 scripts/reproduce_supplement.py

# Run complete suite + all 4 standalone clean-room archive verifiers
python -B -X utf8 scripts/reproduce_all.py
```

## 3. Run single experiment nodes or JSON output

```bash
python -B -X utf8 scripts/run_experiments.py --only main_01_primary_cost_grid --json
python -B -X utf8 scripts/run_experiments.py --suite supplement --json
```

## 4. Repository integrity and unit tests

```bash
python -B -X utf8 scripts/verify_repository.py --json
python -B -X utf8 -m unittest discover -s tests -v
```

For raw dataset acquisition and optional local end-to-end replay, see [DATA.md](DATA.md) and [docs/DATA_AND_THIRD_PARTY_SCOPE.md](docs/DATA_AND_THIRD_PARTY_SCOPE.md).
