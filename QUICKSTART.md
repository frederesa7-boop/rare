# Quick start

For the current RARE documentation, start with
[the reproduction guide](docs/REPRODUCTION.md). The audited experimental
snapshot remains `19d43f0850b3e9b33a45216d2f9c7de98e7c6409`; public verification
does not imply exact raw-to-result replay. Run the standalone full manifest
check described in that guide in addition to individual suite checks.

Use an existing Python 3.11 environment when it already satisfies the dependencies. The runner checks `PACE_PYTHON`, the current interpreter, and mamba environments named `aerca_env`; duplicate mamba roots are probed by executable path.

```bash
python scripts/run_experiments.py --help
python scripts/run_experiments.py --list
python scripts/run_experiments.py --dry-run
python scripts/run_experiments.py
```

The last command verifies the main-paper evidence only. To verify the separate supplement inventory:

```bash
python scripts/run_experiments.py --suite supplement
python scripts/run_experiments.py --suite all
```

Inspect the complete three-seed same-evidence training/evaluation chain without
starting it:

```bash
python scripts/run_experiments.py --mode full \
  --only same_evidence_three_seed --dry-run
```

The selected experiment uses `full`; any verify-only protocol dependency stays
in `verify` mode. The ten scientific training/evaluation steps are expanded by
`scripts/run_same_evidence_full.py`.

Select an interpreter explicitly when needed:

```bash
python scripts/run_experiments.py --python current
python scripts/run_experiments.py --python /path/to/python
python scripts/run_experiments.py --mamba-env aerca_env
```

Fallback environment creation is optional:

```bash
mamba env create -f environment.yml
mamba run -n pace-3seed python scripts/run_experiments.py
```

Before any replay or full run, follow [DATA.md](DATA.md). A missing external root is an error, not a skipped experiment.
