# Reproducibility contract

## Default contract

`python scripts/run_experiments.py` executes the `main` suite in `auto` mode. `auto` resolves to `verify`, checks frozen file hashes and scientific invariants, and never starts training. `supplement` is a separate explicit suite; `all` is the union.

## Three evidence levels

1. **Full rerun from contexts.** Available for the same-evidence chain. The wrapper runs the real ten-step DAG: r52 and r66 for seeds 42/43/44, r80 for each seed, then r81. r66 is invoked with `--mode dual2 --drop local`, matching the score directories used by the paper.
2. **Frozen-cache reevaluation.** r60, r74, r78, and r79 can reevaluate when the original round-relative replay payload is mounted. These payloads are not public Git content.
3. **Published-result verification.** Compact evidence hashes, scopes, manuscript tokens, and aggregation identities are checked locally. Alignment C12 and CPU C10 carry explicit provenance/configuration gaps.

The runner exits nonzero before execution if a selected capability is unavailable or a required input is missing. A successful `verify` status never means raw-data training was rerun.

## Environment

The audited runs used Python 3.11.15 and NumPy 2.4.4. Both local `aerca_env` installations can import NumPy, pandas, SciPy, PyYAML, Torch, pytest, scikit-learn, and matplotlib. The environment has a Torch metadata inconsistency: package metadata and imported Torch report different versions. It is suitable for frozen verification but is not presented as a clean training lock.

`environment.yml` and `requirements.txt` are fallbacks. Reusing a satisfying environment is preferred; the runner reports the exact interpreter selected.

## Determinism

r81 aggregation and all included hash checks are deterministic. r52 seeds its models but does not enable deterministic Torch/CUDA/cuDNN algorithms and catches per-stream training failures; r80 later enforces exact 2,012-stream coverage. Full retraining is therefore protocol-reproducible but is not promised to be byte-identical.

## Verification commands

```bash
python -B -m pytest -q -p no:cacheprovider
python -B -m compileall -q scripts src experiments
python scripts/run_experiments.py --suite main
python scripts/run_experiments.py --suite supplement
python scripts/verify_repository.py
```
