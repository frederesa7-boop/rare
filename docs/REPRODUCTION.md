# TRIAGE reproduction guide

Install the package and its analysis dependencies:

```bash
python -m pip install -e .
```

Run the compact offline checks first:

```bash
python scripts/verify_repository.py
python scripts/verify_published_results.py
python scripts/verify_triage_release.py
python scripts/run_experiments.py --suite main
python scripts/run_experiments.py --suite supplement
python scripts/run_experiments.py --suite all
```

Inspect the exact commands without executing them:

```bash
python scripts/run_experiments.py --suite all --dry-run --json
```

The TRIAGE evidence bundle under `artifacts/expected_results/triage/` covers
the full formal experiment matrix. It contains no raw telemetry, NPZ replay
stores, checkpoints, manuscript source, or PDF. To run a frozen replay, place
the rights-cleared external stores described in `DATA.md` and set the
`PACE_REPLAY_ROOT`, `PACE_CONTEXT_ROOT`, `PACE_TIMELINE_ROOT`,
`PACE_SCORE_ROOT`, `PACE_LABEL_FIX_ROOT`, and `PACE_RESULT_ROOT` variables.

No event or root labels are consumed while calibrating the gate. Replay code
computes Historical, Global, and Local actions chronologically, applies the
common-alpha 2-of-3 rule, and joins outcomes only after the action tensor is
immutable.

For an audit trail, compare each artifact hash with
`artifacts/expected_results/triage/manifest.json` and review the provenance
and limitations documents before interpreting any number as prospective
performance.
