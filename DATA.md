# Data and external artifacts

No raw dataset, NPZ replay store, model, or restricted archive is committed here. Compact CSV/JSON evidence under `artifacts/published/` is included solely for published-result verification.

## Environment variables

| Variable | Meaning | Required by |
|---|---|---|
| `PACE_PYTHON` | Preferred Python executable | optional automatic environment selection |
| `PACE_REPLAY_ROOT` | External mirror of `experiments/producers/` containing the original round-relative replay layout | r60/r78/r79 frozen replay |
| `PACE_CONTEXT_ROOT` | Directory containing context NPZ files named by `context_manifest.json` | r52/r66 full same-evidence training |
| `PACE_TIMELINE_ROOT` | Directory containing `<stream_id>.npz` timeline files | r80 evaluation |
| `PACE_SCORE_ROOT` | Writable root for generated TRIAGE/control score exports (legacy environment-variable name) | full same-evidence training |
| `PACE_LABEL_FIX_ROOT` | Directory containing the five frozen label/evaluation-mask files below | r60/r78/r79/r80 |
| `PACE_RESULT_ROOT` | Writable output root | replay/full modes |

The public context manifest is `artifacts/manifests/context_manifest.json`:

- file SHA-256: `21901e54bcdb6ab2ad3c50a4b3b62df91591cf5a7246c625176994b8d39a2b66`
- declared aggregate SHA-256: `f065ba0c325dbcb184d371c9976699c775bf0bcdaab99330790d2be29f40fda0`
- complete store: 2,030 files; the locked nine-family predicate admits 2,012 files
- admitted context bytes in the audited workspace: 229,028,513

`PACE_LABEL_FIX_ROOT` must contain all five files. The first three replace GAIA event/root labels; the last two exclude audited GAIA/Eadro evaluation positions:

```text
gaia__baro__s0.npz
gaia__gvar__s0.npz
gaia__nsigma__s0.npz
gaia_evalmask_v2.npz
eadro_evalmask_v2.npz
```

The original code treated the two masks as optional. The public full-chain wrapper requires them because their absence materially changes JDR/FPR.

## Capability-specific placement

Published verification needs no external data.

Frozen replay needs roughly 240 MB of curated timelines, three TRIAGE score stores retained under legacy-compatible names, three control score stores, baseline calibration stores, and the five label-fix files. Preserve the original round-relative layout under `PACE_REPLAY_ROOT`; `--dry-run` reports each selected command and target output. No public download URL is asserted because the only existing archives are marked restricted and rights-review-required.

The same-evidence full chain uses the standard layout above and can be inspected without training:

```bash
python scripts/run_same_evidence_full.py \
  --contexts "$PACE_CONTEXT_ROOT" \
  --timeline "$PACE_TIMELINE_ROOT" \
  --scores "$PACE_SCORE_ROOT" \
  --label-fix "$PACE_LABEL_FIX_ROOT" \
  --out "$PACE_RESULT_ROOT/same_evidence_full" \
  --dry-run --json
```

Dataset licences and upstream code revisions are summarized under `third_party/`. D3R remains external-only because redistribution rights are unknown.
