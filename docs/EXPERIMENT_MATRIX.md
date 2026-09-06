# RARE included experiment registry

The machine-readable registry inherited from the audited snapshot is
[`configs/triage_experiments.json`](../configs/triage_experiments.json).
It maps the included compact evidence to verification nodes. It is not proof
that every result in a later manuscript revision has a public generation chain.

| Stage | Included registry coverage |
|---|---|
| `main` | Primary active NDU, exact-root and secondary-outcome summaries, event horizons, LOFO fixed operating point, reference controls, same-evidence evidence |
| `supplement` | Lambda=1 matrices, all-baseline secondary outcomes, paired inference, aggregation/Pareto, leave-one-family-out, reference disagreement, window sensitivity, calibration/backbone audits, loss/failure diagnostics, ablations, CPU cost |
| `all` | Dependency-ordered union, including inherited compatibility nodes |

The registry retains its original seeds, family names, operating grids,
method labels and paths. No configuration, result or verification logic was
changed by this documentation update.

`verify` uses public compact evidence; `replay` and `full` require external
rights-cleared contexts/timelines/scores/labels and are not complete public
raw replay. See [REPRODUCTION.md](REPRODUCTION.md) for exact commands and
the distinction between node checks and full manifest comparison.

The inherited `PACE` nodes, `triage_` IDs and
`artifacts/expected_results/triage/` paths are compatibility identifiers.
They have deliberately not been renamed.

The six-family software-service classification and Supplementary Table S1
audit materials are supplied separately in
[analysis_package/](../analysis_package/README.md). They are not new nodes in
the unchanged registry; verify their original manifests as described there.
The registry is not an all-paper LaTeX table/figure build system.
