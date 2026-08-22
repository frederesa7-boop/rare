# TRIAGE experiment matrix

The authoritative machine-readable registry is
[`configs/triage_experiments.json`](../configs/triage_experiments.json). Every
formal result in the latest main paper or supplement maps to one registry node,
one lightweight expected artifact, and one verification command.

| Stage | Coverage |
|---|---|
| `main` | lambda=0.5 primary active NDU, lambda=1 headline, exact-root NDU@1, NDU+/EDU+, HEDU+ horizons, LOFO fixed operating point, reference controls, same-evidence controls |
| `supplement` | full lambda=1 matrices, all-baseline secondary outcomes, paired inference, aggregation/Pareto, leave-one-family-out, reference disagreement, window sensitivity, calibration/configuration/backbone audits, loss/failure diagnostics, ablations, CPU cost |
| `all` | dependency-ordered union of the two stages; shared expected files are checked once per command invocation |

Formal operating settings are seeds 42/43/44, nine families, 24 alpha levels,
and alarm prices 0.2/0.5/1.0. Actions are frozen before labels are joined;
the Local buffer and all historical references are past-only.

The compact artifacts are verification evidence, not a replacement for raw
data. `verify` is deterministic and offline. `replay` and `full` require
external, rights-cleared context/timeline/score stores and fail closed when
those inputs are absent.

The inherited `PACE` registry nodes remain available for backward-compatible
verification of the previous code-only release. Nodes whose IDs start with
`triage_` and the files under `artifacts/expected_results/triage/` are the
authoritative mappings for the latest TRIAGE paper.
