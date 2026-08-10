# Method to implementation map

| Paper method element | Implementation |
|---|---|
| Normal-reference feature construction | `src/pace/features.py` |
| Multiscale memory and query-conditioned retrieval | `src/pace/memory.py` |
| Gate model | `src/pace/model.py` |
| Calibration and thresholds | `src/pace/calibration.py` |
| Training routines | `src/pace/training.py` |
| NDU, NDU+, event and horizon evaluation | `src/pace/metrics.py`, `r60_deterministic_benchmark.py`, `r74_metric_robustness.py`, `r79_event_horizon_robustness.py` |
| Same-evidence GRU-64/Linear QR | `r52_gru_quantile.py` |
| Same-evidence PACE-labelled score export | `r66_train_2branch.py --mode dual2 --drop local` |
| Same-evidence family-first evaluation | `r80_same_input_fullpanel.py`, `r81_same_evidence_three_seed.py` |
| Subtractive variants | `r70_subtractive_core.py`, `r71_train_subtractive.py`, `r72_subtractive_decision.py` |
| Dataset/backbone evidence contract | `src/rca/evidence_schema.py`, `src/rca/adapters/` |

See the claim-level map at repository root for scope and provenance qualifications.
