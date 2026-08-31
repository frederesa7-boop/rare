# Legacy compatibility experiment-to-code map

The latest TRIAGE/TNSM experiment-to-artifact contract is maintained separately
in `configs/triage_experiments.json` and `docs/EXPERIMENT_MATRIX.md`; the table
below is retained for backward-compatible verification of the inherited
producer chain. Its immutable paths and method labels continue to use `PACE`
where required by the frozen evidence.

The current manuscript is the claim authority; its source files are not distributed in this code repository. `configs/experiments.json` is the machine-readable version of this table.

| Claim | Paper evidence | Runner node(s) | Real producer -> evaluator | Evidence level |
|---|---|---|---|---|
| C01 | Main methodology; supplement protocol audit | `panel_protocol`, `supp_protocol_audit` | context/timeline manifests -> `r60_deterministic_benchmark.py` | frozen replay / verify |
| C02 | Main active-NDU curve and operating points | `primary_ndu`, `supp_primary_tables` | three seed score stores -> `r60_deterministic_benchmark.py`; current matching snapshot is `r69_memory_main_benchmark` | frozen replay / verify |
| C03 | Main breadth/stability figure; supplement family table | `breadth_stability`, `supp_primary_tables` | r60 family-first outputs | frozen replay / verify |
| C04 | Main Top-1 and LOFO statements | `top1_lofo`, `supp_top1_lofo` | `r78_ndu_topk_sensitivity.py` -> r60 helpers; LOFO from r60 | frozen replay / verify |
| C05 | Main NDU+/EDU+ robustness | `metric_robustness`, `supp_metric_tables` | final r60 curves -> `r74_metric_robustness.py` | frozen replay / verify |
| C06 | Main HEDU+ figure; supplement H=5/10/20 table | `event_horizon`, `supp_horizon_tables` | `r79_event_horizon_robustness.py` | frozen replay / verify |
| C07 | Main same-evidence active NDU | `same_evidence_three_seed` | `r52_gru_quantile.py` and `r66_train_2branch.py --mode dual2 --drop local` -> `r80_same_input_fullpanel.py` -> `r81_same_evidence_three_seed.py` | full / frozen aggregate / verify |
| C08 | Supplement same-evidence NDU+ | `supp_same_evidence_active_plus` | same C07 chain | full via main node / verify |
| C09 | Main and supplement subtractive ablations | `subtractive_ablation`, `supp_ablation_tables` | `r70_subtractive_core.py` + `r71_train_subtractive.py` -> `r72_subtractive_decision.py` using unchanged r60 evaluator | full external / verify |
| C10 | CPU parameters/latency | `cpu_efficiency`, `supp_efficiency_table` | `r75_efficiency_scalability.py` | verify only; thread gap |
| C11 | Invalid-score and independent replay audits | `supp_protocol_audit`, `supp_horizon_tables`, `supp_availability_audit` | r79/r80 RUN records and r81 audit | verify |
| C12 | GAIA/MSDS alignment corrections | `supp_alignment_audit` | producer/raw audit not bundled; documented in `docs/KNOWN_LIMITATIONS.md` | provenance-only known gap |

## Method modules

- Gate model, calibration, memory, features, and training: `src/pace/`.
- RCA evidence schema, adapters, statistical rankers, and learned exporters: `src/rca/`.
- Comparator adapters: `src/baselines/`.
- Paper-specific scientific producers: `experiments/producers/`.

The scientific producer filenames are retained so published commands remain recognizable. The public package changes only r26/r60 path resolution to use repository/environment roots; original and packaged hashes are recorded separately.
