# Manuscript availability claims and public file mapping

This map covers the availability statements in the RARE manuscript's Code/data
availability section, Sec. 5.4, and Supplement Sec. 1.1 and availability/audit
paragraphs. It is a file-availability audit, not a new scientific validation.
The manuscript is not modified. Original repository links below are pinned
to `19d43f0`; this added directory is a later availability supplement, not
retroactively part of that commit.

| Availability claim | Supplied public file(s) or explicit boundary |
|---|---|
| Audited experimental version is `19d43f0` | [Immutable experimental snapshot](https://github.com/frederesa7-boop/rare/tree/19d43f0850b3e9b33a45216d2f9c7de98e7c6409); original experimental files remain unchanged |
| Code and configurations are supplied | [src/](https://github.com/frederesa7-boop/rare/tree/19d43f0/src), [configs/](https://github.com/frederesa7-boop/rare/tree/19d43f0/configs), [experiments/](https://github.com/frederesa7-boop/rare/tree/19d43f0/experiments), [scripts/](https://github.com/frederesa7-boop/rare/tree/19d43f0/scripts) |
| Compact CSV/JSON results are supplied | [artifacts/published/](https://github.com/frederesa7-boop/rare/tree/19d43f0/artifacts/published), [artifacts/expected_results/triage/](https://github.com/frederesa7-boop/rare/tree/19d43f0/artifacts/expected_results/triage) and the subset files below |
| Verification scripts and hash records are supplied | [verify_repository.py](https://github.com/frederesa7-boop/rare/blob/19d43f0/scripts/verify_repository.py), [verify_triage_release.py](https://github.com/frederesa7-boop/rare/blob/19d43f0/scripts/verify_triage_release.py), [verify_published_results.py](https://github.com/frederesa7-boop/rare/blob/19d43f0/scripts/verify_published_results.py), [original expected-result manifest](https://github.com/frederesa7-boop/rare/blob/19d43f0/artifacts/expected_results/triage/manifest.json), plus this package's [checksums](SHA256SUMS.txt) |
| Sec. 5.4 / Supplement Sec. 1.1 classification is supplied with the analysis package | [benchmark_domain_classification.csv](software_service_subset/benchmark_domain_classification.csv), version `2026-09-03-v1`, SHA-256 `66926f7aede1b4658d198e97a5e228d9c100ed12ab8ddce8224fa08a1d3e1bc8`; [original classification checksum](software_service_subset/benchmark_domain_classification.sha256) |
| Secondary-analysis manifest and software-service subset membership are supplied | [software_service_subset_manifest.sha256](software_service_subset/software_service_subset_manifest.sha256); all five referenced files are present in the same directory; membership is in the classification CSV |
| Supplementary Table S1 compact audit evidence is supplied | [software_service_subset_results.csv](software_service_subset/software_service_subset_results.csv), [software_service_subset_summary.json](software_service_subset/software_service_subset_summary.json), with the original [paired-family input](software_service_subset/paired_family_deltas.csv) and [LOFO input](software_service_subset/lofo_family_scores.csv); no claim of an included S1 LaTeX generator |
| Alternative aggregation summaries remain in the reproducibility package | [aggregation_sensitivity.csv](https://github.com/frederesa7-boop/rare/blob/19d43f0/artifacts/expected_results/triage/aggregation_sensitivity.csv), already public; no duplicate addition |
| Full pairwise rows and corresponding raw audit files remain in the reproducibility package | [paired_statistics.csv](https://github.com/frederesa7-boop/rare/blob/19d43f0/artifacts/expected_results/triage/paired_statistics.csv), [paired_family_deltas.csv](software_service_subset/paired_family_deltas.csv), [branch_disagreement.csv](https://github.com/frederesa7-boop/rare/blob/19d43f0/artifacts/expected_results/triage/branch_disagreement.csv), [window_sensitivity.csv](https://github.com/frederesa7-boop/rare/blob/19d43f0/artifacts/expected_results/triage/window_sensitivity.csv). These are machine-readable derived audit rows, not raw benchmark telemetry |
| Raw benchmarks come from original providers and may have access/redistribution restrictions | [DATA.md at the audited snapshot](https://github.com/frederesa7-boop/rare/blob/19d43f0/DATA.md); [updated provider/terms guide](https://github.com/frederesa7-boop/rare/blob/main/DATA.md). No raw data mirror is provided; no GAIA redistribution right is asserted |
| Public package supports inspection, verification and supported re-aggregation, not necessarily exact raw-to-result reproduction | [Updated reproduction guide](https://github.com/frederesa7-boop/rare/blob/main/docs/REPRODUCTION.md), with actual verification commands and the existing limited r81 interface; no analysis is rerun for this addition |
| Some intermediate contexts, frozen scores, timelines, labels and checkpoints required for exact replay are not publicly included | [Original known limitations](https://github.com/frederesa7-boop/rare/blob/19d43f0/docs/KNOWN_LIMITATIONS.md), [context manifest](https://github.com/frederesa7-boop/rare/blob/19d43f0/artifacts/manifests/context_manifest.json). The manifest is not its external payload; this addition does not fill those intentionally excluded replay dependencies |

The mapping for "raw audit files" above establishes availability of the
machine-readable derived aggregation, pairwise, disagreement and window audit
tables only. It does not establish availability of raw sensor/service
observations, per-timestamp actions, contexts, score stores or checkpoints.
If the manuscript intends that broader meaning, author clarification is still
needed; this packaging update does not silently reinterpret or rewrite the
manuscript claim. Later rerun outputs are excluded.

For a submission stating that the analysis package is supplied, attach the
ZIP generated from this directory as additional supplementary material.
The generated ZIP is not automatically uploaded by this repository update.
The evidence gap for the named classification/manifest is closed by this
availability addition; the explicit incomplete-replay boundary remains.
Historical checksum representation differences are explained in the
[update note](https://github.com/frederesa7-boop/rare/blob/main/docs/DOCUMENTATION_UPDATE.md),
without changing the original provenance records.
