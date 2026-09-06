# Post-hoc software-service subset audit

These are the existing audit materials for manuscript Sec. 5.4 / Supplement
Sec. 1.1 and Supplementary Table S1. Classification version: `2026-09-03-v1`.
Classification CSV SHA-256:
`66926f7aede1b4658d198e97a5e228d9c100ed12ab8ddce8224fa08a1d3e1bc8`.
That is the CSV's hash, not the hash of the `.sha256` manifest itself.

Included families: Eadro, GAIA, RCAEval, DejaVu, PetShop, Nezha.
Excluded families: SWaT, WADI, LEMMA-RCA. The primary evaluation remains the
full nine-family panel. Domain membership and reasons are in the classification
CSV. The JSON preserves the existing record's statements about the historical
analysis process; packaging checks alone do not independently establish them.

## Individual inclusion decisions

The seven previously identified candidate files are the following seven files;
there is no separate additional seven-file set. Each is included for an
explicit availability claim or the original manifest's dependency closure.

| File | Content | Inclusion reason / public-safety assessment |
|---|---|---|
| [benchmark_domain_classification.csv](benchmark_domain_classification.csv) | Nine benchmark domain classifications, source links and membership reasons | Explicitly supplied classification/version/hash claim; author-created metadata, no raw telemetry |
| [benchmark_domain_classification.sha256](benchmark_domain_classification.sha256) | Original single-file checksum | Exact manuscript classification identity; hash metadata only |
| [software_service_subset_manifest.sha256](software_service_subset_manifest.sha256) | Original manifest referencing five files | Supplies the secondary-analysis manifest and closes its references; hash metadata only |
| [software_service_subset_results.csv](software_service_subset_results.csv) | 36 method/price/evidence-type result rows | Existing compact Table S1 evidence and comparator audit; no raw benchmark observations |
| [software_service_subset_summary.json](software_service_subset_summary.json) | Four existing summaries, membership, scope and input hashes | Existing subset summary/traceability record; no new calculated results |
| [paired_family_deltas.csv](paired_family_deltas.csv) | 144 family-level paired rows | Referenced primary-envelope input and full pairwise audit rows; aggregate JDR/FPR/NDU and deltas, no telemetry |
| [lofo_family_scores.csv](lofo_family_scores.csv) | 162 held-out-family/method/price rows | Referenced LOFO input; selected operating points and aggregate metrics, not per-event or per-timestamp score-store payloads |

All seven files were copied byte-for-byte from existing submission-analysis
materials. The two input tables are placed alongside the other files because
the original manifest names basenames, not `frozen_inputs/` paths. No manifest
content, row, result, header, method label or line ending is rewritten.
Legacy `TRIAGE`, `triage_` and `Reference Agreement Gate` labels are preserved
where present in these historical files; the accompanying manuscript title is
RARE, not a newly renamed numerical result series.

## Original-file inventory

| File | Bytes | SHA-256 |
|---|---:|---|
| `benchmark_domain_classification.csv` | 2459 | `66926f7aede1b4658d198e97a5e228d9c100ed12ab8ddce8224fa08a1d3e1bc8` |
| `benchmark_domain_classification.sha256` | 102 | `0adf9aa6b4a7d80a300e4ecec4b56791373c79b0c9605cd8ab11020b053a4632` |
| `software_service_subset_manifest.sha256` | 492 | `ba08ac79fd432a094ced5523170fa36ee92f9a87582008d9a4af118d00e9de9d` |
| `software_service_subset_results.csv` | 11408 | `6bd43499bf9313daf9cca84008926d32e3bc6cae91ba1d6c0f002616137039ca` |
| `software_service_subset_summary.json` | 2563 | `e3cf05e65bfaf2e29a818c4b6bdcca3eed3156bb5cac954bc82e38eb73236d76` |
| `paired_family_deltas.csv` | 28173 | `5497b3f336aec1a5773a4e34961cf4a003884e2c3d373b50513848748d4951be` |
| `lofo_family_scores.csv` | 13206 | `48631b89843c9cbb65c91c59c246564b7e4fb71bdc5e2aeeac180a8dcec3d506` |

See [verification commands](../README.md). No aggregation or table-generation
script is introduced. The existing audits for aggregation sensitivity,
paired statistics, branch disagreement and window sensitivity are already
public at the audited commit and are [linked, not duplicated](../AVAILABILITY_MAP.md).
Later rerun reports, raw benchmarks, contexts, score stores and checkpoints
are not candidates for this availability-only addition.
