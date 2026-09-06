# Documentation and availability-packaging update: 2026-09-06

## Snapshot preservation

The manuscript-audited experimental snapshot is unchanged:
`19d43f0850b3e9b33a45216d2f9c7de98e7c6409`, Git tree
`a991fb89cc26a0c5bdd28670c5455b915a38e5c7`.
This normal descendant commit is not a new audited experimental version.

Documentation and citation metadata are revised. Seven existing compact
derived audit files are copied byte-for-byte into `analysis_package/`.
No original code, configuration, result CSV/JSON, experimental manifest,
verification script or scientific provenance hash is modified. No experiment,
frozen replay or re-aggregation is run. The manuscript is not edited.
No tag, release, archival deposit or DOI is created by this update.

The CFF keeps the inherited software version `2.0.0`; it does not create that
Git tag. The unverified historical release-date field is omitted from the new
CFF, not replaced with a guessed date. The manuscript is described as prepared
for IST, not as accepted or published. No DOI is assigned.

## Original inventories remain historical

`FILE_INVENTORY.csv` and `SHA256SUMS.txt` are retained byte-for-byte from
`19d43f0`, including their original documentation entries. They describe that
snapshot, not this update's complete file tree. Applying the
old whole-repository checksums to revised documentation will show expected
documentation mismatches. New documentation and analysis-package files are not
covered by those old lists. The Git commit/diff identifies changes separately.

Existing experimental manifests and checksums are unchanged and remain
usable for the unchanged scientific artifacts. Do not run an experimental
manifest updater to hide differences or substitute a current hash into an
unexplained historical provenance claim. The new `analysis_package/SHA256SUMS.txt`
covers that directory, excluding itself. A future whole-repository archive
still needs a separately identified current inventory and owner review.

## Findings that are not silently repaired

- `docs/RESULT_PROVENANCE.md` is preserved exactly. A local read-only search
  located source copies matching all six questioned result-file hash records;
  their text matches the public files after CRLF-to-LF normalization. No files
  were normalized or replaced. This explains byte differences, not every
  historical scientific-process claim. The affected paths under
  `artifacts/published/` are `same_evidence_three_seed/macro_summary.csv`,
  `same_evidence_three_seed/family_values.csv`,
  `same_evidence_three_seed/three_seed_summary.csv`,
  `event_horizon/macro_summary.csv`, `event_horizon/by_family.csv`, and
  `primary/pace_training_seed_summary.csv`. Use the original provenance hashes
  for the CRLF source copies and the unchanged public manifests for LF public
  files; no historical provenance/hash is overwritten.
- The classification CSV with version `2026-09-03-v1` and manuscript-specified
  SHA-256 was found in local submission packages. Both original manifests and
  all five referenced files are now supplied byte-for-byte in
  [analysis_package/](../analysis_package/README.md). These are the seven
  previously identified candidates, not seven additional payloads. See the
  [per-file inclusion decisions](../analysis_package/software_service_subset/README.md).
- Compact aggregation, paired-statistics, disagreement and window audit CSVs
  are already public and are linked without duplication. The
  [availability map](../analysis_package/AVAILABILITY_MAP.md) identifies these
  derived audit rows; they are not raw benchmark telemetry. Later rerun outputs,
  contexts, score stores and checkpoints are excluded.
- GAIA raw data are not redistributed here. DATA.md directs readers to the
  official provider and upstream terms without deciding the license conflict.
- CPU thread, alignment provenance, inferred score-store mapping and external
  payload gaps in `KNOWN_LIMITATIONS.md` remain unchanged.

The local report distinguishes checked byte identity and observed file content
from unverified scientific, licensing and historical-process claims.
