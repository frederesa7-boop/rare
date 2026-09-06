# Archival preparation (draft only)

No archive has been uploaded and no tag, release or DOI has been created by
this documentation and availability-packaging update. Archival publication and selection of the release target
require the owner's later confirmation.

## Metadata worksheet

| Field | Prepared value / boundary |
|---|---|
| Title | RARE: Reliability-aware ranking exposure for online root-cause analysis via temporal reference agreement |
| Authors, in order | Mingyu Yuan; Ji Li; Lan Jin; Chuanwen Li |
| Description | Code, configurations, compact result CSV/JSON artifacts and verification scripts accompanying the manuscript prepared for Information and Software Technology. Supports inspection, verification and supported re-aggregation, not complete raw-to-result reproduction. Raw benchmarks come from original providers; intermediate contexts, frozen scores, timelines, labels/masks and checkpoints are not all publicly included. |
| Keywords | online root-cause analysis; ranking exposure; temporal reference agreement; software reliability; reproducibility package; artifact verification |
| Audited experimental snapshot | 19d43f0850b3e9b33a45216d2f9c7de98e7c6409 |
| Version | Existing software metadata says 2.0.0; v1.0-ist-submission is only a proposed archival release label, not a created tag or replacement package version |
| License | First-party source: Apache-2.0 as already declared in LICENSE/NOTICE. Third-party materials retain their notices; software licensing does not extend to benchmark datasets. Confirm archive-wide rights before deposit. |
| Related manuscript | Same title and authors; prepared for Information and Software Technology; no acceptance or publication assertion |
| Manuscript DOI / archive DOI / release date | Not supplied; do not invent values |

Proposed repository description, not applied to GitHub:

> RARE reproducibility package for IST: code, configurations and compact result artifacts for inspection, verification and supported re-aggregation; exact raw-to-result replay is not fully included.

## Release target decision (not executed)

- A release advertised as the original manuscript-audited snapshot should
  point to `19d43f0`; it cannot also claim to contain these later documents.
- A release including this documentation and analysis-package update must identify its new commit
  separately and retain `19d43f0` as the inherited experimental snapshot.
  Experimental byte identity must be checked before such a release.
- Do not move/rewrite the old commit, mutate results, rename frozen method
  labels or treat new documentation as new experimental auditing.
- The subset availability addition and existing audit-row paths are mapped in
  [analysis_package/AVAILABILITY_MAP.md](../analysis_package/AVAILABILITY_MAP.md).
  Confirm the exact release inventory and archive-wide rights before deposit. The
  preserved LICENSE also lacks the standard Apache text's closing application
  appendix; this update has not changed its text or the chosen license.

See [DOCUMENTATION_UPDATE.md](DOCUMENTATION_UPDATE.md) for the deliberately
retained historical checksums and [REPRODUCTION.md](REPRODUCTION.md) for scope.

## Later DOI workflow

Choose a long-term archive only after the owner approves the exact package.
For Zenodo, link the GitHub account, enable the intended repository, then
publish the confirmed GitHub release. Enabling the integration causes future
releases to be ingested automatically, so do not enable it as an incidental
documentation step. After processing, inspect the actual archived file list,
authors, title, version, license and assigned DOI. Follow the official
[repository-enabling guide](https://help.zenodo.org/docs/github/enable-repository/)
and [release-archiving guide](https://help.zenodo.org/docs/github/archive-software/github-upload/).

If both CITATION.cff and .zenodo.json exist, Zenodo uses .zenodo.json rather
than merging them. Keep reviewed metadata consistent; see the
[official CFF guide](https://help.zenodo.org/docs/github/describe-software/citation-file/).
An archive of the old commit will contain the old citation file, so check its
record metadata explicitly. This worksheet is not an automatically consumed
Zenodo upload file.

Mendeley Data is an alternative manual deposit route: create a draft containing
the approved compact package with file descriptions, enter the metadata and
rights, review eligibility and publish to obtain its DOI. Do not automatically
deposit the same already-DOI-assigned package a second time. Its current
[FAQ](https://data.mendeley.com/faq) includes restrictions on already-published
datasets and on AI-generated/AI-verified data; the authors must independently
verify scientific accuracy and eligibility. This documentation audit is not
such an independent scientific validation.

Only an actual assigned archival DOI may later be added to the manuscript and
citation metadata. Keep the version-specific DOI, release tag and package
commit distinct from the original audited experimental commit. Do not upload
restricted raw data or unreviewed intermediate payloads.
