# Data and external artifacts

The public RARE package contains code, configurations, compact result CSV/JSON
files and verification scripts for inspection, verification and supported
re-aggregation. It does not contain raw benchmark datasets or all intermediate
materials required for exact end-to-end replay.

The manuscript-audited experimental snapshot remains
`19d43f0850b3e9b33a45216d2f9c7de98e7c6409`. This update adds only existing
compact derived audit files under `analysis_package/`; it changes no original
experimental artifact and adds no raw data. First-party software licensing
does not confer rights to any benchmark dataset.

## Benchmark sources and redistribution boundary

Obtain raw data independently from the original providers. Public access is
not itself permission to redistribute. Review terms for the particular
version/files obtained; this repository does not offer raw-data mirrors.
In particular, **GAIA raw data must not be redistributed through this
repository**; obtain it from the official source and comply with upstream terms.
No conflicting upstream license statement is adjudicated here.

In the path column, "not defined" means the public code does not establish a
canonical raw-download-to-context placement contract. It is not an instruction
to invent a `data/<benchmark>` path or rename provider files. The processed
input paths actually consumed by replay interfaces are specified below.

Analysis scope A is the locked nine-family panel and its included
family-level, same-evidence, LOFO and secondary-outcome evidence, as mapped in
the existing registries. Scope S is the six-family software-service post-hoc
analysis mentioned in the current manuscript; its existing compact audit
files are now supplied in [analysis_package/](analysis_package/README.md),
separately from the original audited snapshot. A/S entries describe scientific
dependencies, not raw data required for compact verification, which is offline.

| Dataset | Official source | Redistribution status for this package | Raw included? | Expected local raw path after independent download | RARE analyses |
|---|---|---|---|---|---|
| SWaT | [iTrust / SUTD](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/) | No raw redistribution; [provider terms](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/terms-of-usage/) require independent requests and prohibit sharing | No | Not defined by public raw-to-context interface | A; continuous SWaT evidence; excluded from S |
| WADI | [iTrust / SUTD](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/) | Same provider restrictions as SWaT; no raw redistribution | No | Not defined | A; continuous WADI evidence; excluded from S |
| Eadro | [Authors' dataset archive](https://zenodo.org/records/7615394) | Open access is recorded, but redistribution permission was not established in this audit; follow provider terms, no mirror here | No | Not defined | A and S; Eadro evaluation mask additionally required for exact replay |
| GAIA | [CloudWise official dataset](https://github.com/CloudWise-OpenSource/GAIA-DataSet) | No raw redistribution here; obtain from the official source and follow upstream terms; no license conflict adjudication | No | Not defined | A and S; label replacements and evaluation mask additionally required |
| RCAEval | [Benchmark archive](https://zenodo.org/records/14590730) | Archive metadata identifies CC-BY-4.0; any reuse/redistribution must satisfy its terms; no raw redistribution by this package | No | Not defined | A and S; case-based RCA evidence |
| DejaVu | [Authors' dataset archive](https://zenodo.org/records/6955909) | Archive metadata identifies CC-BY-4.0; follow its terms; no raw redistribution by this package | No | Not defined | A and S; case-based RCA evidence |
| PetShop | [Amazon Science](https://github.com/amazon-science/petshop-root-cause-analysis) | Upstream distinguishes CC-BY-4.0 dataset from Apache-2.0 code; follow the dataset terms; no raw redistribution here | No | Not defined | A and S; case-based RCA evidence |
| Nezha | [IntelligentDDS](https://github.com/IntelligentDDS/Nezha) | Upstream software license is not treated as blanket authorization for the specific derived payloads; follow provider terms, no raw mirror here | No | Not defined | A and S; case-based RCA evidence |
| LEMMA-RCA | [Official project and download links](https://lemma-rca.github.io/) | Project identifies CC BY-ND 4.0 for datasets; no derived-context redistribution permission is inferred; no raw mirror here | No | Not defined | A; historical code label LEMMA; excluded from S because the frozen family aggregate mixes IT/OT domains |

Source/metadata observations were checked on 2026-09-06. They do not supersede
upstream terms, grant new rights, or establish rights to derived contexts,
labels, timelines, score exports or model checkpoints.

## Actual processed-input environment variables

These existing names are retained for compatibility. They describe processed
artifacts, not the layout of independently downloaded raw datasets.

| Variable | Meaning | Required by |
|---|---|---|
| `PACE_PYTHON` | Preferred Python executable | optional automatic interpreter selection |
| `PACE_REPLAY_ROOT` | External mirror of `experiments/producers/` containing the original round-relative replay layout | r60/r78/r79 frozen replay |
| `PACE_CONTEXT_ROOT` | Directory containing context NPZ files named by `context_manifest.json` | r52/r66 full same-evidence training |
| `PACE_TIMELINE_ROOT` | Directory containing `<stream_id>.npz` timeline files | r80 evaluation |
| `PACE_SCORE_ROOT` | Writable root for generated model/control score exports | full same-evidence training |
| `PACE_LABEL_FIX_ROOT` | Directory containing the five frozen label/evaluation-mask files below | r60/r78/r79/r80 |
| `PACE_RESULT_ROOT` | Writable output root, separate from released artifacts | replay/full modes |

The public context manifest is `artifacts/manifests/context_manifest.json`.
The following existing provenance values are retained unchanged:

- file SHA-256: `21901e54bcdb6ab2ad3c50a4b3b62df91591cf5a7246c625176994b8d39a2b66`
- declared aggregate SHA-256: `f065ba0c325dbcb184d371c9976699c775bf0bcdaab99330790d2be29f40fda0`
- complete store: 2,030 files; the locked nine-family predicate admits 2,012 files
- admitted context bytes in the audited workspace: 229,028,513

A context is expected at `PACE_CONTEXT_ROOT/<relative_path>` using that
manifest's exact `relative_path`. The manifest is included; its NPZ payloads
are not.

`PACE_LABEL_FIX_ROOT` must contain all five files. The first three replace
GAIA event/root labels; the last two exclude audited GAIA/Eadro evaluation
positions:

```text
gaia__baro__s0.npz
gaia__gvar__s0.npz
gaia__nsigma__s0.npz
gaia_evalmask_v2.npz
eadro_evalmask_v2.npz
```

The original code treated the two masks as optional. The public full-chain
wrapper requires them because their absence materially changes JDR/FPR.
Downloading the original benchmark alone does not provide these audited files.

## Capability-specific placement and limitations

Published-result verification needs no external data. See the
[reproduction guide](docs/REPRODUCTION.md).

The existing replay description calls for roughly 240 MB of curated timelines,
three model score stores retained under legacy names, three control score
stores, baseline calibration stores and the five label-fix files. Preserve
the original round-relative layout under `PACE_REPLAY_ROOT`. No public
download URL for these payloads is asserted: the previously assembled archives
remain restricted and require rights review.

Inspect the existing full-chain interface without executing training:

```bash
python -B scripts/run_experiments.py --mode full --only same_evidence_three_seed --dry-run --json
```

A dry run reports commands and unresolved external inputs; it does not prove
that those inputs are available or that raw-to-result reproduction is possible.

Upstream code revisions and retained license texts are described in
[third_party/README.md](third_party/README.md). Those code provenance records
are not a complete dataset permission ledger. D3R remains external-only.
