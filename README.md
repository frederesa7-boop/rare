# RARE

**RARE: Reliability-aware ranking exposure for online root-cause analysis via temporal reference agreement**

Reproducibility package accompanying the manuscript prepared for
*Information and Software Technology*.

Authors: Mingyu Yuan, Ji Li, Lan Jin, and Chuanwen Li.

Repository: [frederesa7-boop/rare](https://github.com/frederesa7-boop/rare).

## Audited snapshot and scope

The manuscript-audited experimental snapshot remains
[`19d43f0850b3e9b33a45216d2f9c7de98e7c6409`](https://github.com/frederesa7-boop/rare/tree/19d43f0850b3e9b33a45216d2f9c7de98e7c6409).
Manuscript-audited experimental snapshot: 19d43f0. Subsequent commits contain documentation and availability-packaging updates only and do not alter the audited experimental results.

The added analysis package publishes existing, byte-verified derived audit
files. It does not replace the original snapshot or represent a new experiment.

The public package supports **inspection, verification and supported
re-aggregation of released results**, not complete raw-to-result reproduction.
Obtain raw benchmarks independently from their original providers under their
access and redistribution conditions. Intermediate contexts, frozen score
stores, timelines, labels/evaluation masks and checkpoints needed for exact
end-to-end replay are not all publicly included.

RARE keeps the upstream RCA ranking fixed and exposes it using temporal
reference agreement. Historical compatibility identifiers in code, environment
variables, registries and frozen result files are retained unchanged; they are
not new method variants introduced by this documentation update.

## Start with offline verification

Clone the repository, then follow the [reproduction guide](docs/REPRODUCTION.md)
for environment setup, commands, expected outputs and verification limits.

```bash
git clone https://github.com/frederesa7-boop/rare.git
cd rare
python -B scripts/verify_repository.py --json
python -B scripts/verify_triage_release.py --json
python -B scripts/run_experiments.py --suite all --mode verify --python current --json
```

These checks read existing evidence; they do not train models or run frozen
replay. The standalone full manifest check is important: per-node checks in
the suite do not by themselves compare every expected-result manifest hash.

For command inspection only:

```bash
python -B scripts/run_experiments.py --suite all --dry-run --json
```

The runner's default `auto` mode selects `verify`. Its `main` and
`supplement` suites refer to the included registries, not a guarantee that
every table in a later manuscript revision has a public generation command.
See the [experiment matrix](docs/EXPERIMENT_MATRIX.md).

## Included and external materials

- First-party implementation modules, including the historical `src/pace/`
  path, configurations, producer/evaluator scripts and verification scripts.
- Compact CSV/JSON evidence under `artifacts/published/` and
  `artifacts/expected_results/`, with existing manifests and limitations.
- File inventories, tests, provenance records and third-party license notices.

Raw benchmark telemetry, private intermediate stores, restricted archives,
checkpoints, manuscript LaTeX/PDF files and large result trees are not included.
A manifest describing an external file is not the file itself.

The [analysis package](analysis_package/README.md) supplies the existing
software-service classification, its original SHA-256 manifests, compact
subset results and the two family-level input tables for manuscript Sec. 5.4 /
Supplement Sec. 1.1 (Table S1). These files are a subsequent availability
addition, not files retroactively present at `19d43f0`. See the
[availability-claim mapping](analysis_package/AVAILABILITY_MAP.md).
A complete public main-paper and supplementary table/figure generation chain
is not claimed.

## Important reading

- [DATA.md](DATA.md): official benchmark sources, rights boundaries and external-input placement.
- [Reproduction guide](docs/REPRODUCTION.md): released-result verification and the limited r81 aggregation interface.
- [Known limitations](docs/KNOWN_LIMITATIONS.md): retained scientific/provenance gaps.
- [Result provenance](docs/RESULT_PROVENANCE.md): unchanged historical record; its legacy byte hashes must not be substituted for current public-file hashes.
- [Documentation update and checksum scope](docs/DOCUMENTATION_UPDATE.md): what changed, what did not, and why original inventories are retained.
- [Archival preparation](docs/ARCHIVAL_PREPARATION.md): draft metadata only; no release, tag or DOI has been created by this update.

## Citation

Mingyu Yuan, Ji Li, Lan Jin, and Chuanwen Li,
“RARE: Reliability-aware ranking exposure for online root-cause analysis via
temporal reference agreement,” manuscript prepared for *Information and
Software Technology*, 2026.

```bibtex
@misc{yuan2026rare,
  title  = {RARE: Reliability-aware ranking exposure for online root-cause analysis via temporal reference agreement},
  author = {Yuan, Mingyu and Li, Ji and Jin, Lan and Li, Chuanwen},
  note   = {Manuscript prepared for Information and Software Technology},
  year   = {2026}
}
```

No manuscript or archival DOI is asserted. First-party source licensing remains
as declared in [LICENSE](LICENSE) and [NOTICE](NOTICE); it does not grant rights
to independently obtained benchmark data.
