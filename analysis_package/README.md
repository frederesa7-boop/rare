# RARE reproducibility analysis package

RARE: Reliability-aware ranking exposure for online root-cause analysis via
temporal reference agreement

Authors: Mingyu Yuan, Ji Li, Lan Jin, and Chuanwen Li.

This compact supplement supplies existing derived files for the post-hoc
software-service subset audit in manuscript Sec. 5.4 / Supplement Sec. 1.1
(Supplementary Table S1). It is an availability-packaging addition dated
2026-09-06, not a new experiment or replacement of the manuscript-audited
experimental snapshot `19d43f0850b3e9b33a45216d2f9c7de98e7c6409`.

The full nine-family panel remains the primary evaluation. No training,
operating-point search, statistical test or re-aggregation was performed to
prepare this package. The seven original audit files are byte-identical to the
located submission-analysis copies. Historical field and method names are
retained; no numerical result is edited or recomputed.

## Contents and scope

- [software_service_subset/README.md](software_service_subset/README.md):
  classification, original manifests, compact results and two input tables;
  individual inclusion decisions and file hashes.
- [AVAILABILITY_MAP.md](AVAILABILITY_MAP.md): manuscript availability claims
  mapped to this package and the original public repository.
- [SHA256SUMS.txt](SHA256SUMS.txt): checksums for all package files except itself.

This directory can be supplied as `RARE_Reproducibility_Analysis_Package.zip`
as additional supplementary material. The ZIP is only this directory, not the
entire code repository; original code and audit artifacts are linked to their
immutable audited commit. Uploading it to the submission system remains a
separate author action. No DOI or formal release is asserted.

No raw benchmark data, intermediate contexts, per-timestamp frozen score
stores, timelines, labels/masks or checkpoints are included. Family-level
`lofo_family_scores.csv` contains compact evaluation metrics, not a model
score store. This package supports inspection and byte verification; the
public repository supports only its documented re-aggregation interfaces,
not guaranteed exact raw-to-result replay or a complete LaTeX build chain.
No new dataset redistribution permission is asserted; obtain raw data from
the official providers under upstream terms, including GAIA.

## Verify without running an analysis

Run the following from `analysis_package/`. It reads files and checks hashes;
it does not calculate experimental metrics. Expected: 10 `OK` entries for
the package manifest, one for the classification manifest and five for the
subset manifest. New package checksums do not replace root historical hashes.

With GNU sha256sum (POSIX):

```bash
sha256sum --check SHA256SUMS.txt
cd software_service_subset
sha256sum --check benchmark_domain_classification.sha256
sha256sum --check software_service_subset_manifest.sha256
```

Native PowerShell alternative, from `analysis_package/`:

```powershell
foreach ($manifest in @('SHA256SUMS.txt', 'software_service_subset/benchmark_domain_classification.sha256', 'software_service_subset/software_service_subset_manifest.sha256')) {
    $base = Split-Path -Parent (Resolve-Path -LiteralPath $manifest).Path
    foreach ($line in Get-Content -LiteralPath $manifest) {
        if ($line -notmatch '^([0-9a-f]{64})  (.+)$') { throw "Invalid checksum entry: $line" }
        $expected = $Matches[1]
        $name = $Matches[2]
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $base $name)).Hash.ToLowerInvariant()
        if ($actual -ne $expected) { throw "SHA-256 mismatch: $name" }
        Write-Output "OK $name"
    }
}
```

These original files must not be resaved with different line endings or CSV
formatting. Hash equality is a byte-integrity check, not proof of scientific
correctness or of the historical order of analytical decisions.
