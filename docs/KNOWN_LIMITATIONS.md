# Known limitations and variants

These are release facts, not future-work placeholders.

1. **PACE label in the same-evidence experiment.** The PACE-labelled r80 inputs come from directories matching `r66_train_2branch.py --mode dual2 --drop local`. This disables the local expert and leaves the memory expert. The score NPZ metadata records `dual2` and seed but omits `drop=local`; the mapping is inferred from code and directory provenance.
2. **Primary matching snapshot.** The latest paper values (`0.1098` at lambda 0.5) match `r69_memory_main_benchmark` and r81. A coexisting `r60_deterministic_benchmark` workspace directory reports `0.105169`; that workspace variant is deliberately excluded from this package so it cannot be mistaken for current published evidence.
3. **r52 numerical determinism.** Seeds are fixed, but deterministic Torch algorithms and cuDNN determinism were not enabled or recorded. Per-stream failures are caught during training; r80 is the later completeness gate.
4. **r80 hidden data dependencies.** GAIA label replacements and GAIA/Eadro evaluation masks materially affect JDR/FPR. The public wrapper requires all five files even though the old evaluator silently tolerated absent masks.
5. **CPU thread mismatch.** `r75_efficiency_scalability.py` calls `torch.set_num_threads(1)`, while the published environment JSON records two threads. The included numbers are hash-verifiable but a current producer rerun is not labelled canonical.
6. **Alignment evidence.** The manuscript states GAIA `-8` hour and MSDS `+55` step corrections, but the raw alignment producer/artifact is not provenance-closed. Manuscript source files are not distributed in this code repository, so C12 remains provenance-only.
7. **Environment metadata.** Imported Torch and installed package metadata disagree in the audited `aerca_env` roots. Frozen verification is supported; a clean byte-reproducible training lock is not claimed.
8. **Restricted payloads.** Existing 257 MB and 168 MB release candidates are marked restricted and rights-review-required. They are not copied or linked as public downloads.
9. **Original manifests.** The private r81 and paper RESULT manifests contain workstation paths and Git/interpreter state. Public manifests retain their source SHA-256 values and scientific fields but remove machine paths.
10. **Historical test-module collision.** `r52` and `r75` import different historical files under the same module name, `a3e_envelope`. Their upstream tests must run in separate Python processes; collecting them together can reuse `sys.modules` state and report the wrong r75 gate width. This packaging constraint does not change either producer.
