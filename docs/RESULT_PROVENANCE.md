# Result provenance

## Same-evidence three-seed lock

- context manifest file: `21901e54...d39a2b66`
- manifest aggregate: `f065ba0c...40fda0`
- upstream r52: `a09364cb...925ac8`
- upstream r80: `f760a024...8bbe3d`
- upstream r81: `c9996c18...003d5b4`
- aggregate macro CSV: `4c7618a8...1f236c`
- aggregate family CSV: `484c249f...26ecd2b`
- aggregate three-seed CSV: `6dd603ed...a57e3829`

Seed-42 `by_family.csv`, `macro_summary.csv`, and `family_curves.csv` match the frozen r80 reference byte-for-byte; maximum macro absolute error is zero. The included sanitized `coverage.json` files remove only absolute baseline-directory keys and preserve the completeness fields consumed by r81.

## HEDU+ lock

`r79_event_horizon_robustness.py` reports 2,012 units, nine families, seeds 42/43/44, horizons 5/10/20, and 68 safe no-fire PACE exports. Hashes:

- macro: `5fcce592...cf1e7`
- family: `9a9d5b99...f9d24a09`

## Primary active NDU

The current paper-matching `pace_training_seed_summary.csv` is copied from `r69_memory_main_benchmark`, produced through the r60 evaluator with the memory-expert score directories. Its SHA-256 is `56ae40aa...1617908`; lambda 0.5/1.0 means are `0.109801417` and `0.062725319`.

The separate workspace `r60_deterministic_benchmark` output is intentionally classified as a non-current variant because its lambda-0.5 mean is `0.105169359`.
