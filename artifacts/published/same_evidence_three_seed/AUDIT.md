# M5 three-seed same-evidence audit

- Manifest: `f065ba0c325dbcb184d371c9976699c775bf0bcdaab99330790d2be29f40fda0`.
- Coverage: all 2012 replay units and 9 families for every method and seed.
- Seeds: 42/43/44 for PACE, GRU-64, and Linear QR.
- Metrics: active-policy NDU@3 and silence-inclusive NDU+@3.
- Aggregation: operating point selected within family; nine family values averaged equally.
- Invalid scores: retained as safe no-fire; counts by seed are `{'42': 31, '43': 3, '44': 34}`.
- Protocol deviations: none.
- Seed-42 frozen-reference CSV hashes: exact match.
- Seed-42 maximum macro absolute error: `0`.
