# RARE Experiment Suite Matrix (Main Manuscript & Supplementary Material)

The machine-readable registry is [`configs/experiments.json`](../configs/experiments.json). It maps every active experiment in the **30-epoch Major Revision R1** manuscript and supplementary material to a standalone executable verifier under `experiments/`.

| Suite | Entrypoint | Nodes | Covered Paper Artifacts |
| --- | --- | ---: | --- |
| `main` | `python -B -X utf8 scripts/reproduce_main.py` | 5 | **Main Tables 2–6** and **Main Figures 3–9** (plus Table 1 provenance via `supp_04`) |
| `supplement` | `python -B -X utf8 scripts/reproduce_supplement.py` | 6 | **Supplementary Tables S1–S16** (Table S16 also covered in `main_04`), **Figure 6(b)**, **Section 7.4 Power/MDE**, **3-System External Check**, and **Exathlon/Murphy Screening** |
| `all` | `python -B -X utf8 scripts/reproduce_all.py` | 11 + 4 ZIPs | Complete union of `main`, `supplement`, and isolated clean-room execution of all 4 standalone archives in `replication_archives/` |

For exact file-level paths and filter predicates inside the 4 archives, see [`TABLE_AND_FIGURE_REPRODUCIBILITY_INDEX.md`](TABLE_AND_FIGURE_REPRODUCIBILITY_INDEX.md) and [`EXPERIMENT_TO_CODE.md`](../EXPERIMENT_TO_CODE.md).
