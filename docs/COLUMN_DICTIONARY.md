# Column Dictionary for Frozen Inputs and Regenerated Outputs

All floating-point rates and utilities in `data/frozen_curves/` are stored with full IEEE-754 double-precision (`round_trip`) fidelity. No negative utilities are clipped to zero; all-Hold / undefined ratios remain explicit `NaN` (blank in CSV).

---

## 1. Frozen Input Tables (`data/frozen_curves/`)

### `primary_9family_11method_curves.csv` (4,968 rows)
Primary `00_Revised_Baseline` curves: 9 families × (6 stochastic policies × 3 seeds + 5 deterministic policies × 1 `fixed` curve) × 24 nominal $\alpha$ levels.
- `family` (`str`): Benchmark family (`RCAEval`, `WADI`, `SWaT`, `Nezha`, `PetShop`, `Eadro`, `DejaVu`, `LEMMA`, `GAIA`).
- `method` (`str`): Policy name (`Full`, `H&G`, `H&(G|L)`, `TranAD`, `Domain-BOCPD`, `MTGFlow`, `D3R`, `ACI`, `CUSUM`, `Split-conformal`, `SPRT`).
- `seed` (`str`): Historical/gate seed (`42`, `43`, `44`) for stochastic methods, or `fixed` for deterministic baselines (`TranAD`, `Domain-BOCPD`, `MTGFlow`, `D3R`, `CUSUM`).
- `alpha` (`float64`): One of the 24 frozen nominal operating levels in `[0.002, 0.30]`.
- `JDR` (`float64`): Joint Diagnosis Rate at Top-3 ($\mathrm{JDR}@3 \in [0,1]$): fraction of fault steps with Fire and root cause in Top-3.
- `FPR` (`float64`): Normal-period false-positive firing rate ($\mathrm{FPR}_{\mathcal{N}} \in [0,1]$).
- `WFR` (`float64`): Wrong fault-period display rate ($\mathrm{WFR}@3 \in [0,1]$): fraction of fault steps with Fire and root cause absent from Top-3. Satisfies `JDR + WFR <= 1`.

### `sensitivity_16_all5_replacement_curves.csv` (2,208 rows)
Exact schema as `primary_9family_11method_curves.csv` plus:
- `variant` (`str`): Source-aligned protocol reconstruction tag (`Nezha_3min_dual`, `LEMMA_pod_mean_pub_target`, `GAIA_D7_real_clock_reset`, `PetShop_row2_node_max`) used to construct bundle `16_All5_PodMean_PetRow2_NMax`.

### `ablation_10rule_9family_curves.csv` (6,480 rows)
Exact schema as `primary_9family_11method_curves.csv`, where `method` spans all 10 Boolean vote rules (`Full`, `H&G`, `H&L`, `G&L`, `H&(G|L)`, `H-only`, `G-only`, `L-only`, `OR`, `AND`) across 9 families × 3 seeds (`42, 43, 44`) × 24 $\alpha$.

### `same_alpha_first4_all_seed.csv` (288 rows)
Exact `seed == 'ALL'` primary curves for the four strict-chronology families (`RCAEval`, `WADI`, `SWaT`, `Nezha`) × 3 agreement rules (`Full`, `H&G`, `H&(G|L)`) × 24 $\alpha$. Preserves the exact case-view-equal pooling across all 2,451 valid RCAEval `(case, view, seed)` records (accounting for 6 of 410 cases with 2 valid seeds instead of 3) used in `FIXED_BRANCH.csv` (Supplementary Table S8 Panel B).

### `re1ob_calibration/RE1_OB_RARE_REFERENCE.csv` (96 rows) & `INDEPENDENT_ARM_CURVES.csv` (216 rows)
Verbatim signed D2 release CSVs (SHA-256 verified against `RELEASE_SHA256.csv`):
- `seed` (`42`, `43`, `44`, `ALL`) in `RE1_OB_RARE_REFERENCE.csv`; `arm` (`A_ORIGINAL`, `B_SHARED_MATCHED`, `C_LOCAL_MATCHED`) and `block` (`head`, `middle`, `tail`) in `INDEPENDENT_ARM_CURVES.csv`.
- `alpha` (`float64`): 24 nominal operating levels.
- `jdr`, `wfr`, `fpr` (`float64`): Equal-case, equal-view mean rates over 100 RE1-OB cases (200 views).
- `normal_steps`, `fault_steps`, `normal_fire`, `correct_fault_fire`, `wrong_fault_fire`, `n_cases` (`int`): Pooled step/fire counts and physical case denominator (`100`).
- `coverage`, `hold`, `dp` (`float64`): Fault display coverage (`jdr + wfr`), hold rate (`1 - coverage`), and conditional display precision (`NaN` when all-Hold).

### `swat_7exporters_curves.csv` & `e5_swat_lofo_alphas.csv`
- `view` (`str`): One of the 7 rebuilt SWaT upstream rankers (`nsigma`, `recovered_itransformer`, `recovered_fedformer`, `AERCA`, `GVAR`, `causalrca`, `CrGSTA`).
- `method`, `seed`, `alpha`, `JDR`, `FPR`, `WFR`: Aggregate common-valid rates (1,544 fault steps, 39,494 normal steps).
- `e5_swat_lofo_alphas.csv`: Archived E5 SWaT LOFO `alpha_active` per `lambda` and `method` for Table S13 Panel B historical fixed-point rows.

### `wadi_local_6run_integer_audit.csv` (12 rows)
Aggregate integer counts on WADI common-valid support (914 fault steps, 16,237 normal steps) at `alpha in {0.0339621066, 0.0525073315}` × seeds `42, 43, 44` for `RARE` vs `H&G`.

### `operating_point_general_metrics/revised_general_metrics_family.csv`
Family-level metrics at selected operating points (`protocol`, `lam`, `mu`, `family`, `method`, `U`, `JDR`, `WFR`, `COV`, `HR`, `FPR`, `DP`, `Err_disp`, `Point_F1`, `Event_Recall`, `EDR3`, `Recall_H10`, `EDR3_H10`, `Det_Delay_H10`, `Corr_Delay_H10`). `DP` and `Err_disp` are `NaN` when a policy produces zero fault displays on a family.

---

## 2. Primary Acceptance Outputs (`--out-dir/`)

### `FAULT_COST_GRID.csv` (352 rows — Main Table 3)
Unique key: `(lambda, mu, protocol, method)`.
- `lambda`, `mu` (`float64`): Registered cost prices (`{0.5, 1.0} × {0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0}`).
- `protocol` (`str`): `own_envelope` (per-seed test-grid envelope) or `leave_one_family` (8-source LOFO).
- `method` (`str`): One of 11 policies.
- `JDR`, `FPR`, `WFR`, `U` (`float64`): Nine-family equal-weighted macro rates and two-cost utility `U = JDR - lambda*FPR - mu*WFR` (negative utilities retained).
- `top_external` (`str`): Highest-utility external baseline in the same `(lambda, mu, protocol)` block.
- `minus_best_external` (`float64`): `U - U(top_external)`.
- `rank_11` (`int`): Rank among all 11 policies (`1 + count(U_other > U + 1e-12)`).

### `revised_software_transfer_folds.csv` (5,280 rows — Table S16 Folds)
Unique key: `(replay, source_count, target, method, lambda, mu)`.
- `replay` (`str`): `00_Revised_Baseline` or `16_All5_PodMean_PetRow2_NMax`.
- `source_count` (`int`): `8` (mixed 9-family panel) or `5` (software-only 6-family panel).
- `target` (`str`): Held-out target family.
- `sources` (`str`): Pipe-delimited list of source families used to choose `alpha`.
- `method`, `lambda`, `mu`, `alpha`, `JDR`, `FPR`, `WFR`, `U`: Selected operating level and held-out target metrics.

### `revised_software_transfer_summary.csv` (96 rows — Table S16 Summary)
Unique key: `(replay, source_count, target_count, lambda, mu)`.
- `target_count` (`int`): `9` (all families) or `6` (software-service subset).
- `Full`, `best_external`, `best_external_U`, `gap` (`Full - best_external_U`): Mean utilities over the scored target set (negative gaps retained where RARE trails an external baseline, e.g., CUSUM).

### `revised_re1ob_matched_fpr.csv` (16 rows — Table S17)
Unique key: `(arm, target_fpr)`.
- `arm` (`str`): `Full`, `A_ORIGINAL`, `B_SHARED_MATCHED`, `C_LOCAL_MATCHED`.
- `target_fpr` (`float64`): Target mean normal firing rate (`0.01`, `0.02`, `0.05`, `0.10`).
- `cases`, `views` (`int`): Fixed denominators (`100` physical incidents, `200` ranking views).
- `supported` (`bool`): `True` iff `target_fpr` lies within `[min_observed_fpr, max_observed_fpr]` (`False` for `A_ORIGINAL` at `0.01, 0.02, 0.05`).
- `low_alpha`, `high_alpha`, `low_fpr`, `high_fpr`, `jdr`, `wfr` (`float64`): Bracketing observed knots and linearly interpolated rates (`NaN` when `supported == False`).
