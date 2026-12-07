"""Recompute step-level general detection/diagnosis metrics (Table 5, Table S5, Kendall tau-b),
companion event-horizon curves (Fig. 7, Table S16), and strict Top-1 curves (Table S16 Panel D)
using 30-epoch early-stopping neural baselines (TranAD, MTGFlow, D3R).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

OUT = Path(__file__).resolve().parent
FINAL = OUT.parent
REV = FINAL.parents[1]
EXP = REV / "04_clean_protocol_experiments"
D4 = EXP / "D4_data_repair_20261202"
P2 = EXP / "P2_rcaeval/runs/rcaeval_rare_full_20261201"
P2_DIR = EXP / "P2_rcaeval"
NB30 = FINAL / "additional_review_work/neural_budget_full_30ep"
RUNS30 = NB30 / "runs"

for p in [
    FINAL,
    REV / "02_revision_experiments/local_auxiliary_20261202",
    REV / "02_revision_experiments/nine_family_lambda_20261203",
    REV / "02_revision_experiments/revision_assessment_20261203",
    EXP / "D8_offline_replay_20261203/three_gates",
    EXP / "D8_offline_replay_20261203/ad_rca",
    REV.parent,
    REV.parent / "TRACE",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import part2_revised_general_metrics as p2m
import review_sensitivity as rs
import companion_outcomes as co
import evaluate as d8_eval

ALPHA = np.asarray(p2m.ALPHA, dtype=float)
SEEDS = p2m.SEEDS
FAMILIES = p2m.FAMILIES
EXTERNAL = p2m.EXTERNAL
METHODS11 = p2m.METHODS11
METHODS12 = p2m.METHODS12
DETECTORS = p2m.DETECTORS
NEURAL3 = ("TranAD", "MTGFlow", "D3R")
PRIMARY_SWAT = p2m.PRIMARY_SWAT
TOL = 1e-12

D8_SLUGS = {
    ("PetShop", "high_traffic"): "PetShop_high_traffic",
    ("PetShop", "low_traffic"): "PetShop_low_traffic",
    ("PetShop", "temporal_traffic1"): "PetShop_temporal_traffic1",
    ("Eadro", "SN"): "Eadro_SN",
    ("DejaVu", "A1"): "DejaVu_A1",
    ("DejaVu", "A2"): "DejaVu_A2",
    ("LEMMA", "20210517"): "LEMMA_20210517",
    ("LEMMA", "20210524"): "LEMMA_20210524",
    ("GAIA", "July_10_services"): "GAIA_July_10_services",
}
D4_LEMMA_SLUGS = {"20211203": "LEMMA_20211203", "20220606": "LEMMA_20220606"}


def eval_stream_extended(actions_dict, E, N, hit):
    """p2m.eval_stream_all_methods + H in {5, 10, 20} edr_count / ewr_count."""
    res = p2m.eval_stream_all_methods(actions_dict, E, N, hit)
    runs = p2m.contiguous_runs(E)
    for m, act in actions_dict.items():
        for h in (5, 10, 20):
            edr_c = np.zeros(len(act), dtype=np.int64)
            ewr_c = np.zeros(len(act), dtype=np.int64)
            for s, e in runs:
                seg = slice(s, min(s + h, e))
                fired_h = act[:, seg].any(axis=1)
                hit_h = (act[:, seg] & hit[seg]).any(axis=1)
                edr_c += hit_h
                ewr_c += fired_h & ~hit_h
            res[m][f"edr_count_{h}"] = edr_c
            res[m][f"ewr_count_{h}"] = ewr_c
        np.testing.assert_array_equal(res[m]["edr_count_10"], res[m]["ev_edr_h"])
        np.testing.assert_array_equal(res[m]["ewr_count_10"], res[m]["ev_det_h"] - res[m]["ev_edr_h"])
    return res


def load_rcaeval_30ep():
    cfg = json.loads((P2 / "P2_RARE_PRODUCTION_PROTOCOL.json").read_bytes())
    roles = pd.read_csv(EXP / "Prompt1/data/manifests/rcaeval_case_roles.csv").set_index("case_id").to_dict("index")
    idx_df = pd.read_csv(P2 / "P2_RARE_CASE_REPLAY_INDEX.csv")
    elig_df = pd.read_csv(EXP / "P2_rcaeval/runs/rcaeval_full_20261201/P2_FULL_ELIGIBILITY.csv")
    case_to_pool = dict(zip(elig_df["case_id"], elig_df["pool"]))
    manifests = {}
    records = []
    for _, row in idx_df.iterrows():
        case, ds = row["case_id"], row["dataset"]
        pool_name = case_to_pool[case]
        mark = json.loads((P2 / "replay" / ds / f"{case}.json").read_bytes())
        if ds not in manifests:
            manifests[ds] = json.loads((Path(cfg["detector_run"]) / "datasets" / ds / "P2_COMPUTE.json").read_bytes())
        ref = manifests[ds]["rankings"][case]
        with np.load(ref["path"]) as rank:
            ts = rank["source_ts"]
            srow = rank["source_row"]
            tops = {v: rank[v + "_top3"] for v in cfg["views"]}
            columns = rank["columns"]
        paths = {Path(k).name: k for k in mark["artifact_sha256"]}
        t0 = int(Path(roles[case]["injection_path"]).read_text(encoding="utf-8-sig"))
        E = ts >= t0
        N = ~E
        service = case.split("__")[1].rsplit("_", 1)[0]
        root = np.array([c.rsplit("_", 1)[0] == service for c in columns])
        T = len(ts)
        ones = np.ones((24, T), dtype=bool)
        fires30 = {}
        for m in NEURAL3:
            with np.load(RUNS30 / "RCAEval" / pool_name / m / "scores_best" / f"{case}.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["source_ts"], ts)
                np.testing.assert_array_equal(z["source_row"], srow)
                fires30[m] = z["fire"]
        for view, top in tops.items():
            hit = root[top].any(axis=1)
            with np.load(paths[f"{view}_shared_actions.npz"]) as sh:
                g = sh["Global__fire"]
                l = sh["Local__fire"]
                shared_acts = {
                    "Always-Fire": ones,
                    "TranAD": fires30["TranAD"],
                    "Domain-BOCPD": sh["Domain-BOCPD__fire"],
                    "MTGFlow": fires30["MTGFlow"],
                    "D3R": fires30["D3R"],
                    "CUSUM": sh["CUSUM__fire"],
                }
            any_seed = False
            for seed in SEEDS:
                with np.load(paths[f"{view}_{seed}_actions.npz"]) as z:
                    if any(m + "__fire" not in z for m in ("Historical", "RARE", "ACI", "Split-conformal", "SPRT")):
                        continue
                    any_seed = True
                    h = z["Historical__fire"]
                    full = z["RARE__fire"]
                    seed_acts = {
                        "Full": full, "H&G": h & g, "H&(G|L)": h & (g | l),
                        "ACI": z["ACI__fire"], "Split-conformal": z["Split-conformal__fire"], "SPRT": z["SPRT__fire"],
                    }
                records.append((case, view, seed, eval_stream_extended(seed_acts, E, N, hit)))
            if any_seed:
                records.append((case, view, "fixed", eval_stream_extended(shared_acts, E, N, hit)))
    print(f"RCAEval (30ep): {len(records)} records", flush=True)
    return records


def load_wadi_30ep():
    base = D4 / "wadi"
    with np.load(base / "rank.npz") as z:
        top = z["top3"]
    common = (top >= 0).all(axis=1)
    det_acts = {}
    for m in DETECTORS:
        with np.load(base / "detectors" / m / "test.npz") as z:
            common &= z["available"]
            if m == "Domain-BOCPD":
                det_acts[m] = z["fire"]
    for m in NEURAL3:
        with np.load(RUNS30 / "WADI/WADI" / m / "test_best.npz", allow_pickle=False) as z:
            det_acts[m] = z["fire"]
    with np.load(base / "eval.npz") as z:
        E, N, hit = z["E"][common], z["N"][common], z["hit3"][common]
    ones = np.ones((24, int(common.sum())), dtype=bool)
    records = []
    for seed in SEEDS:
        with np.load(base / "runs/historical" / seed / "actions.npz") as zh, \
             np.load(base / "runs/r55" / seed / "actions.npz") as zr:
            h, g, l, full = (zh[k + "__fire"][:, common] for k in ("Historical", "Global", "Local", "RARE"))
            acts = {
                "Always-Fire": ones, "Full": full, "H&G": h & g, "H&(G|L)": h & (g | l),
                "CUSUM": zh["CUSUM__fire"][:, common], "ACI": zr["ACI__fire"][:, common],
                "Split-conformal": zr["Split-conformal__fire"][:, common], "SPRT": zr["SPRT__fire"][:, common],
            }
            for m in DETECTORS:
                acts[m] = det_acts[m][:, common]
        records.append(("WADI", "nsigma", seed, eval_stream_extended(acts, E, N, hit)))
    print(f"WADI (30ep): {len(records)} records", flush=True)
    return records


def load_swat_30ep():
    base = D4 / "swat"
    with np.load(base / "evaluation_only.npz") as z:
        ts, E_all, N_all, root_all = z["test_ts"], z["E"], z["N"], z["root"]
    T = len(ts)
    ext_valid = np.ones(T, bool)
    det_acts = {}
    for m in DETECTORS:
        with np.load(base / "detectors" / m / "test.npz") as z:
            ext_valid &= z["available"]
            if m == "Domain-BOCPD":
                det_acts[m] = z["fire"]
    for m in NEURAL3:
        with np.load(RUNS30 / "SWaT/SWaT" / m / "test_best.npz", allow_pickle=False) as z:
            det_acts[m] = z["fire"]
    records = []
    for group in (base, base / "s41_production"):
        cfg = json.loads((group / "GATE_PROTOCOL.json").read_bytes())
        for view in cfg["views"]:
            if view not in PRIMARY_SWAT:
                continue
            with np.load(group / view / "rank_score.npz") as z:
                top = z["top3_test"]
            for seed in SEEDS:
                hist_dir = group / "gate_runs" / view / "historical" / f"seed_{seed}"
                r55_dir = group / "gate_runs" / view / "r55" / f"seed_{seed}"
                with np.load(hist_dir / "availability.npz") as za, np.load(r55_dir / "availability.npz") as zr:
                    valid = za["available"] & (top >= 0).all(axis=1)
                    common = valid & ext_valid & zr["available"]
                h_full = np.zeros((24, T), bool); g_full = np.zeros((24, T), bool)
                l_full = np.zeros((24, T), bool); r_full = np.zeros((24, T), bool)
                cu_full = np.zeros((24, T), bool); aci_full = np.zeros((24, T), bool)
                sc_full = np.zeros((24, T), bool); sp_full = np.zeros((24, T), bool)
                for blk in (0, 1):
                    with np.load(hist_dir / f"block_{blk}.npz") as zb:
                        ids = zb["test_row"]
                        h_full[:, ids] = zb["Historical__fire"]; g_full[:, ids] = zb["Global__fire"]
                        l_full[:, ids] = zb["Local__fire"]; r_full[:, ids] = zb["RARE__fire"]
                        cu_full[:, ids] = zb["CUSUM__fire"]
                    with np.load(r55_dir / f"block_{blk}.npz") as zb:
                        ids = zb["test_row"]
                        aci_full[:, ids] = zb["ACI__fire"]; sc_full[:, ids] = zb["Split-conformal__fire"]
                        sp_full[:, ids] = zb["SPRT__fire"]
                hit_all = np.zeros(T, bool)
                hit_all[valid] = np.take_along_axis(root_all[valid], top[valid], axis=1).any(axis=1)
                E, N, hit = E_all[common], N_all[common], hit_all[common]
                acts = {
                    "Always-Fire": np.ones((24, int(common.sum())), bool),
                    "Full": r_full[:, common], "H&G": (h_full & g_full)[:, common],
                    "H&(G|L)": (h_full & (g_full | l_full))[:, common],
                    "CUSUM": cu_full[:, common], "ACI": aci_full[:, common],
                    "Split-conformal": sc_full[:, common], "SPRT": sp_full[:, common],
                }
                for m in DETECTORS:
                    acts[m] = det_acts[m][:, common]
                records.append(("SWaT", view, seed, eval_stream_extended(acts, E, N, hit)))
    print(f"SWaT (30ep): {len(records)} records", flush=True)
    return records


def load_nezha_30ep():
    base = D4 / "field"
    loaded30 = {}
    for seg_pool, slug in [("OB", "Nezha_OB1"), ("TT", "Nezha_TT1")]:
        for m in NEURAL3:
            with np.load(RUNS30 / "Nezha" / slug / m / "test_best.npz", allow_pickle=False) as zd:
                loaded30[(seg_pool, m)] = zd["fire"]
    records = []
    for seg in ("OB2", "TT2"):
        seg_pool = seg[:2]
        for view in ("baro", "nsigma"):
            for seed in SEEDS:
                pdir = base / "metric_replay_v2/Nezha" / seg / view / seed
                bind = json.loads((pdir / "BINDINGS.json").read_bytes())
                with np.load(pdir / "physical_join.npz") as pj:
                    common = pj["common_valid"]
                    E, N, hit = pj["E_main"][common], pj["N"][common], pj["hit3"][common]
                    det_idx = {m: pj[f"{m}__source_index"] for m in DETECTORS}
                h_path = (base / bind["actual_model_sources"]["historical"]["job"]).parent / "actions.npz"
                r_path = (base / bind["actual_model_sources"]["r55"]["job"]).parent / "actions.npz"
                with np.load(h_path) as zh, np.load(r_path) as zr:
                    h, g, l, full = (zh[k + "__fire"][:, common] for k in ("Historical", "Global", "Local", "RARE"))
                    acts = {
                        "Always-Fire": np.ones((24, int(common.sum())), bool),
                        "Full": full, "H&G": h & g, "H&(G|L)": h & (g | l),
                        "CUSUM": zh["CUSUM__fire"][:, common], "ACI": zr["ACI__fire"][:, common],
                        "Split-conformal": zr["Split-conformal__fire"][:, common], "SPRT": zr["SPRT__fire"][:, common],
                    }
                for m in DETECTORS:
                    idx_arr = det_idx[m][common]
                    if m in NEURAL3:
                        acts[m] = loaded30[(seg_pool, m)][:, idx_arr]
                    else:
                        d_job = (base / bind["actual_model_sources"][m]["job"]).parent
                        with np.load(d_job / "test.npz") as zd:
                            acts[m] = zd["fire"][:, idx_arr]
                records.append((seg, view, seed, eval_stream_extended(acts, E, N, hit)))
    print(f"Nezha (30ep): {len(records)} records", flush=True)
    return records


def load_new_five_30ep():
    by_fam = {f: [] for f in ["PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]}
    for key, ts, row, rec, top, votes, panels, _ in d8_eval.sources():
        f, g, v, seed = key
        name, e, n, hit, mask, _ = panels[0]
        if name != "main":
            continue
        mask = np.ones(len(ts), bool) if mask is None else mask.copy()
        if f == "LEMMA" and g in ("20211203", "20220606"):
            baselines, valid = d8_eval.late(g, seed, ts, row)
            pdir = D4 / "field/metric_replay_v2/LEMMA-RCA" / f"{g}_verified_v2" / "nsigma" / str(seed)
            with np.load(pdir / "physical_join.npz", allow_pickle=False) as pj:
                for m in NEURAL3:
                    idx_arr = pj[f"{m}__source_index"]
                    with np.load(RUNS30 / "LEMMA" / D4_LEMMA_SLUGS[g] / m / "test_best.npz", allow_pickle=False) as tz:
                        baselines[m] = tz["fire"][:, idx_arr]
        else:
            baselines, valid = d8_eval.replayed(key, ts, row)
            slug = D8_SLUGS[(f, g)]
            for m in NEURAL3:
                with np.load(RUNS30 / f / slug / m / "actions_best.npz", allow_pickle=False) as az:
                    np.testing.assert_array_equal(az["source_ts"], ts)
                    np.testing.assert_array_equal(az["source_row"], row)
                    baselines[m] = az["fire"]
        ok = mask & valid
        h_v, g_v, l_v, full_v = (x[:, ok] for x in votes)
        acts = {
            "Always-Fire": np.ones((24, int(ok.sum())), bool),
            "Full": full_v, "H&G": h_v & g_v, "H&(G|L)": h_v & (g_v | l_v),
        }
        for bm, ba in baselines.items():
            acts[bm] = ba[:, ok]
        by_fam[f].append((g, v, str(seed), eval_stream_extended(acts, e[ok], n[ok], hit[ok])))
    for f, lst in by_fam.items():
        print(f"{f} (30ep): {len(lst)} records", flush=True)
    return by_fam


def recompute_neural3_top1_30ep(curves_30: dict):
    """Recompute exact Rank-1 (column_index) + PetShop cache_order sensitivity for TranAD, MTGFlow, D3R
    at 30 epochs, merging onto verified non-neural rows from revised_top1_operating_curves.csv."""
    # Import recompute_exact_root_outcomes helper functions via importlib
    import importlib.util
    orig_argv = list(sys.argv)
    sys.argv = ["recompute_exact_root_outcomes.py", str(FINAL), "dummy.csv"]
    spec = importlib.util.spec_from_file_location("rero", str(FINAL / "recompute_exact_root_outcomes.py"))
    rero = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rero)
    sys.argv = orig_argv

    def eval_n3(acts3, E, N, hit1, hit3):
        assert not np.any(hit1[E] & ~hit3[E])
        fn, nn = float(E.sum()), float(N.sum())
        return {
            m: np.column_stack([a[:, E & hit1].sum(1) / fn, a[:, E & hit3].sum(1) / fn, a[:, N].sum(1) / nn])
            for m, a in acts3.items()
        }

    # 1. RCAEval
    if str(P2_DIR) not in sys.path:
        sys.path.insert(0, str(P2_DIR))
    from full_inputs import DATASETS, prepare_dataset
    from experiments.microservice_gate_migration.adapters.base_ranker_adapter import NativeRanker, O, standardizer
    from trace.stats import fit_robust_stats
    scope = json.loads((P2_DIR / "P2_SCOPE.json").read_bytes())
    cfg = json.loads((P2 / "P2_RARE_PRODUCTION_PROTOCOL.json").read_bytes())
    roles = pd.read_csv(EXP / "Prompt1/data/manifests/rcaeval_case_roles.csv").set_index("case_id").to_dict("index")
    idx_df = pd.read_csv(P2 / "P2_RARE_CASE_REPLAY_INDEX.csv")
    elig_df = pd.read_csv(EXP / "P2_rcaeval/runs/rcaeval_full_20261201/P2_FULL_ELIGIBILITY.csv")
    case_to_pool = dict(zip(elig_df["case_id"], elig_df["pool"]))
    wanted = set(idx_df["case_id"])
    sorted_rankings = {}
    for ds in DATASETS:
        manifest = json.loads((Path(cfg["detector_run"]) / "datasets" / ds / "P2_COMPUTE.json").read_bytes())
        pools, _, _, _ = prepare_dataset(scope, ds)
        for pool in pools:
            pt = [t for t in pool.targets if t.recording.case in wanted]
            if not pt:
                continue
            samples = [{"X": item.recording.values(pool.columns, 0, item.stop).astype(np.float64), "t0": item.stop} for item in pool.fit]
            mean, std = standardizer(samples, pool_n=len(samples))
            rankers = {k: NativeRanker(len(pool.columns), 0, k).fit(samples, mean, std, pool_n=len(samples)) for k in cfg["views"]}
            for target in pt:
                case = target.recording.case
                ref = manifest["rankings"][case]
                with np.load(ref["path"]) as saved:
                    saved_ts, saved_cols = saved["source_ts"], saved["columns"]
                    saved_tops = {v: saved[v + "_top3"] for v in cfg["views"]}
                aligned = target.recording.values(pool.columns, 0, target.scoring.stop)
                ot = {}
                for k, rk in rankers.items():
                    resid = rk.residual(((aligned - mean) / std).astype(np.float32))
                    cal = resid[target.local_cal.start:target.local_cal.stop]
                    c, s = fit_robust_stats(cal)
                    ranking = np.abs(resid[target.scoring.start:target.scoring.stop] - c) / s
                    re_top3 = np.argpartition(ranking, -3, axis=1)[:, -3:]
                    np.testing.assert_array_equal(re_top3, saved_tops[k])
                    ot[k] = rero.sort_top3_desc(ranking, re_top3)
                sorted_rankings[case] = (saved_ts, saved_cols, ot)
    recs_by_fam = {}
    rca_recs = []
    for _, row in idx_df.iterrows():
        case, ds = row["case_id"], row["dataset"]
        pool_name = case_to_pool[case]
        mark = json.loads((P2 / "replay" / ds / f"{case}.json").read_bytes())
        ts, cols, tops = sorted_rankings[case]
        paths = {Path(k).name: k for k in mark["artifact_sha256"]}
        t0 = int(Path(roles[case]["injection_path"]).read_text(encoding="utf-8-sig"))
        E, N = ts >= t0, ~(ts >= t0)
        svc = case.split("__")[1].rsplit("_", 1)[0]
        root = np.array([c.rsplit("_", 1)[0] == svc for c in cols])
        fires30 = {}
        for m in NEURAL3:
            with np.load(RUNS30 / "RCAEval" / pool_name / m / "scores_best" / f"{case}.npz", allow_pickle=False) as z:
                fires30[m] = z["fire"]
        for v, top in tops.items():
            any_seed = False
            for sd in SEEDS:
                with np.load(paths[f"{v}_{sd}_actions.npz"]) as z:
                    if all(mm + "__fire" in z for mm in ("Historical", "RARE", "ACI", "Split-conformal", "SPRT")):
                        any_seed = True; break
            if not any_seed:
                continue
            mem = root[top]
            rca_recs.append((case, v, "42", eval_n3(fires30, E, N, mem[:, 0], mem.any(1))))
    recs_by_fam["RCAEval"] = rca_recs

    # 2. WADI
    base = D4 / "wadi"
    with np.load(base / "signals.npz") as zs, np.load(base / "rank.npz") as zr:
        resid = np.abs((zs["test"] - zr["reference_mean"]) / zr["reference_sd"])
        top = rero.sort_top3_desc(resid, zr["top3"])
    common = (top >= 0).all(axis=1)
    for m in DETECTORS:
        with np.load(base / "detectors" / m / "test.npz") as z:
            common &= z["available"]
    fires30 = {m: np.load(RUNS30 / "WADI/WADI" / m / "test_best.npz", allow_pickle=False)["fire"][:, common] for m in NEURAL3}
    with np.load(base / "eval.npz") as z:
        E, N = z["E"][common], z["N"][common]
        mem = np.take_along_axis(z["root"][common], top[common], axis=1)
    recs_by_fam["WADI"] = [("WADI", "nsigma", "42", eval_n3(fires30, E, N, mem[:, 0], mem.any(1)))]

    # 3. SWaT
    base = D4 / "swat"
    with np.load(base / "evaluation_only.npz") as z:
        E_all, N_all, root_all = z["E"], z["N"], z["root"]
    T = len(E_all)
    ext_valid = np.ones(T, bool)
    for m in DETECTORS:
        with np.load(base / "detectors" / m / "test.npz") as z:
            ext_valid &= z["available"]
    fires30_sw = {m: np.load(RUNS30 / "SWaT/SWaT" / m / "test_best.npz", allow_pickle=False)["fire"] for m in NEURAL3}
    sw_recs = []
    for group in (base, base / "s41_production"):
        cfg_g = json.loads((group / "GATE_PROTOCOL.json").read_bytes())
        for v in cfg_g["views"]:
            if v not in PRIMARY_SWAT:
                continue
            with np.load(group / v / "rank_score.npz") as z:
                saved_top, rscore = z["top3_test"], z["test_rank_score"]
            vok = (saved_top >= 0).all(axis=1)
            top = np.full_like(saved_top, -1)
            top[vok] = rero.sort_top3_desc(rscore[vok], saved_top[vok])
            hist_dir = group / "gate_runs" / v / "historical/seed_42"
            r55_dir = group / "gate_runs" / v / "r55/seed_42"
            with np.load(hist_dir / "availability.npz") as za, np.load(r55_dir / "availability.npz") as zr:
                valid = za["available"] & vok
                common = valid & ext_valid & zr["available"]
            hit1_all = np.zeros(T, bool); hit3_all = np.zeros(T, bool)
            hit1_all[valid] = np.take_along_axis(root_all[valid], top[valid, :1], axis=1)[:, 0]
            hit3_all[valid] = np.take_along_axis(root_all[valid], top[valid], axis=1).any(axis=1)
            acts = {m: fires30_sw[m][:, common] for m in NEURAL3}
            sw_recs.append(("SWaT", v, "42", eval_n3(acts, E_all[common], N_all[common], hit1_all[common], hit3_all[common])))
    recs_by_fam["SWaT"] = sw_recs

    # 4. Nezha
    base = D4 / "field"
    loaded30 = {(sp, m): np.load(RUNS30 / "Nezha" / sl / m / "test_best.npz", allow_pickle=False)["fire"]
                for sp, sl in [("OB", "Nezha_OB1"), ("TT", "Nezha_TT1")] for m in NEURAL3}
    nz_recs = []
    for seg in ("OB2", "TT2"):
        sp = seg[:2]
        for v in ("baro", "nsigma"):
            pdir = base / "metric_replay_v2/Nezha" / seg / v / "42"
            with np.load(pdir / "physical_join.npz") as pj:
                common = pj["common_valid"]
                E, N = pj["E_main"][common], pj["N"][common]
                unit = base / "units/Nezha" / seg / v
                with np.load(unit / "model_input.npz") as inp, np.load(unit / "eval.npz") as ev:
                    b = int(inp["b"])
                    mem = np.take_along_axis(ev["roots"][b:][common], pj["top3"][common], axis=1)
                acts = {m: loaded30[(sp, m)][:, pj[f"{m}__source_index"][common]] for m in NEURAL3}
            nz_recs.append((seg, v, "42", eval_n3(acts, E, N, mem[:, 0], mem.any(1))))
    recs_by_fam["Nezha"] = nz_recs

    # 5. New 5
    eadro_tops = rero._eadro_sorted_top3()
    petshop_tops = rero._petshop_sorted_top3()
    for f in ["PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]:
        recs_by_fam[f] = []
    for key, ts, row, rec, top, votes, panels, _ in d8_eval.sources():
        f, g, v, seed = key
        if str(seed) != "42":
            continue
        name, e, n, hit, mask, _ = panels[0]
        if name != "main":
            continue
        mask = np.ones(len(ts), bool) if mask is None else mask.copy()
        if f == "LEMMA" and g in ("20211203", "20220606"):
            _, valid = d8_eval.late(g, seed, ts, row)
            pdir = D4 / "field/metric_replay_v2/LEMMA-RCA" / f"{g}_verified_v2" / "nsigma/42"
            acts = {}
            with np.load(pdir / "physical_join.npz", allow_pickle=False) as pj:
                for m in NEURAL3:
                    with np.load(RUNS30 / "LEMMA" / D4_LEMMA_SLUGS[g] / m / "test_best.npz", allow_pickle=False) as tz:
                        acts[m] = tz["fire"][:, pj[f"{m}__source_index"]]
        else:
            _, valid = d8_eval.replayed(key, ts, row)
            slug = D8_SLUGS[(f, g)]
            acts = {m: np.load(RUNS30 / f / slug / m / "actions_best.npz", allow_pickle=False)["fire"] for m in NEURAL3}
        ok = mask & valid
        acts_ok = {m: a[:, ok] for m, a in acts.items()}
        top_sorted = eadro_tops[v] if f == "Eadro" else (petshop_tops[(g, v)] if f == "PetShop" else top)
        hit1, hit3 = rero.new5_hits(f, g, v, ts, row, rec, top_sorted, e, hit)
        recs_by_fam[f].append((g, v, "42", eval_n3(acts_ok, e[ok], n[ok], hit1[ok], hit3[ok])))

    # Aggregate neural3 curves and verify JDR3 & FPR match curves_30 to 2e-12!
    n3_rows = []
    for fam in FAMILIES:
        recs = recs_by_fam[fam]
        for m in NEURAL3:
            if fam in ("PetShop", "Eadro", "GAIA", "DejaVu", "LEMMA"):
                grouped = {}
                for g, v, sd, sc in recs:
                    grouped.setdefault(g, []).append(sc[m])
                curve = np.mean([np.mean(v, axis=0) for v in grouped.values()], axis=0)
            else:
                dup = Counter((r[0], r[1]) for r in recs)
                curve = np.average([r[3][m] for r in recs], axis=0, weights=[1.0 / dup[(r[0], r[1])] for r in recs])
            ref = curves_30[(fam, m)][0]
            np.testing.assert_allclose(curve[:, 1:], ref[:, :2], atol=2e-12, rtol=0)
            for ai, a in enumerate(ALPHA):
                n3_rows.append((fam, m, "42", float(a), float(curve[ai, 0]), float(curve[ai, 1]), float(curve[ai, 2])))
    n3_df = pd.DataFrame(n3_rows, columns=["family", "method", "seed", "alpha", "JDR1", "JDR3", "FPR"])

    # Merge onto non-neural rows of revised_top1_operating_curves.csv
    orig_top1 = pd.read_csv(FINAL / "revised_top1_operating_curves.csv", dtype={"seed": str})
    keep_non_neural = orig_top1[~orig_top1["method"].isin(NEURAL3)].copy()
    merged_top1 = pd.concat([keep_non_neural, n3_df], ignore_index=True)
    assert len(merged_top1) == 3672
    merged_top1.to_csv(OUT / "revised_top1_operating_curves_30ep.csv", index=False)
    print("[PASS] Recomputed & verified revised_top1_operating_curves_30ep.csv (3,672 rows, JDR3/FPR <= 2e-12)", flush=True)
    return merged_top1


def main():
    # Load 30-epoch curves produced by 01_curves_and_macro_30ep.py
    c_df = pd.read_csv(OUT / "primary_9family_11method_curves_30ep.csv", dtype={"seed": str})
    curves_30 = {}
    for (f, m), grp in c_df.groupby(["family", "method"]):
        seeds = sorted(grp["seed"].unique())
        mats = []
        for s in seeds:
            sub = grp[grp["seed"] == s].sort_values("alpha")
            mats.append(sub[["JDR", "FPR", "WFR"]].to_numpy())
        curves_30[(f, m)] = np.stack(mats, axis=0)

    # 1. Step-level evaluation across all 9 families
    all_recs = {
        "RCAEval": load_rcaeval_30ep(),
        "WADI": load_wadi_30ep(),
        "SWaT": load_swat_30ep(),
        "Nezha": load_nezha_30ep(),
    }
    all_recs.update(load_new_five_30ep())

    fam_metrics = {f: p2m.aggregate_family_records(f, all_recs[f]) for f in FAMILIES}

    # Verify ALL 9 families x 11 methods match curves_30 to 2e-12!
    for f in FAMILIES:
        for m in METHODS11:
            mat = curves_30[(f, m)]
            if len(mat) == 3:
                for si, s in enumerate(SEEDS):
                    d = fam_metrics[f][(s, m)]
                    got = np.stack([d["JDR"], d["FPR"], d["WFR"]], axis=-1)
                    np.testing.assert_allclose(got, mat[si], atol=2e-12, rtol=0)
            else:
                d = fam_metrics[f][("42", m)]
                got = np.stack([d["JDR"], d["FPR"], d["WFR"]], axis=-1)
                np.testing.assert_allclose(got, mat[0], atol=2e-12, rtol=0)
    print("[PASS] Step-level 30ep reconstructions match curves_30 within 2e-12 across ALL 9 families x 11 methods!", flush=True)

    # 2. General metrics, Display Reliability, and Kendall tau-b (Table 5, Table S5, Fig. 6a)
    metric_cols = ["JDR", "WFR", "COV", "HR", "FPR", "DP", "Err_disp", "Point_F1",
                   "Event_Recall", "EDR3", "Recall_H10", "EDR3_H10", "Det_Delay_H10", "Corr_Delay_H10"]
    summary_rows, family_rows, kendall_rows = [], [], []

    def gather(proto_label, lam, mu, alpha_idx_map):
        per_m_fam = {m: [] for m in METHODS12}
        for m in METHODS12:
            for f in FAMILIES:
                seeds_use = ["42"] if (m in p2m.sweep.compare.DETERMINISTIC or m == "Always-Fire") else SEEDS
                s_vals = {c: [] for c in metric_cols}
                u_list = []
                for s in seeds_use:
                    ai = alpha_idx_map[(f, m, s)]
                    d = fam_metrics[f][(s, m)]
                    for c in metric_cols:
                        s_vals[c].append(float(d[c][ai]))
                    u_list.append(float(d["JDR"][ai] - lam * d["FPR"][ai] - mu * d["WFR"][ai]))
                row = dict(protocol=proto_label, lam=lam, mu=mu, family=f, method=m, U=float(np.mean(u_list)))
                for c in metric_cols:
                    arr = np.asarray(s_vals[c], dtype=float)
                    fin = arr[np.isfinite(arr)]
                    row[c] = float(fin.mean()) if len(fin) else np.nan
                family_rows.append(row)
                per_m_fam[m].append(row)
        mac_list = []
        for m in METHODS12:
            frows = per_m_fam[m]
            rec = dict(protocol=proto_label, lam=lam, mu=mu, method=m, U=float(np.mean([r["U"] for r in frows])))
            for c in metric_cols:
                vals = [r[c] for r in frows if np.isfinite(r[c])]
                rec[c] = float(np.mean(vals)) if vals else np.nan
                if c == "DP":
                    rec["DP_defined_families"] = len(vals)
            mac_list.append(rec)
            summary_rows.append(rec)
        orig9 = ["Full", *EXTERNAL]
        by_m = {r["method"]: r for r in mac_list}
        u_vec = np.array([by_m[m]["U"] for m in orig9])
        for c, higher_better in [
            ("Point_F1", True), ("Event_Recall", True), ("EDR3", True),
            ("Recall_H10", True), ("EDR3_H10", True),
            ("Det_Delay_H10", False), ("Corr_Delay_H10", False),
            ("DP", True), ("FPR", False), ("WFR", False),
        ]:
            vec = np.array([by_m[m][c] for m in orig9])
            if np.all(np.isfinite(vec)):
                comp = vec if higher_better else -vec
                tau, pval = kendalltau(u_vec, comp)
                rk = 1 + int(np.sum(comp > comp[0] + TOL))
                kendall_rows.append(dict(
                    protocol=proto_label, lam=lam, mu=mu, metric=c,
                    kendall_tau_b=float(tau), raw_tau_b=float(tau if higher_better else -tau),
                    p_value=float(pval), Full_rank_of_9=rk, Full_value=float(vec[0]),
                ))

    for mu in [0.0, 0.5]:
        sel = rs.select(curves_30, FAMILIES, [0.5, 1.0], mu)
        for j, lam in enumerate([0.5, 1.0]):
            env_map = {}
            for m in METHODS12:
                for fi, f in enumerate(FAMILIES):
                    if m == "Always-Fire":
                        for s in SEEDS:
                            env_map[(f, m, s)] = 0
                    else:
                        idx_arr = sel["envelope"][m].index[j, :, fi]
                        if len(idx_arr) == 1:
                            env_map[(f, m, "42")] = int(idx_arr[0])
                        else:
                            for si, s in enumerate(SEEDS):
                                env_map[(f, m, s)] = int(idx_arr[si])
            gather("own_envelope", lam, mu, env_map)
            lofo_map = {}
            for m in METHODS12:
                for fi, f in enumerate(FAMILIES):
                    if m == "Always-Fire":
                        for s in SEEDS:
                            lofo_map[(f, m, s)] = 0
                    else:
                        ai = int(sel["lofo"][m].index[j, 0, fi])
                        for s in SEEDS:
                            lofo_map[(f, m, s)] = ai
            gather("leave_one_family", lam, mu, lofo_map)

    ai_fix = int(np.argmin(np.abs(ALPHA - 0.0525073315)))
    fix_map = {(f, m, s): ai_fix for f in FAMILIES for m in METHODS12 for s in SEEDS}
    gather("fixed_alpha_0.0525", 0.5, 0.5, fix_map)

    sum_df = pd.DataFrame(summary_rows)
    fam_df = pd.DataFrame(family_rows)
    ken_df = pd.DataFrame(kendall_rows)
    sum_df.to_csv(OUT / "revised_general_metrics_macro_30ep.csv", index=False)
    fam_df.to_csv(OUT / "revised_general_metrics_family_30ep.csv", index=False)
    ken_df.to_csv(OUT / "revised_general_metrics_kendall_30ep.csv", index=False)

    # 3. Companion event curves (3,672 rows)
    ev_rows = []
    for f in FAMILIES:
        records = all_recs[f]
        fdict = fam_metrics[f]
        for m in ["Full", *EXTERNAL]:
            seeds = ["42"] if m in p2m.sweep.compare.DETERMINISTIC else SEEDS
            for si, seed in enumerate(seeds):
                vals = fdict[(seed, m)]
                selected = [r[3][m] for r in records if str(r[2]) == seed and m in r[3]]
                if not selected:
                    selected = [r[3][m] for r in records if str(r[2]) == "fixed" and m in r[3]]
                assert sum(r["n_events"] for r in selected) == vals["tot_ev"]
                for h in (5, 10, 20):
                    vals[f"EDR3_H{h}"] = sum(r[f"edr_count_{h}"] for r in selected) / vals["tot_ev"]
                    vals[f"EWR3_H{h}"] = sum(r[f"ewr_count_{h}"] for r in selected) / vals["tot_ev"]
                vals["EWR3"] = vals["Event_Recall"] - vals["EDR3"]
                cols = ["JDR", "FPR", "WFR", "EDR3", "EDR3_H5", "EDR3_H10", "EDR3_H20", "EWR3", "EWR3_H5", "EWR3_H10", "EWR3_H20"]
                for ai, a in enumerate(ALPHA):
                    ev_rows.append(dict(family=f, method=m, seed=seed, alpha=float(a), **{k: float(vals[k][ai]) for k in cols}))
    ev_df = pd.DataFrame(ev_rows)
    assert len(ev_df) == 3672
    # Cross-check non-neural rows match original revised_companion_event_curves.csv to 2e-12!
    orig_ev = pd.read_csv(FINAL / "revised_companion_event_curves.csv", dtype={"seed": str})
    chk_nn = ev_df[~ev_df["method"].isin(NEURAL3)].merge(
        orig_ev[~orig_ev["method"].isin(NEURAL3)], on=["family", "method", "seed", "alpha"], validate="one_to_one"
    )
    for col in ["JDR", "FPR", "WFR", "EDR3", "EDR3_H5", "EDR3_H10", "EDR3_H20", "EWR3", "EWR3_H5", "EWR3_H10", "EWR3_H20"]:
        np.testing.assert_allclose(chk_nn[col + "_x"], chk_nn[col + "_y"], atol=2e-12, rtol=0)
    ev_df.to_csv(OUT / "revised_companion_event_curves_30ep.csv", index=False)
    print("[PASS] Verified revised_companion_event_curves_30ep.csv (3,672 rows; non-neural exact <= 2e-12)", flush=True)

    # 4. Exact Top-1 curves & Table S16 outputs
    top1_df = recompute_neural3_top1_30ep(curves_30)
    merged = ev_df.merge(top1_df, on=["family", "method", "seed", "alpha"], validate="one_to_one", suffixes=("", "_exact"))
    assert len(merged) == 3672
    np.testing.assert_allclose(merged["JDR"], merged["JDR3"], atol=2e-12, rtol=0)
    np.testing.assert_allclose(merged["FPR"], merged["FPR_exact"], atol=2e-12, rtol=0)
    merged["WFR1"] = merged["WFR"] + merged["JDR3"] - merged["JDR1"]

    own_dual = co.own_envelope_scores(merged, mu=0.5)
    lofo_dual = co.lofo_active_scores(merged, mu=0.5)
    own_one = co.own_envelope_scores(merged, mu=0.0)
    top1_grid, top1_summary, top1_paired = co.strict_top1_grid_and_summary(merged)

    own_dual.to_csv(OUT / "companion_two_cost_own_macro_30ep.csv", index=False)
    lofo_dual.to_csv(OUT / "companion_two_cost_lofo_macro_30ep.csv", index=False)
    own_one.to_csv(OUT / "companion_one_cost_own_macro_30ep.csv", index=False)
    top1_grid.to_csv(OUT / "strict_top1_grid_30ep.csv", index=False)
    top1_summary.to_csv(OUT / "strict_top1_14cost_summary_30ep.csv", index=False)
    top1_paired.to_csv(OUT / "strict_top1_paired_comparisons_30ep.csv", index=False)
    co.write_outcome_table(own_dual, lofo_dual, own_one, top1_summary, OUT / "table_s16_companion_outcomes_30ep.tex")

    print("\n=== TABLE 5 (LOFO mu=0.5, 30ep) ===")
    cols_show = ["lam", "method", "U", "JDR", "WFR", "COV", "DP", "DP_defined_families", "FPR", "Point_F1", "Event_Recall", "EDR3", "Corr_Delay_H10"]
    print(sum_df[(sum_df.protocol == "leave_one_family") & (sum_df.mu == 0.5)][cols_show].to_string(index=False))

    print("\n=== TABLE S5 (fixed alpha=0.0525, 30ep) ===")
    print(sum_df[sum_df.protocol == "fixed_alpha_0.0525"][cols_show].to_string(index=False))

    print("\n=== KENDALL TAU-B (LOFO mu=0.5, 30ep) ===")
    print(ken_df[(ken_df.protocol == "leave_one_family") & (ken_df.mu == 0.5)][["lam", "metric", "raw_tau_b", "kendall_tau_b", "p_value", "Full_rank_of_9"]].to_string(index=False))

    print("\n=== TABLE S16 PANEL D (STRICT TOP-1 14-COST SUMMARY, 30ep) ===")
    print(top1_summary.to_string(index=False))
    print("\n=== ALL 02_step_metrics_and_outcomes_30ep DONE ===", flush=True)


if __name__ == "__main__":
    main()
