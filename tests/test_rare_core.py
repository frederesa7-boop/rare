"""Clean-room unit & compliance tests for the RARE GitHub repository.

Runnable via either:
    python -m unittest discover -s tests -v
    pytest -q
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from baselines import d3r  # noqa: E402
from rare.agreement import (  # noqa: E402
    TEN_VOTE_RULES,
    combine_branch_votes,
    native_scalar_score,
    rare_agreement_actions,
    replay_ten_rules,
    trimmed_calibration,
)
from rare.gates import (  # noqa: E402
    AdaptiveConformalGate,
    CusumGate,
    FixedQuantileGate,
    RollingQuantileGate,
    replay_gate,
    replay_gate_grid,
    split_conformal_actions,
    sprt_actions,
)
from rare.memory import build_anchor, build_memory_tokens, standardize_recent_and_tokens  # noqa: E402
from rare.metrics import (  # noqa: E402
    display_precision,
    evaluate_action_matrix,
    exact_wilcoxon_signed_rank,
    holm_bonferroni_adjust,
    matched_fpr_interpolate,
    select_lofo_transfer,
    select_own_envelope,
    two_cost_utility,
)
from rca.evidence_schema import (  # noqa: E402
    EvidenceStream,
    RetrospectiveLabels,
    freeze_actions,
    join_retrospective_labels,
)


class TestRARECausalityAndAgreement(unittest.TestCase):
    def test_memory_and_gates_are_strictly_past_only(self) -> None:
        rng = np.random.default_rng(7)
        y1 = rng.normal(size=(900, 8))
        y2 = y1.copy()
        cutoff = 720
        y2[cutoff:] = 1e6  # Extreme future perturbation

        # Memory tokens and anchor at cutoff depend strictly on y[:cutoff]
        m1, s1 = build_anchor(y1, cutoff)
        m2, s2 = build_anchor(y2, cutoff)
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_array_equal(s1, s2)
        t1 = build_memory_tokens(y1, cutoff, layout="paper")
        t2 = build_memory_tokens(y2, cutoff, layout="paper")
        np.testing.assert_array_equal(t1, t2)

        # RARE agreement actions before cutoff are invariant to future scores
        h1 = rng.normal(size=900)
        h2 = h1.copy()
        h2[cutoff:] = 1e6
        n1 = native_scalar_score(y1)
        n2 = native_scalar_score(y2)
        alphas = np.array([0.01, 0.05, 0.10])
        res1 = rare_agreement_actions(h1, n1, a=100, b=400, alphas=alphas, local_window=128)
        res2 = rare_agreement_actions(h2, n2, a=100, b=400, alphas=alphas, local_window=128)
        prefix = cutoff - 400
        np.testing.assert_array_equal(res1.fire[:, :prefix], res2.fire[:, :prefix])

    def test_grid_matches_scalar_gates_exactly(self) -> None:
        rng = np.random.default_rng(11)
        cal = rng.normal(size=200)
        scores = rng.normal(size=180)
        scores[90:105] += 5.0
        alphas = [0.02, 0.05, 0.15]

        for cls, kwargs in (
            (FixedQuantileGate, {}),
            (RollingQuantileGate, {"window": 64}),
            (AdaptiveConformalGate, {"window": 64, "gamma": 0.01}),
            (CusumGate, {"reference": 0.5}),
        ):
            grid = replay_gate_grid(cls, cal, alphas, scores, **kwargs)
            for idx, alpha in enumerate(alphas):
                scalar = replay_gate(cls(cal, alpha, **kwargs), scores)
                np.testing.assert_array_equal(grid.fire[idx], scalar.fire)
                np.testing.assert_allclose(grid.threshold[idx], scalar.threshold, equal_nan=True)

    def test_ten_vote_rules_and_fail_closed_quorum(self) -> None:
        h = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
        g = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=bool)
        l = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=bool)
        rules = replay_ten_rules(h, g, l)
        self.assertEqual(tuple(rules.keys()), TEN_VOTE_RULES)
        np.testing.assert_array_equal(rules["Full"], np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=bool))
        np.testing.assert_array_equal(rules["H&G"], np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=bool))
        np.testing.assert_array_equal(rules["H&(G|L)"], np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=bool))
        np.testing.assert_array_equal(rules["AND"], np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=bool))
        np.testing.assert_array_equal(rules["OR"], np.array([0, 1, 1, 1, 1, 1, 1, 1], dtype=bool))

        # Insufficient calibration support (< 8 finite values) must fail closed
        short_h = np.full(120, np.nan)
        short_n = np.full(120, np.nan)
        short_h[10:15] = 1.0
        short_n[10:15] = 1.0
        res = rare_agreement_actions(short_h, short_n, a=0, b=60, alphas=[0.05])
        self.assertFalse(res.fire.any())
        self.assertFalse(res.quorum_feasible.any())

    def test_split_conformal_and_sprt_contracts(self) -> None:
        rng = np.random.default_rng(19)
        score = np.concatenate([rng.normal(size=200), rng.normal(loc=4.0, size=60)])
        alphas = np.array([0.05, 0.10])
        sc_act, sc_thr = split_conformal_actions(score, a=0, b=200, alphas=alphas)
        sprt_act, sprt_stat, exc_thr = sprt_actions(score, a=0, b=200, alphas=alphas)
        self.assertEqual(sc_act.shape, (2, 60))
        self.assertEqual(sprt_act.shape, (2, 60))
        self.assertTrue(np.isfinite(sc_thr).all())
        self.assertTrue(np.isfinite(exc_thr))
        self.assertEqual(sprt_stat.shape, (2, 60))
        self.assertTrue(sc_act.any())
        self.assertTrue(sprt_act.any())


class TestMetricsAndEvidenceContract(unittest.TestCase):
    def test_two_cost_ndu_lofo_and_exact_wilcoxon(self) -> None:
        alphas = np.array([0.01, 0.05, 0.10])
        curves = {
            "FamA": {
                "jdr": np.array([0.30, 0.55, 0.60]),
                "fpr": np.array([0.01, 0.04, 0.15]),
                "wfr": np.array([0.05, 0.15, 0.30]),
            },
            "FamB": {
                "jdr": np.array([0.25, 0.50, 0.58]),
                "fpr": np.array([0.02, 0.05, 0.20]),
                "wfr": np.array([0.04, 0.12, 0.28]),
            },
        }
        u_a = two_cost_utility(curves["FamA"]["jdr"], curves["FamA"]["fpr"], curves["FamA"]["wfr"], 0.5, 0.5)
        np.testing.assert_allclose(u_a, [0.27, 0.455, 0.375])
        own = select_own_envelope(alphas, **curves["FamA"], lam=0.5, mu=0.5)
        self.assertAlmostEqual(own["alpha"], 0.05)
        lofo = select_lofo_transfer(curves, alphas, lam=0.5, mu=0.5)
        self.assertAlmostEqual(lofo["FamA"]["alpha"], 0.05)
        self.assertAlmostEqual(lofo["FamB"]["alpha"], 0.05)

        # Display precision is NaN on all-Hold
        dp = display_precision(np.array([0.0, 0.4]), np.array([0.0, 0.2]))
        self.assertTrue(np.isnan(dp[0]))
        self.assertAlmostEqual(dp[1], 2.0 / 3.0)

        # Matched-FPR strictly in-range (no extrapolation)
        val_in = matched_fpr_interpolate(np.array([0.01, 0.05, 0.10]), np.array([0.2, 0.6, 0.8]), 0.03)
        val_out = matched_fpr_interpolate(np.array([0.01, 0.05, 0.10]), np.array([0.2, 0.6, 0.8]), 0.20)
        self.assertAlmostEqual(val_in, 0.4)
        self.assertTrue(np.isnan(val_out))

        # Exact 2^4 Wilcoxon on all-positive diffs gives p = 2 / 16 = 0.125
        _, p, k = exact_wilcoxon_signed_rank([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(k, 4)
        self.assertAlmostEqual(p, 0.125)
        adj = holm_bonferroni_adjust([0.01, 0.04, 0.20])
        np.testing.assert_allclose(adj, [0.03, 0.08, 0.20])

    def test_label_separated_evidence_and_evaluation(self) -> None:
        ev_stream = EvidenceStream(
            stream_id="synthetic_01",
            family="Synthetic",
            case_id="c1",
            timestamps=np.arange(100, dtype=np.int64),
            evidence=np.random.default_rng(3).normal(size=(100, 5)),
            variable_names=("v0", "v1", "v2", "v3", "v4"),
            fit_end=40,
            calibration_end=60,
        )
        fire = np.zeros(100, dtype=bool)
        fire[70:85] = True
        frozen = freeze_actions(ev_stream, fire)
        event = np.zeros(100, dtype=bool)
        event[70:90] = True
        normal = ~event
        roots = np.zeros((100, 5), dtype=bool)
        roots[70:90, ev_stream.topk_order[70:90, 0]] = True
        joined = join_retrospective_labels(frozen, RetrospectiveLabels(event, normal, roots))
        metrics = evaluate_action_matrix(
            fire[None, 60:], event[60:], normal[60:], joined.topk_masks[3][60:]
        )
        self.assertAlmostEqual(metrics["jdr"][0], 15.0 / 20.0)
        self.assertAlmostEqual(metrics["wfr"][0], 0.0)
        self.assertAlmostEqual(metrics["fpr"][0], 0.0)


class TestHistoricalEncoderOptionalTorch(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed")
    def test_mq_encoder_param_count_and_monotonic_quantiles(self) -> None:
        import torch
        from rare.encoder import HistoricalContextMQEncoder, inference_parameter_count

        model = HistoricalContextMQEncoder(seed=42, route="MQ", device="cpu")
        self.assertEqual(inference_parameter_count(model), 102_342)
        recent = torch.randn(4, 64)
        tokens = torch.randn(4, 8, 10)
        out = model(recent, tokens)
        self.assertEqual(tuple(out.shape), (4, 3))
        # Non-crossing quantiles: q0.90 <= q0.95 <= q0.99
        self.assertTrue(bool((out[:, 1] >= out[:, 0]).all()))
        self.assertTrue(bool((out[:, 2] >= out[:, 1]).all()))


class TestRepositoryPolicyAndIntegrity(unittest.TestCase):
    def test_d3r_not_redistributed_and_no_forbidden_artifacts(self) -> None:
        self.assertFalse(d3r.SPEC.redistributable)
        self.assertEqual(d3r.SPEC.implementation, "external-adapter-only")

        forbidden_suffixes = {".pt", ".pth", ".ckpt", ".npz"}
        forbidden_name_tokens = ("response_to_reviewers", "reviewer_comments", "main_logic")
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts:
                continue
            self.assertNotIn(path.suffix.lower(), forbidden_suffixes, f"Forbidden binary artifact: {path}")
            lower_name = path.name.lower()
            for tok in forbidden_name_tokens:
                self.assertNotIn(tok, lower_name, f"Forbidden private review artifact: {path}")
            if "d3r" in lower_name:
                self.assertEqual(path.relative_to(REPO_ROOT).as_posix(), "src/baselines/d3r.py")

    def test_four_archive_sha256_digests_match_paper(self) -> None:
        expected = {
            "RARE_IST_R1_30ep_Primary_20261206.zip": "ca64a2107b1b1d643d18b4e72d45acabe992cf8610d91d379f850eaf34373e8f",
            "RARE_R1_outcome_data.zip": "578bc5c2cff994ce3320f269dbfa88149273b1fe3f4a9de4fc604aaa69fd8a2c",
            "RARE_IST_R1_Replication_Package_20261204.zip": "e89a5d7c28f65229d063289d28017b674f13be70d74260c9d5ae956f909cea84",
            "RARE_IST_R1_Addendum_20261205.zip": "79ef028f11b187c3d2c444b4fc99b76996cb422f40766c84945e5610b9da9d6f",
        }
        arch_dir = REPO_ROOT / "replication_archives"
        for filename, sha in expected.items():
            fpath = arch_dir / filename
            self.assertTrue(fpath.is_file(), f"Missing archive: {fpath}")
            actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
            self.assertEqual(actual, sha, f"Digest mismatch for {filename}")


if __name__ == "__main__":
    unittest.main()
