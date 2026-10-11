"""Semantic checks against exhaustive two-slot merges and synthetic cost schedules."""
import itertools
import math
import unittest

from scripts.order_policy_sim import OutputSample
from scripts.score_model.build_curves import bank_metrics, build
from scripts.score_model.model import Dose, Exposure, Parameters, calibrate, coverage_joint, expected


def bernoulli(p):
    return [(False, 1 - p), (True, p)]


def exhaustive(exposure, params, hours, policy, dose):
    """Enumerate candidate presence/correctness and execute a real distinct-grid merge."""
    a, b = exposure.first, exposure.second
    c, k = dose.at(hours)
    z = coverage_joint(a, c, dose.overlap)
    p, n1, n2, q, f = params.p_direct, params.n_top1*k, params.n_top2*k, params.q_n*k, params.q_followup
    n_if_correct = (n1 - (1 - p) * q) / p
    value = 0
    for has_d, w_d in bernoulli(a):
        nv_present = z / a if has_d else (c - z) / (1 - a)
        for has_n, w_n in bernoulli(nv_present):
            for has_f, w_f in bernoulli(b / a if has_d else 0):
                for good_d, w_gd in bernoulli(p if has_d else 0):
                    nv_rate = (n_if_correct if good_d else q) if has_d else n1
                    for good_n, w_gn in bernoulli(nv_rate):
                        for good_n2, w_gn2 in bernoulli((n2 - n1)/(1 - n1) if not good_n else 0):
                            for good_f, w_gf in bernoulli(f):
                                d = ["gold" if good_d else "D"] if has_d else []
                                n = ["gold" if good_n else "N1", "gold" if good_n2 else "N2"] if has_n else []
                                follow = ["gold" if good_f else "F"] if has_f else []
                                order = d + n[:1] + follow + n[1:] if policy == "nvarc" else d + follow + n
                                slots = list(dict.fromkeys(order))[:2]
                                value += math.prod((w_d, w_n, w_f, w_gd, w_gn, w_gn2, w_gf)) * ("gold" in slots)
    return value


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.params = Parameters(0.4, 0.25, 0.29, 0.2, 0.1, 0.5)

    def test_analytic_scores_equal_exhaustive_two_slot_merges(self):
        for a, b, h, overlap, policy in itertools.product([0.3, 0.8], [0, 0.2], [0, 1, 2.3, 5], [-1, 0, 1], ["nvarc", "followup"]):
            e, d = Exposure(a, b, 0.5), Dose(overlap=overlap)
            self.assertAlmostEqual(expected(e, self.params, h, policy, d)["score"],
                                   exhaustive(e, self.params, h, policy, d), places=12)

    def test_zero_hours_removes_nvarc_for_every_policy(self):
        e = Exposure(0.6, 0.4, 0.5)
        scores = [expected(e, self.params, 0, policy)["score"] for policy in ("nvarc", "followup", "choice")]
        self.assertEqual(len(set(scores)), 1)
        self.assertAlmostEqual(scores[0], 0.6*0.4 + 0.4*0.6*0.1)

    def test_nvarc_only_credits_two_answers_and_reached_is_not_valid(self):
        self.assertAlmostEqual(expected(Exposure(0, 0, 0), self.params, 5)["score"], 0.29)
        # A terminal response without an answer contributes zero exposure.
        self.assertEqual(expected(Exposure(0, 0, 0), self.params, 0)["score"], 0)

    def test_displaced_candidate_is_not_credited_as_oracle_union(self):
        e = Exposure(1, 1, 0.5)
        n = expected(e, self.params, 5, "nvarc")["score"]
        f = expected(e, self.params, 5, "followup")["score"]
        self.assertAlmostEqual(n, 0.52)
        self.assertAlmostEqual(f, 0.46)
        self.assertLess(n, 0.4 + 0.6*(0.2 + 0.1 - 0.2*0.1))
        # With no F, both policies retain N as the second candidate.
        self.assertEqual(expected(Exposure(1, 0, 0.5), self.params, 5, "nvarc")["score"],
                         expected(Exposure(1, 0, 0.5), self.params, 5, "followup")["score"])

    def test_calibration_uses_one_mean_for_both_replicates(self):
        no_sg, sg = Exposure(0.4, 0, 0.54), Exposure(0.36, 0.29, 0.54)
        p = calibrate(no_sg, sg)
        baseline = expected(no_sg, p, 5)["score"]
        self.assertAlmostEqual(baseline, 0.37775)
        self.assertAlmostEqual(expected(sg, p, 5, "followup")["score"], 0.3403)
        self.assertLess(abs(baseline - 0.3694), 0.02)
        self.assertLess(abs(baseline - 0.3861), 0.02)

    def test_bad_confidence_can_lose_and_good_confidence_can_gain(self):
        e = Exposure(0.8, 0.6, 0.5)
        base = expected(e, self.params, 5)["score"]
        good = expected(e, self.params, 5, "choice", low_ratio=0)["score"]
        bad = expected(e, self.params, 5, "choice", low_ratio=1)["score"]
        self.assertGreater(good, base)
        self.assertLess(bad, base)

    def test_infeasible_probabilities_are_rejected(self):
        for kwargs in [{"first": float("nan"), "second": 0, "offline_first_accuracy": 0.5},
                       {"first": 0.2, "second": 0.3, "offline_first_accuracy": 0.5}]:
            with self.assertRaises(ValueError):
                Exposure(**kwargs)
        with self.assertRaises(ValueError):
            Parameters(0.2, 0.1, 0.29, 0.5, 0.1, 0.5)
        with self.assertRaises(ValueError):
            calibrate(Exposure(0.5, 0, 0.5), Exposure(0.5, 0, 0.5))

    def test_time_curve_is_continuous_and_coverage_stays_feasible(self):
        dose = Dose(early_exponent=0.25, early_quality_boost=2)
        for h in (2.3, 5):
            left, right = dose.at(h - 1e-9), dose.at(h + 1e-9)
            for x, y in zip(left, right):
                self.assertAlmostEqual(x, y, places=7)
        for a, c in itertools.product([0, 0.2, 0.8, 1], repeat=2):
            self.assertAlmostEqual(coverage_joint(a, c, -1), max(0, a + c - 1))
            self.assertAlmostEqual(coverage_joint(a, c, 1), min(a, c))

    def test_early_bank_cannot_exceed_fast_bank_total_correct_mass(self):
        for exponent, boost in itertools.product([0.25, 1, 1.5], [1, 1.5, 2]):
            dose = Dose(early_exponent=exponent, early_quality_boost=boost)
            for step in range(101):
                coverage, quality = dose.at(2.3 * step / 100)
                self.assertLessEqual(coverage * quality, dose.fast_quality + 1e-12)


class CurveTests(unittest.TestCase):
    def test_task_weighting_and_deduplicated_followup_opportunities(self):
        sol = {"a": [[[1]]], "b": [[[2]], [[2]], [[2]]]}
        metrics = bank_metrics(["a", "b"], {(0, 0): [[[1]], [[3]]]}, sol)
        self.assertEqual(metrics["macro_first"], 0.5)
        self.assertEqual(metrics["outputs_first"], 0.25)
        self.assertEqual(metrics["macro_followup_gain"], 0)

    def test_curve_builder_is_reproducible_and_label_blind(self):
        ch = {"a": {"test": [{"input": [[1]]}]}, "b": {"test": [{"input": [[2]]}]}}
        sol = {"a": [[[1]]], "b": [[[2]]]}
        samples = {"a": [OutputSample(50000, [[1]], second_tokens=3000, second_grid=[[3]])],
                   "b": [OutputSample(50000, [[2]], second_tokens=3000, second_grid=[[4]])]}
        opts = dict(rates=[(16, 370)], shares=[0, 5], proxy_counts=[2], hidden_tasks=20, replicates=3)
        one = build(ch, sol, [samples], **opts)
        two = build(ch, {"a": [[[9]]], "b": [[[9]]]}, [samples], **opts)
        self.assertEqual(one, build(ch, sol, [samples], **opts))
        for r1, r2 in zip(one["rows"], two["rows"]):
            for key in ("outputs_reached", "completion_tokens", "macro_first", "macro_second"):
                self.assertEqual(r1[key], r2[key])
        changed = {**samples, "a": [OutputSample(50001, [[1]])]}
        with self.assertRaises(ValueError):
            build(ch, sol, [samples, changed], **opts)


if __name__ == "__main__":
    unittest.main()
