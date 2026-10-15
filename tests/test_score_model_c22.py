"""Offline C22 semantics: score binding, held-out calibration, overlap and slots."""
import copy
import unittest

from scripts.score_model.c22 import (
    allocation_score, best_threshold, canonical_hash, crossfit, feature_rows,
    feasible_direct_interval, fit_overlap, grid_valid, route_score, selection_stats, split_confidence, wilson,
)


class ConfidenceTests(unittest.TestCase):
    def test_binding_counts_and_genuine_zero(self):
        sub = {"a": [{"attempt_1": [[0]], "attempt_2": [[1]]}]}
        receipt = {"metric": "score_kgmon", "labels_used_for_selection": False,
                   "baseline_submission_sha256": canonical_hash(sub),
                   "all_rows": [{"task_id": "a", "test_index": 0, "baseline_grid": [[0]],
                                 "top1_score": 1.5, "score_sample_count": 6, "decoded_sample_count": 8}]}
        row = feature_rows(sub, receipt)[0]
        self.assertTrue(grid_valid([[0]]))
        self.assertEqual(row["vote_share"], .75)
        self.assertEqual(row["top1_votes"], 6)
        bad = copy.deepcopy(receipt)
        bad["all_rows"][0]["baseline_grid"] = [[2]]
        with self.assertRaises(ValueError):
            feature_rows(sub, bad)
        bad = copy.deepcopy(sub)
        bad["a"][0]["attempt_1"] = [[2]]
        with self.assertRaises(ValueError):
            feature_rows(bad, receipt)

    def test_missing_confidence_stays_unknown_in_full_denominator(self):
        sub = {"a": [{"attempt_1": [[2]], "attempt_2": [[1]]}]}
        receipt = {"metric": "score_kgmon", "labels_used_for_selection": False,
                   "baseline_submission_sha256": canonical_hash(sub), "all_rows": []}
        rows = feature_rows(sub, receipt)
        rows[0]["correct"] = True
        self.assertEqual(selection_stats(rows, "kgmon", 0)["fraction_outputs"], 0)

    def test_threshold_never_splits_ties(self):
        rows = [{"task": str(k), "correct": k < 4, "kgmon": 1} for k in range(5)]
        picked = best_threshold(rows, "kgmon", [1])
        self.assertEqual(picked["selected"], 5)
        self.assertEqual(picked["precision"], .8)
        self.assertIsNone(best_threshold(rows, "kgmon", [1], certified=True))

    def test_crossfit_selection_does_not_use_test_labels(self):
        rows = [{"task": str(k), "correct": True, "kgmon": 8} for k in range(30)]
        first = crossfit(rows, "kgmon")
        held = set(first["folds"][0]["held_out_tasks"])
        changed = [{**r, "correct": False if r["task"] in held else r["correct"]} for r in rows]
        second = crossfit(changed, "kgmon")
        self.assertEqual(first["folds"][0]["training_choice"], second["folds"][0]["training_choice"])
        self.assertLess(second["folds"][0]["test_correct"], first["folds"][0]["test_correct"])

    def test_wilson_zero_and_small_perfect_cohorts(self):
        self.assertIsNone(wilson(0, 0))
        self.assertLess(wilson(5, 5)[0], .8)
        self.assertGreater(wilson(20, 20)[0], .8)


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.fit = fit_overlap(.65, .5, (.75, .6), n1=.261, n2=.29)

    def test_n16_anchor_and_x_are_reproduced(self):
        self.assertAlmostEqual(allocation_score(.65, .5, self.fit, .261, .29), .3708)
        observed = .75*.3+.6*.7*.1
        fit = fit_overlap(.65, .5, (.75, .6), direct_score=observed, f=.1)
        self.assertAlmostEqual(fit["parameters"]["p_direct"], .3)
        self.assertAlmostEqual(allocation_score(.65, .5, fit, .261, .29), .3708)

    def test_slot_permutation_preserves_pair_but_displacement_changes_it(self):
        self.assertEqual(allocation_score(.65, .5, self.fit, .261, .29, "retain_n"),
                         allocation_score(.65, .5, self.fit, .261, .29, "n_first_high"))
        self.assertNotEqual(allocation_score(.65, .5, self.fit, .261, .29, "retain_n"),
                            allocation_score(.65, .5, self.fit, .261, .29, "followup_displaces_n"))

    def test_same_observed_union_allows_different_correlations(self):
        other = fit_overlap(.65, .5, (.75, .6), n1=.261, n2=.29, p_prior=.25)
        self.assertAlmostEqual(allocation_score(.65, .5, other, .261, .29), .3708)
        self.assertNotEqual(self.fit["correlation"]["correctness_pearson"],
                            other["correlation"]["correctness_pearson"])

    def test_full_identified_p_interval_includes_both_extreme_overlaps(self):
        lo,hi = feasible_direct_interval(.65,.261,.29)
        for p in (lo,hi):
            fit=fit_overlap(.65,.5,(.75,.6),p_prior=p)
            self.assertAlmostEqual(allocation_score(.65,.5,fit,.261,.29),.3708)
        low_fit=fit_overlap(.65,.5,(.75,.6),p_prior=lo)
        high_fit=fit_overlap(.65,.5,(.75,.6),p_prior=hi)
        self.assertLess(low_fit['correlation']['correctness_pearson'],0)
        self.assertGreater(high_fit['correlation']['correctness_pearson'],0)

    def test_infeasible_fits_and_partitions_are_rejected(self):
        with self.assertRaises(ValueError):
            fit_overlap(.65, .5, (.75, .6), p_prior=.9)
        with self.assertRaises(ValueError):
            split_confidence(self.fit, .8, 1)

    def test_confidence_partition_conserves_joint_marginals(self):
        s = split_confidence(self.fit, .1, .9)
        par = self.fit["parameters"]
        self.assertAlmostEqual(.1*.9+.9*s["n1_low"], par["n_top1"])
        self.assertAlmostEqual(.1*s["p_high"]+.9*s["p_low"], par["p_direct"])
        self.assertAlmostEqual(.1*s["high_pair"]+.9*s["n2_low"], par["n_top2"])

    def test_routing_cannot_create_compute_or_third_slot_credit(self):
        one = route_score(self.fit, .1, .9, .8, .65, strategy="saved_retry")
        keep = route_score(self.fit, .1, .9, .8, .65, strategy="saved_retry", retain_n=True)
        self.assertLessEqual(one["primary_equivalents"]+one["retry_equivalents"], .8+1e-12)
        self.assertGreater(one["retry_low"], 0)
        self.assertNotEqual(one["score"], keep["score"])
        # With insufficient capacity, coverage-first has no retry credit at all.
        first = route_score(self.fit, .1, .9, .8, .65, strategy="coverage_first")
        self.assertEqual(first["retry_low"], 0)
        no_credit = route_score(self.fit, .1, .9, .8, .65, strategy="coverage_first", retain_n=True)
        self.assertEqual(first["score"], no_credit["score"])

    def test_cost_fraction_and_score_fraction_are_distinct(self):
        cheap = route_score(self.fit, .1, .9, .8, .65, high_cost_fraction=.01)
        dear = route_score(self.fit, .1, .9, .8, .65, high_cost_fraction=.1)
        self.assertEqual(cheap['h'], dear['h'])
        self.assertLess(cheap['primary_low'], dear['primary_low'])
        self.assertLessEqual(cheap['primary_equivalents']+cheap['retry_equivalents'], .8+1e-12)


if __name__ == "__main__":
    unittest.main()
