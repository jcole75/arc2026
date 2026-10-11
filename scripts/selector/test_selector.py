"""Semantic checks for leakage boundaries, two-slot behavior, and export parity."""
import copy
import unittest

import numpy as np

from build_dataset import build, CHAIN
from score import SCHEMA, feature_rows, select, trace_summary
from train import fit, predict, split_tasks


TRAIN = [{"input": [[1, 2]], "output": [[2, 1]]}]
A, B, C = [[1, 2]], [[2, 1]], [[3, 4]]


class SelectorContracts(unittest.TestCase):
    def candidates(self):
        return [{"grid": A, "source": "direct", "record": {"parsed": True, "usage": {"completion_tokens": 80}}},
                {"grid": B, "source": "followup", "record": {"parsed": True, "usage": {"completion_tokens": 8}}},
                {"grid": C, "source": "nvarc", "rank": 1, "kgmon": -.3}]

    def test_gold_and_metadata_cannot_change_features(self):
        a = self.candidates()
        b = copy.deepcopy(a)
        for c in b:
            c.update(correct=True, gold=C, task="private-id", test_output=C)
            c.setdefault("record", {}).update(correct=True, gold=C, score=999, error="gold is C")
        self.assertEqual(feature_rows(a, TRAIN, A)[1], feature_rows(b, TRAIN, A)[1])

    def test_trace_markers_ignore_prior_conversation(self):
        a = {"reasoning": "Maybe check the alternative.", "content": "[[2,1]]", "messages": []}
        b = {**a, "messages": [{"role": "assistant", "reasoning": "check " * 1000}]}
        self.assertEqual(trace_summary(a), trace_summary(b))

    def test_agreement_deduplicates_slots_and_preserves_sources(self):
        c = self.candidates() + [{"grid": A, "source": "followup"}, {"grid": A, "source": "nvarc"}]
        pool, features = feature_rows(c, TRAIN, A)
        self.assertEqual(len(pool), 3)
        self.assertEqual(features[0]["first_followup_agreement"], 1)
        self.assertEqual(features[0]["nvarc_direct_agreement"], 1)

    def test_order_policy_cannot_displace_baseline_two(self):
        model = {"schema": SCHEMA, "features": ["source_nvarc"], "mean": [0], "scale": [1], "weights": [10], "intercept": 0}
        slots, _ = select(model, self.candidates(), TRAIN, A, policy="order")
        self.assertEqual({tuple(map(tuple, slots[k])) for k in slots}, {tuple(map(tuple, A)), tuple(map(tuple, B))})
        slots, _ = select(model, self.candidates(), TRAIN, A, policy="rank")
        self.assertEqual(slots["attempt_1"], C)

    def test_missing_model_falls_back_and_does_not_duplicate(self):
        slots, receipt = select(None, self.candidates()[:1] * 2, TRAIN, A)
        self.assertEqual(slots, {"attempt_1": A, "attempt_2": [[0]]})
        self.assertTrue(receipt["fallback"])

    def test_invalid_model_rejected_to_fallback(self):
        bad = {"schema": SCHEMA, "features": ["log_tokens"], "mean": [0], "scale": [0], "weights": [1], "intercept": 0}
        slots, receipt = select(bad, self.candidates(), TRAIN, A)
        self.assertEqual(slots["attempt_1"], A)
        self.assertTrue(receipt["fallback"])

    def test_invalid_grids_filtered_but_real_zero_grid_allowed(self):
        cs = [{"grid": g, "source": "direct"} for g in ([[True]], [[10]], [[]], [[0]], [[1], [2, 3]])]
        pool, _ = feature_rows(cs, TRAIN, A)
        self.assertEqual([p["grid"] for p in pool], [[[0]]])

    def test_missing_confidence_has_explicit_presence(self):
        _, f = feature_rows(self.candidates(), TRAIN, A)
        self.assertEqual(f[0]["conf_present"], 0)
        self.assertEqual(f[0]["kgmon_present"], 0)
        self.assertEqual(f[2]["kgmon_present"], 1)

    def test_export_scores_equal_numpy_including_clipping(self):
        x = np.asarray([[-2, 1], [0, 1], [1, 0], [4, 1]], float)
        y = np.asarray([0, 0, 1, 1], float)
        model = fit(x, y, np.ones(4), ["log_tokens", "source_direct"], .01)
        test = np.asarray([[-1e6, 1], [3, 0], [1e6, 1]])
        from score import predict_features
        actual = predict_features(model, [dict(zip(model["features"], r)) for r in test])
        np.testing.assert_allclose(actual, predict(model, test), atol=1e-12, rtol=0)

    def test_task_fold_assignment_is_shared_across_runs_and_outputs(self):
        tasks = [f"task{i}" for i in range(20)] * 5
        assignment = split_tasks(tasks, 5, 12)
        self.assertEqual(len(assignment), 20)
        self.assertEqual(sorted(list(assignment.values()).count(f) for f in range(5)), [4] * 5)

    def test_replay_seeds_stay_separate_and_kgmon_binds_to_grid(self):
        ch = {"t": {"train": TRAIN, "test": [{"input": A}]}}
        first = {"task": "t", "test_index": 0, "attempt": 1, "parsed": True}
        base = {"records": [first], "submission": {"t": [{"attempt_1": A, "attempt_2": [[0]]}]}, "traces": {}}
        sg = {"task": "t", "test_index": 0, "first": A, "second": B}
        snapshot = {"runs": {CHAIN: base, "second_guess_1_chain3_eval120": {"records": [sg]},
                             "second_guess_2_chain3_eval120": {"records": [{**sg, "second": C}]}},
                    "nvarc": {"submission.json": {"t": [{"attempt_1": C, "attempt_2": B}]},
                               "nvarc_kgmon_admission.json": {"scores": [{"task_id": "t", "test_index": 0, "baseline_grid": C, "top1_score": -2}]}}}
        data = build(snapshot, ch, {"t": [B]})
        replays = [p for p in data["pools"] if p["family"] == "second_guess"]
        self.assertEqual(len(replays), 2)
        self.assertEqual(replays[0]["features"][1]["kgmon_present"], 0)
        self.assertEqual(replays[0]["features"][2]["kgmon_present"], 1)
        self.assertNotEqual(replays[0]["labels"], replays[1]["labels"])


if __name__ == "__main__":
    unittest.main()
