"""Contract regressions for leakage exclusion and verification acceptance."""
import unittest
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common import audit_target, digest, execute, grid_ok, turn_costs, verify_predictions, verify_training
from grade import grade_candidate, normalize_color_names
from generate import run_task
from prepare import expansion_ids, select

RULE = "Preserve the whole input canvas and every color in its original position."
IDENTITY = "def transform(grid):\n    return [row[:] for row in grid]\n"


class TeacherContracts(unittest.TestCase):
    def test_selection_is_failed_task_level_and_deterministic(self):
        challenges = {"train-a": {"test": [{"input": [[1]]}, {"input": [[2]]}]},
                      "train-b": {"test": [{"input": [[3]]}]}}
        solutions = {"train-a": [[[1]], [[2]]], "train-b": [[[3]]]}
        snapshot = {"records": [{"task": "train-a", "test_index": 0, "attempt": 1, "finish": "stop"},
                                 {"task": "train-a", "test_index": 1, "attempt": 1, "finish": "stop"},
                                 {"task": "train-b", "test_index": 0, "attempt": 1, "finish": "stop"}],
                    "submission": {"train-a": [{"attempt_1": [[0]]}, {"attempt_1": [[2]]}],
                                   "train-b": [{"attempt_1": [[3]]}]}}
        first = select(snapshot, challenges, solutions, {"eval-only"}, count=1)
        self.assertEqual(first[0], ["train-a"])
        self.assertEqual(first[1], {"train-a": [0]})
        self.assertEqual(first[2]["correct_outputs"], 2)
        snapshot["records"].reverse()
        self.assertEqual(first, select(snapshot, challenges, solutions, {"eval-only"}, count=1))
        with self.assertRaisesRegex(ValueError, "overlap"):
            select(snapshot, challenges, solutions, {"train-a"}, count=1)
        snapshot["records"][0].update({"finish": None, "error": "HTTP 400"})
        corrected = select(snapshot, challenges, solutions, {"eval-only"}, count=1)
        self.assertEqual(corrected[0], ["train-a"])
        self.assertEqual(corrected[2]["completed_outputs"], 2)
        self.assertEqual(len(corrected[2]["source_errors_excluded"]), 1)
        snapshot["records"].append(snapshot["records"][0])
        with self.assertRaisesRegex(ValueError, "unique first attempts"):
            select(snapshot, challenges, solutions, {"eval-only"}, count=1)

    def test_program_cannot_substitute_direct_grid_for_rule(self):
        task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
        candidate = {"explanation": RULE, "program": IDENTITY, "predicted_test_outputs": [[[3]]],
                     "generation_error": None, "turns": [{"usage": {"output_tokens": 1}, "tools": [], "error": None}]}
        grade = grade_candidate(candidate, task, [[[3]]])
        self.assertTrue(grade["training_pairs_exact"])
        self.assertTrue(grade["predicted_test_grids_exact"])
        self.assertFalse(grade["program_prediction_consistent"])
        self.assertFalse(grade["program_test_grids_exact"])
        self.assertFalse(grade["verified"])
        candidate["predicted_test_outputs"] = [[[2]]]
        self.assertTrue(grade_candidate(candidate, task, [[[2]]])["verified"])
        candidate["predicted_test_outputs"] = [[[3]]]
        alternative = grade_candidate(candidate, task, [[[2]]])
        self.assertTrue(alternative["program_test_grids_exact"])
        self.assertFalse(alternative["verified"])

    def test_immutable_and_deterministic_contracts(self):
        task = {"train": [{"input": [[1]], "output": [[2]]}]}
        mutation = "def transform(grid):\n    grid[0][0] = 2\n    return grid\n"
        self.assertFalse(verify_training({"explanation": RULE, "program": mutation}, task)["passed"])
        varying = "counter = 0\ndef transform(grid):\n    global counter\n    counter += 1\n    return [[counter]]\n"
        self.assertFalse(verify_training({"explanation": RULE, "program": varying}, task)["passed"])

    def test_feedback_dependencies_and_io_are_rejected(self):
        for program in ("import os\n" + IDENTITY, "def transform(grid):\n    return eval('[]')\n"):
            self.assertTrue(audit_target({"explanation": RULE, "program": program}))
        self.assertTrue(audit_target({"explanation": "The previous attempt missed a colored cell; this corrects that feedback.",
                                      "program": IDENTITY}))
        self.assertFalse(grid_ok([[True]]))
        self.assertFalse(grid_ok([[10]]))
        self.assertFalse(grid_ok([[1], [1, 2]]))

    def test_runtime_has_no_repository_or_home_access(self):
        # Exercise actual isolation as well as the static I/O denylist.
        program = "def transform(grid):\n    return open('/home/jcole75/arc2026/data/arc-agi-2_training_solutions.json').read()\n"
        result = execute(program, [[[1]]])
        self.assertIn("FileNotFoundError", result["error"])

    def test_color_alias_correction_uses_only_explicit_palette_number(self):
        original = "Gray cells (6) form a strip. Keep cyan (8), red (2), and blue pixels (1)."
        normalized, changes = normalize_color_names(original)
        self.assertEqual(normalized, "Magenta cells (6) form a strip. Keep cyan (8), red (2), and blue pixels (1).")
        self.assertEqual(len(changes), 1)
        self.assertEqual(normalize_color_names("The red and blue cells (1) alternate.")[0],
                         "The red and blue cells (1) alternate.")

    def test_cumulative_counters_do_not_double_count_resume_or_internal_requests(self):
        turns = [{"thread": "a", "usage": {"input_tokens": 100, "output_tokens": 30}},
                 {"thread": "b", "usage": {"input_tokens": 90, "output_tokens": 12}},
                 {"thread": "a", "usage": {"input_tokens": 180, "output_tokens": 47}}]
        costs = turn_costs(turns)
        self.assertEqual(costs[-1]["usage"], {"input_tokens": 80, "output_tokens": 17})
        self.assertEqual(sum(t["usage"]["output_tokens"] for t in costs), 59)
        self.assertEqual(costs[0]["usage"]["output_tokens"], 30)
        self.assertEqual(costs[-1]["raw_cumulative_cli_usage"]["output_tokens"], 47)
        with self.assertRaisesRegex(ValueError, "regressed"):
            turn_costs([turns[0], {"thread": "a", "usage": {"output_tokens": 29}}])

    def test_expansion_is_entire_frozen_complement(self):
        ranked = [f"task-{i}" for i in range(162)]
        self.assertEqual(expansion_ids(ranked, ranked[:50], 112), ranked[50:])
        for pilot, count in ((ranked[1:51], 112), (ranked[:50], 111)):
            with self.assertRaises(ValueError):
                expansion_ids(ranked, pilot, count)

    def test_prediction_agreement_requires_no_gold_answers(self):
        task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
        self.assertFalse(verify_predictions({"program": IDENTITY, "predicted_test_outputs": [[[3]]]}, task)["passed"])
        self.assertTrue(verify_predictions({"program": IDENTITY, "predicted_test_outputs": [[[2]]]}, task)["passed"])

    def test_retry_budget_is_shared_and_never_uses_gold_feedback(self):
        task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
        args = SimpleNamespace(max_repairs=2, model="test", effort="low")
        for recover in (True, False):
            prompts = []
            def turn(prompt, thread, args, cwd, env, prefix):
                prompts.append(prompt)
                grid = [[2]] if recover and len(prompts) == 2 else [[3]]
                return {"thread": "fake", "text": json.dumps({"explanation": RULE, "program": IDENTITY,
                        "predicted_grid": grid}), "usage": {"output_tokens": len(prompts)}, "tools": [],
                        "error": None, "seconds": 0, "prompt_sha256": digest(prompt)}
            with tempfile.TemporaryDirectory() as name:
                out = Path(name)
                (out / "candidates").mkdir()
                with patch("generate.cli_turn", side_effect=turn):
                    run_task("fixture", task, args, out, {}, threading.Event())
                candidate = json.loads((out / "candidates/fixture.json").read_text())
            self.assertEqual(len(prompts), 2 if recover else 3)
            self.assertEqual(candidate["label_free_prediction_check"]["passed"], recover)
            self.assertTrue(all("No test answer labels were used" in p for p in prompts[1:]))
            self.assertTrue(all("supplied_output" not in p for p in prompts[1:]))


if __name__ == "__main__":
    unittest.main()
