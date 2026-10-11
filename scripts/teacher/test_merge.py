"""Meaningful delivery regressions: C1 premises, fixture memorization, row identity."""
import hashlib
import json
import unittest

from common import canonical, digest
from merge import failure_category, fixture_literals, row_receipts, validate_target

TASK = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
RULE = "Preserve the whole input canvas and every color in its original position."
PROGRAM = "def transform(grid):\n    return [row[:] for row in grid]\n"


def target():
    row = {"task_id": "fixture", "source_task_id": "fixture", "split": "training",
           "challenge_sha256": digest(TASK), "explanation": RULE, "program": PROGRAM,
           "predicted_test_outputs": [[[2]]], "checks": {"training_pairs_exact": True,
           "predicted_test_grids_exact": True, "program_prediction_consistent": True,
           "teacher_isolation_and_completion": True, "verified": True}}
    row["messages"] = [{"role": "user", "content": json.dumps(TASK)}, {"role": "assistant",
                       "content": json.dumps({k: row[k] for k in ("explanation", "program", "predicted_test_outputs")})}]
    return row


class MergeContracts(unittest.TestCase):
    def test_row_hashes_detect_tampering_and_duplicates(self):
        raw = canonical(target()) + b"\n"
        receipts = row_receipts([raw], ["pilot50"])
        self.assertEqual(receipts[0]["row_sha256"], digest(target()))
        self.assertEqual(receipts[0]["row_bytes_sha256"], hashlib.sha256(raw[:-1]).hexdigest())
        changed = target()
        changed["program"] += "# change\n"
        self.assertNotEqual(row_receipts([canonical(changed) + b"\n"], ["pilot50"])[0]["row_sha256"], receipts[0]["row_sha256"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            row_receipts([raw, raw], ["pilot50", "expand112"])

    def test_export_cannot_drop_or_add_prompt_premises(self):
        row = target()
        validate_target(row, TASK)
        row["messages"][0]["content"] = json.dumps({**TASK, "feedback": "an earlier response was wrong"})
        with self.assertRaisesRegex(ValueError, "premises"):
            validate_target(row, TASK)
        row = target()
        row["messages"][1]["content"] = json.dumps({"explanation": RULE})
        with self.assertRaisesRegex(ValueError, "audited fields"):
            validate_target(row, TASK)

    def test_entire_fixture_grid_literal_is_flagged(self):
        grid = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        task = {"train": [{"input": grid, "output": grid}], "test": [{"input": grid}]}
        self.assertEqual(fixture_literals(PROGRAM, task), [])
        self.assertEqual(len(fixture_literals("def transform(grid):\n    return " + repr(grid), task)), 1)

    def test_failures_distinguish_generalization_from_grid_construction(self):
        row = target()
        row["checks"].update({"verified": False, "audit_errors": [], "program_test_grids_exact": True,
                              "predicted_test_grids_exact": False})
        self.assertEqual(failure_category(row), "direct_grid_construction")
        row["checks"]["program_test_grids_exact"] = False
        self.assertEqual(failure_category(row), "wrong_generalized_rule")


if __name__ == "__main__":
    unittest.main()
