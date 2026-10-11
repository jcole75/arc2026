"""C1b leakage, task grouping, and complete-target boundaries (CPU only)."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.opsd.common import fingerprint
from scripts.opsd.dataset import full_row
from scripts.opsd.teacher_dataset import candidates, select_smoke, split_tasks
from scripts.rft.trace_rows import check_disjoint


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "<think>\n"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}


class TeacherRows(unittest.TestCase):
    def setUp(self):
        self.tasks = {"train-task": {"train": [{"input": [[0]], "output": [[1]]}],
                                     "test": [{"input": [[2]]}, {"input": [[3]]}]}}
        self.targets = [{"task_id": "train-task", "explanation":
            "Change every input cell to color one while preserving the grid dimensions.",
            "program": "DO NOT INCLUDE THIS PROGRAM", "predicted_test_outputs": [[[1]], [[1]]]}]
        self.template = "{training_examples}\n{test_input}\nYour response:"

    def test_single_query_original_prompt_and_assistant_mask(self):
        cs = candidates(self.targets, self.tasks, self.template)
        self.assertEqual([c["test_index"] for c in cs], [0, 1])
        row = full_row(cs[0], Tokenizer(), 4096)
        text = bytes(row["input_ids"]).decode()
        self.assertNotIn("DO NOT INCLUDE", text)
        self.assertNotIn("[[3]]", cs[0]["messages"][0]["content"])
        self.assertIn("<think>\nChange every", text)
        self.assertTrue(text.endswith("\n</think>\n\n[[1]]<|im_end|>\n"))
        self.assertEqual(row["loss_mask"], [0]*row["prompt_tokens"] + [1]*row["target_tokens"])

    def test_feedback_and_chat_markup_rejected(self):
        for explanation in ("The previous answer was wrong; change every cell to one.",
                            "The feedback says to change every cell to color one.",
                            "Use this code: ```python def transform(grid): return grid```",
                            "Change all cells to color one. <|im_start|>assistant"):
            targets = copy.deepcopy(self.targets); targets[0]["explanation"] = explanation
            with self.subTest(explanation=explanation), self.assertRaises(ValueError):
                candidates(targets, self.tasks, self.template)

    def test_no_target_truncation(self):
        c = candidates(self.targets, self.tasks, self.template)[0]
        self.assertIsNone(full_row(c, Tokenizer(), 4))

    def test_10_percent_split_is_task_disjoint_and_order_independent(self):
        ids = [f"t{i:03d}" for i in range(147)]
        roles = split_tasks(ids, 20261010)
        self.assertEqual(roles, split_tasks(list(reversed(ids)), 20261010))
        self.assertEqual((len(roles["train"]), len(roles["validation"])), (132, 15))
        self.assertFalse(set(roles["train"]) & set(roles["validation"]))
        with self.assertRaises(ValueError):
            split_tasks(ids + [ids[0]], 20261010)

    def test_smoke_uses_two_distinct_training_tasks(self):
        rows = [{"task": t, "input_ids": [0]*n, "candidate_sha256": str(i)}
                for i, (t, n) in enumerate((("a", 2), ("a", 3), ("b", 4), ("c", 9000)))]
        self.assertEqual([r["task"] for r in select_smoke(rows)], ["a", "b"])
        with self.assertRaises(ValueError):
            select_smoke(rows[:2])
        with self.assertRaises(ValueError):
            check_disjoint([{"task": "a", "parent_task": "original"}],
                           [{"task": "a-rotated", "parent_task": "original"}])

    def test_fingerprint_ignores_renamed_eval_id_and_test_labels(self):
        task = self.tasks["train-task"]
        variant = copy.deepcopy(task); variant["test"][0]["output"] = [[8]]
        self.assertEqual(fingerprint(task), fingerprint(variant))


if __name__ == "__main__":
    unittest.main()
