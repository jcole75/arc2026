import unittest

from scripts.audit_nemotron_sft_arc_corpus import prompt_grid_signature, task_query_signature


class TestNemotronSftAudit(unittest.TestCase):
    def test_prompt_signature_matches_task_query(self):
        task = {
            "train": [{"input": [[0, 1], [1, 0]], "output": [[1], [1]]}],
            "test": [{"input": [[2, 2]]}],
        }
        prompt = """Please solve this ARC-AGI problem:
**Allowed Tools:** ['arc_python_executor']

Train Example 1:

Input:
0 1
1 0

Output:
1
1

Test Input:
2 2
"""
        self.assertEqual(prompt_grid_signature(prompt), task_query_signature(task, 0))

    def test_prompt_signature_rejects_ragged_grid(self):
        self.assertIsNone(prompt_grid_signature("Input:\n0 1\n1\n"))

    def test_prompt_signature_without_grids_is_none(self):
        self.assertIsNone(prompt_grid_signature("solve this"))


if __name__ == "__main__":
    unittest.main()
