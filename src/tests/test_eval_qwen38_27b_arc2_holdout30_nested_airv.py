#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_scripts_dir = str(ROOT / "scripts")
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from scripts.eval_qwen38_27b_arc2_holdout30_nested_airv import (
    PersistentPythonSession,
    transform_task,
    vote_top2_predictions,
    parse_attempts_from_text,
    parse_committed_candidates,
    grids_equal,
    build_user_prompt,
)
from src.modules.arc_tools import rot90, rot180, rot270, identity, GEOM_TRANSFORMS


class TestNestedAIRV(unittest.TestCase):
    def test_transform_task_rot90(self):
        task = {
            "train": [{"input": [[1, 2], [3, 4]], "output": [[5, 6], [7, 8]]}],
            "test": [{"input": [[9, 0], [1, 2]], "output": [[3, 4], [5, 6]]}],
        }
        fwd, inv = GEOM_TRANSFORMS["rot90"]
        aug = transform_task(task, fwd)
        self.assertEqual(aug["train"][0]["input"], [[3, 1], [4, 2]])
        restored = inv(aug["train"][0]["input"])
        self.assertEqual(restored, [[1, 2], [3, 4]])

    def test_vote_top2_predictions(self):
        g1 = [[1, 2], [3, 4]]
        g2 = [[5, 6], [7, 8]]
        g3 = [[9, 9], [9, 9]]
        candidates = [g1, g2, g1, g3, g1, g2]
        att1, att2, info = vote_top2_predictions(candidates)
        self.assertEqual(att1, g1)
        self.assertEqual(att2, g2)
        self.assertEqual(info["attempt_1_votes"], 3)
        self.assertEqual(info["attempt_2_votes"], 2)

    def test_vote_single_candidate(self):
        g1 = [[1, 2], [3, 4]]
        candidates = [g1, g1]
        att1, att2, info = vote_top2_predictions(candidates)
        self.assertEqual(att1, g1)
        self.assertEqual(att2, g1)
        self.assertEqual(info["unique_candidates"], 1)

    def test_parse_attempts_json(self):
        text = "Here is the result: {\"attempt_1\": [[1, 2], [3, 4]], \"attempt_2\": [[5, 6], [7, 8]]}"
        att1, att2 = parse_attempts_from_text(text)
        self.assertEqual(att1, [[1, 2], [3, 4]])
        self.assertEqual(att2, [[5, 6], [7, 8]])

    def test_parse_attempts_rejects_python_tool_text(self):
        text = "<tool_call><parameter=code>x = [[1,2],[3,4]]</parameter></tool_call>"
        self.assertEqual(parse_attempts_from_text(text), (None, None))

    def test_grids_equal(self):
        self.assertTrue(grids_equal([[1, 2], [3, 4]], [[1, 2], [3, 4]]))
        self.assertFalse(grids_equal([[1, 2], [3, 4]], [[1, 2], [3, 5]]))
        self.assertFalse(grids_equal([[1, 2]], [[1, 2], [3, 4]]))

    def test_persistent_python_session_preserves_namespace_and_reports_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = PersistentPythonSession(Path(tmp), ROOT)
            try:
                self.assertIn("7", session.run("candidate_value = 7\nprint(candidate_value)"))
                self.assertIn("7", session.run("print(candidate_value)"))
                self.assertIn("ValueError", session.run("raise ValueError('expected test error')"))
                self.assertIn("7", session.run("print(candidate_value)"))
            finally:
                session.close()

    def test_parse_committed_candidates(self):
        trace = [{
            "output": (
                "CANDIDATE_BASE_OK=true\n"
                "CANDIDATE_ATTEMPT_1=[[1,2],[3,4]]\n"
                "CANDIDATE_ATTEMPT_2=[[1,2],[3,5]]\n"
            )
        }]
        self.assertEqual(
            parse_committed_candidates(trace),
            ([[1, 2], [3, 4]], [[1, 2], [3, 5]]),
        )


if __name__ == "__main__":
    unittest.main()
