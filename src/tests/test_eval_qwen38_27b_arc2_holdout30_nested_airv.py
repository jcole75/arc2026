#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_scripts_dir = str(ROOT / "scripts")
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from scripts.eval_qwen38_27b_arc2_holdout30_nested_airv import (
    DIRECT_SYSTEM_PROMPT,
    NEMOTRON_SFT_SYSTEM_PROMPT,
    PersistentPythonSession,
    chat_completion,
    execute_tool_call,
    setup_tool_environment,
    aggregate_query_views,
    transform_task,
    vote_top2_predictions,
    parse_attempts_from_text,
    parse_committed_candidates,
    is_context_limit_error,
    run_chat_with_tools,
    grids_equal,
    build_direct_user_prompt,
    build_nemotron_sft_user_prompt,
    build_user_prompt,
)
from src.modules.arc_tools import rot90, rot180, rot270, identity, GEOM_TRANSFORMS


class TestNestedAIRV(unittest.TestCase):
    def test_direct_prompt_does_not_advertise_python_tool(self):
        self.assertNotIn("run_python", DIRECT_SYSTEM_PROMPT)
        self.assertIn("\\boxed{solution}", DIRECT_SYSTEM_PROMPT)
        self.assertIn("values separated by spaces", DIRECT_SYSTEM_PROMPT)

    def test_chat_completion_supports_vllm_lightning_controls(self):
        with patch(
            "scripts.eval_qwen38_27b_arc2_holdout30_nested_airv.http_json",
            return_value={"choices": []},
        ) as request:
            chat_completion(
                "http://127.0.0.1:8000",
                [{"role": "user", "content": "test"}],
                model_name="nemotron-lightning-arc",
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                presence_penalty=1.5,
                repetition_penalty=1.0,
                request_seed=20260823,
                reasoning_control="none",
                chat_template_thinking="on",
                force_nonempty_content=True,
            )

        payload = request.call_args.args[1]
        self.assertEqual(payload["model"], "nemotron-lightning-arc")
        self.assertEqual(payload["temperature"], 1.0)
        self.assertEqual(payload["top_p"], 0.95)
        self.assertEqual(payload["top_k"], 20)
        self.assertEqual(payload["min_p"], 0.0)
        self.assertEqual(payload["presence_penalty"], 1.5)
        self.assertEqual(payload["repetition_penalty"], 1.0)
        self.assertEqual(payload["seed"], 20260823)
        self.assertNotIn("reasoning_budget", payload)
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(
            payload["chat_template_kwargs"],
            {"enable_thinking": True, "force_nonempty_content": True},
        )

    def test_chat_completion_sends_supported_vllm_thinking_budget(self):
        with patch(
            "scripts.eval_qwen38_27b_arc2_holdout30_nested_airv.http_json",
            return_value={"choices": []},
        ) as request:
            chat_completion(
                "http://127.0.0.1:8000",
                [{"role": "user", "content": "test"}],
                reasoning_budget=-1,
                reasoning_effort="low",
                thinking_token_budget=4096,
                chat_template_thinking="on",
            )

        payload = request.call_args.args[1]
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(payload["thinking_token_budget"], 4096)
        self.assertNotIn("reasoning_budget", payload)
        self.assertNotIn("reasoning_budget_tokens", payload)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})

    def test_chat_completion_halves_output_budget_on_context_limit(self):
        context_error = RuntimeError(
            "HTTP 400: This model's maximum context length is 262144 tokens. "
            "However, you requested 65536 output tokens and your prompt contains "
            "at least 196609 input tokens"
        )
        with patch(
            "scripts.eval_qwen38_27b_arc2_holdout30_nested_airv.http_json",
            side_effect=[context_error, {"choices": [], "usage": {}}],
        ) as request:
            result = chat_completion(
                "http://127.0.0.1:8000",
                [{"role": "user", "content": "test"}],
                max_tokens=65536,
            )

        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args_list[0].args[1]["max_tokens"], 65536)
        self.assertEqual(request.call_args_list[1].args[1]["max_tokens"], 32768)
        self.assertEqual(
            result["_airv_context_caps"],
            [
                {
                    "context_limit": 262144,
                    "reported_input_tokens_at_least": 196609,
                    "requested_max_tokens": 65536,
                    "retry_max_tokens": 32768,
                }
            ],
        )
        self.assertTrue(is_context_limit_error("Context-limited completion retries exhausted"))

    def test_chat_completion_does_not_retry_when_prompt_alone_fills_context(self):
        context_error = RuntimeError(
            "HTTP 400: This model's maximum context length is 32768 tokens. "
            "However, you requested 12288 output tokens and your prompt contains "
            "at least 46321 input tokens"
        )
        with patch(
            "scripts.eval_qwen38_27b_arc2_holdout30_nested_airv.http_json",
            side_effect=context_error,
        ) as request:
            with self.assertRaisesRegex(
                RuntimeError,
                "Context-limited completion retries exhausted",
            ):
                chat_completion(
                    "http://127.0.0.1:8000",
                    [{"role": "user", "content": "test"}],
                    max_tokens=12288,
                )

        self.assertEqual(request.call_count, 1)

    def test_run_chat_preserves_committed_candidate_after_context_exhaustion(self):
        tool_response = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "arc_python_executor",
                                    "arguments": '{"code":"commit_candidate(identity)"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }
        context_error = RuntimeError("Context-limited completion retries exhausted")
        committed = (
            "CANDIDATE_BASE_OK=true\n"
            "CANDIDATE_ATTEMPT_1=[[1,2],[3,4]]\n"
            "CANDIDATE_ATTEMPT_2=[[1,2],[3,4]]\n"
        )
        with (
            patch(
                "scripts.eval_qwen38_27b_arc2_holdout30_nested_airv.chat_completion",
                side_effect=[tool_response, context_error, context_error],
            ),
            patch(
                "scripts.eval_qwen38_27b_arc2_holdout30_nested_airv.execute_tool_call",
                return_value=committed,
            ),
        ):
            _last, _content, _reasoning, _usage, trace = run_chat_with_tools(
                "http://127.0.0.1:8000",
                [{"role": "user", "content": "solve"}],
                Path("/tmp"),
                ROOT,
                tools=[{"type": "function", "function": {"name": "arc_python_executor"}}],
                max_tool_rounds=2,
            )

        self.assertTrue(
            any(item.get("event") == "context_exhausted_after_tools" for item in trace)
        )
        self.assertEqual(
            parse_committed_candidates(trace),
            ([[1, 2], [3, 4]], [[1, 2], [3, 4]]),
        )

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

    def test_all_eight_outer_views_round_trip_rectangular_task(self):
        task = {
            "train": [
                {
                    "input": [[1, 2, 3], [4, 5, 6]],
                    "output": [[7, 8], [9, 0], [1, 2]],
                }
            ],
            "test": [{"input": [[3, 4, 5], [6, 7, 8]]}],
        }
        self.assertEqual(
            set(GEOM_TRANSFORMS),
            {"identity", "rot90", "rot180", "rot270", "hmirror", "vmirror", "dmirror", "cmirror"},
        )
        for view_name, (fwd, inv) in GEOM_TRANSFORMS.items():
            with self.subTest(view=view_name):
                augmented = transform_task(task, fwd)
                self.assertEqual(inv(augmented["train"][0]["input"]), task["train"][0]["input"])
                self.assertEqual(inv(augmented["train"][0]["output"]), task["train"][0]["output"])
                self.assertEqual(inv(augmented["test"][0]["input"]), task["test"][0]["input"])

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

    def test_three_of_four_consensus_gate_uses_canonical_votes(self):
        winner = [[1, 2], [3, 4]]
        dissent = [[5, 6], [7, 8]]
        records = [
            {"canonical_att1": grid, "seconds": 1, "usage": {}}
            for grid in (winner, winner, winner, dissent)
        ]
        aggregate = aggregate_query_views(
            "task",
            0,
            winner,
            records,
            consensus_min_votes=3,
        )
        self.assertTrue(aggregate["consensus_accepted"])
        self.assertEqual(aggregate["consensus_votes"], 3)
        self.assertEqual(aggregate["attempt_1"], winner)

    def test_parse_attempts_json(self):
        text = "Here is the result: {\"attempt_1\": [[1, 2], [3, 4]], \"attempt_2\": [[5, 6], [7, 8]]}"
        att1, att2 = parse_attempts_from_text(text)
        self.assertEqual(att1, [[1, 2], [3, 4]])
        self.assertEqual(att2, [[5, 6], [7, 8]])

    def test_parse_attempts_rejects_python_tool_text(self):
        text = "<tool_call><parameter=code>x = [[1,2],[3,4]]</parameter></tool_call>"
        self.assertEqual(parse_attempts_from_text(text), (None, None))

    def test_parse_attempts_accepts_nvidia_boxed_grid_in_direct_mode(self):
        text = "\\boxed{\n1 2 3\n4 5 6\n}"
        self.assertEqual(
            parse_attempts_from_text(text, allow_grid_fallback=True),
            ([[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]),
        )

    def test_parse_attempts_rejects_flattened_oversize_grid(self):
        text = "[[" + ",".join("1" for _ in range(31)) + "]]"
        self.assertEqual(
            parse_attempts_from_text(text, allow_grid_fallback=True),
            (None, None),
        )

    def test_direct_user_prompt_matches_public_nvidia_arc_shape(self):
        task = {
            "train": [{"input": [[1, 2]], "output": [[3], [4]]}],
            "test": [{"input": [[5, 6]]}],
        }
        prompt = build_direct_user_prompt(task, 0)
        self.assertIn("Train Example 1:\n\nInput:\n12\n\nOutput:\n3\n4", prompt)
        self.assertTrue(prompt.endswith("Test Input:\n\n56\n\n"))

    def test_nemotron_sft_prompt_matches_public_tool_profile(self):
        task = {
            "train": [{"input": [[1, 2]], "output": [[3], [4]]}],
            "test": [{"input": [[5, 6]]}],
        }
        prompt = build_nemotron_sft_user_prompt(task, 0)
        self.assertIn("**Allowed Tools:** ['arc_python_executor']", prompt)
        self.assertIn("Train Example 1:\n\nInput:\n1 2\n\nOutput:\n3\n4", prompt)
        self.assertTrue(prompt.endswith("Test Input:\n\n5 6\n\n"))
        self.assertIn("MUST call one of the available tools", NEMOTRON_SFT_SYSTEM_PROMPT)

    def test_arc_python_executor_commits_base_verified_transform(self):
        task = {
            "train": [{"input": [[1, 2]], "output": [[1, 2]]}],
            "test": [{"input": [[3, 4]]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            setup_tool_environment(task, 0, scratch)
            session = PersistentPythonSession(scratch, ROOT)
            try:
                output = execute_tool_call(
                    {
                        "function": {
                            "name": "arc_python_executor",
                            "arguments": '{"code":"```python\\ndef transform(grid): return grid\\n```"}',
                        }
                    },
                    scratch,
                    ROOT,
                    session=session,
                )
            finally:
                session.close()
        self.assertIn("CANDIDATE_BASE_OK=true", output)
        self.assertIn("CANDIDATE_ATTEMPT_1=[[3,4]]", output)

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
