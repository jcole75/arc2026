from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_nvarc_uno_grid_benchmark_repeats.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("nvarc_uno_grid_benchmark_repeats_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_finish_metadata_state_is_reset_between_repetitions(monkeypatch):
    runner = _load_runner()

    class FakeEngine:
        def finalize_output(self, token_ids, stats, sampling_params, detokenize=True):
            return {"token_ids": list(token_ids), "stats": stats}

    class FakeScheduler:
        eos = 99

        def postprocess(self, seqs, token_ids_batch, sampling_params):
            return seqs

    llm_engine_module = types.ModuleType("nano_vllm_uno.engine.llm_engine")
    llm_engine_module.LLMEngine = FakeEngine
    scheduler_module = types.ModuleType("nano_vllm_uno.engine.scheduler")
    scheduler_module.Scheduler = FakeScheduler
    monkeypatch.setitem(sys.modules, "nano_vllm_uno.engine.llm_engine", llm_engine_module)
    monkeypatch.setitem(sys.modules, "nano_vllm_uno.engine.scheduler", scheduler_module)

    engine_cls, original_finalize, scheduler_cls, original_postprocess, begin = (
        runner._install_repeated_output_metadata()
    )
    try:
        params = types.SimpleNamespace(stop_token_ids=[15], ignore_eos=False, max_tokens=4)

        first_seq = types.SimpleNamespace(
            seq_id=4, eos=99, max_completion_tokens=4, num_completion_tokens=1
        )
        begin()
        scheduler_cls.postprocess(FakeScheduler(), [first_seq], [[15]], params)
        first = engine_cls().finalize_output([15], {"forwards": 1}, params)
        assert first["_benchmark_finish_metadata"]["terminal_token_id"] == 15

        second_seq = types.SimpleNamespace(
            seq_id=2, eos=99, max_completion_tokens=4, num_completion_tokens=1
        )
        begin()
        scheduler_cls.postprocess(FakeScheduler(), [second_seq], [[8]], params)
        second = engine_cls().finalize_output([8], {"forwards": 1}, params)
        assert second["_benchmark_finish_metadata"]["terminal_token_id"] is None
        assert second["_benchmark_finish_metadata"]["sequence_id"] == 2
    finally:
        engine_cls.finalize_output = original_finalize
        scheduler_cls.postprocess = original_postprocess


def test_comparison_aggregates_measured_records_and_excludes_warmup():
    runner = _load_runner()
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)
        for case in runner.balanced_cases():
            repetitions = []
            for repetition in range(1, 4):
                repetitions.append(
                    {
                        "repetition": repetition,
                        "generation_seconds": 1.0,
                        "exact_expected_count": 2,
                        "cap_count": 0,
                        "timing_summary": {
                            "decode_step_wall_seconds": 1.0,
                            "model_gpu_seconds": 0.5,
                            "exposed_non_model_seconds": 0.5,
                            "forward_count": 2,
                            "decode_steps": 1,
                            "step_wall_ms_total": 1000.0,
                            "model_gpu_ms_total": 500.0,
                            "exposed_non_model_ms_total": 500.0,
                        },
                        "records": [
                            {"returned_token_count": 10},
                            {"returned_token_count": 11},
                        ],
                    }
                )
            result = {
                "repetitions": repetitions,
                "timing": {
                    "warmup_generation_seconds_excluded": 999.0,
                    "measured_generation_seconds": 3.0,
                },
                "aggregate": {
                    "exact_expected_count_per_repetition": [2, 2, 2],
                },
                # The warm-up has deliberately absurd values.  It must not
                # enter the comparison totals or output-token count.
                "warmup": {
                    "generation_seconds": 999.0,
                    "exact_expected_count": 999,
                    "records": [{"returned_token_count": 9999}],
                },
            }
            case_dir = output / runner.case_name(case)
            case_dir.mkdir()
            (case_dir / "result.json").write_text(json.dumps(result))

        comparison = runner.build_comparisons(output)
        assert comparison["warmup_excluded_from_measured_totals"] is True
        assert comparison["order_balance"] == {"c1": "ABBA", "c15": "BAAB"}
        for row in comparison["comparisons"]:
            for decoder in ("ar_aggregate", "uno_aggregate"):
                aggregate = row[decoder]
                assert aggregate["resident_load_count"] == 2
                assert aggregate["measured_repetition_count"] == 6
                assert aggregate["generation_seconds_total"] == 6.0
                assert aggregate["exact_expected_count_total"] == 12
                assert aggregate["returned_output_tokens_total"] == 126
                assert aggregate["generation_seconds_total"] != 999.0
