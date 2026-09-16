#!/usr/bin/env python3
"""Seal the post-hoc Arcgentica nonthinking 12-round diagnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "arcgentica_qwen38_nvfp4_80a900e0_nonthinking_r12_20260915_v8"
RUN = ROOT / "eval_out" / RUN_ID
OUT_JSON = ROOT / "docs/experiments/arcgentica_qwen38_nonthinking_r12_v8_result_20260915.json"
OUT_MD = ROOT / "docs/experiments/arcgentica_qwen38_nonthinking_r12_v8_result_20260915.md"


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    score = read(RUN / "HOST_SCORE.json")
    lifecycle = read(RUN / "status.json")
    attempt = read(RUN / "results/80a900e0/attempt_0.json")
    captures = []
    for folder in sorted((RUN / "http_capture").iterdir()):
        if not folder.is_dir():
            continue
        request = read(folder / "request.body")
        response = read(folder / "response.body")
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = response.get("usage") or {}
        captures.append(
            {
                "sequence": len(captures) + 1,
                "max_completion_tokens": request.get("max_completion_tokens") or request.get("max_tokens"),
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "content_characters": len(message.get("content") or ""),
                "reasoning_characters": len(message.get("reasoning") or message.get("reasoning_content") or ""),
                "request_sha256": sha(folder / "request.body"),
                "response_sha256": sha(folder / "response.body"),
            }
        )
    result = {
        "schema": "arcgentica-qwen38-nonthinking-r12-v8-result-v1",
        "status": "sealed_negative_posthoc_interface_diagnostic",
        "run_id": RUN_ID,
        "task_id": "80a900e0",
        "provenance": "exposed post-hoc protocol diagnostic; excluded from efficacy estimates",
        "only_intended_change_from_v7": "ARCGENTICA_MAX_AGENT_ROUNDS 8 to 12",
        "charged_seconds": lifecycle["charged_seconds"],
        "solver_seconds": attempt["time_taken"],
        "inference_rounds": attempt["iteration"],
        "input_tokens": score["input_tokens"],
        "output_tokens": score["output_tokens"],
        "total_tokens": score["total_tokens"],
        "valid_outputs": sum(row.get("valid_outputs", 0) for row in score["task_rows"]),
        "official_top2_points": score["official_top2_points"],
        "training_all_pass": score["task_rows"][0]["training_all_pass"],
        "terminal_error": (attempt.get("error") or "").splitlines()[0],
        "provider_rounds": captures,
        "host_score_sha256": sha(RUN / "HOST_SCORE.json"),
        "agent_trace_sha256": sha(RUN / "logs/80a900e0/0/0/agent-0.log"),
        "finding": (
            "Explicit nonthinking prevented the reasoning-only token-cap failure, and all 12 provider calls stopped "
            "normally. The agent nevertheless spent twelve serial REPL turns re-reading one training task, used "
            "120,030 recorded tokens, and reached neither executable validation nor FinalSolution. Increasing the "
            "round limit from eight to twelve moved the trace from a buggy accuracy call into continued manual "
            "inspection, not a bounded return contract."
        ),
        "decision": "stop_arcgentica_gpu_branch_do_not_promote_or_raise_round_cap_again",
        "query_labels_deployed": False,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Arcgentica Qwen3.8 v8 nonthinking diagnostic",
        "",
        "This was an exposed post-hoc interface diagnostic on `80a900e0`; it is excluded from efficacy estimates.",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Charged time | {result['charged_seconds']} s |",
        f"| Solver time | {result['solver_seconds']:.1f} s |",
        f"| Provider rounds | {result['inference_rounds']} |",
        f"| Recorded tokens | {result['total_tokens']:,} |",
        f"| Valid outputs | {result['valid_outputs']} |",
        f"| Official top-2 points | {result['official_top2_points']} |",
        "",
        result["finding"],
        "",
        f"Decision: `{result['decision']}`.",
        "",
        "The useful result is mechanistic: `enable_thinking=false` fixed the provider-side reasoning loop, but the "
        "Arcgentica prompt/REPL policy remains far too token-intensive for our solves-per-hour objective.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(OUT_JSON)
    print(OUT_MD)


if __name__ == "__main__":
    main()
