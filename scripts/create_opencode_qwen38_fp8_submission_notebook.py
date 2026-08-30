#!/usr/bin/env python3
"""Build production standalone OpenCode notebooks from the audited FP8 gates."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re

import create_nvarc_opencode_ensemble_notebook as ensemble_builder
import create_opencode_qwen38_fp8_tp2x2_easy4_notebook as tp2x2_builder
import create_opencode_qwen38_fp8_tp4_holdout15_notebook as tp4_builder
import create_opencode_qwen38_standalone_notebook as standalone_builder


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = {
    "tp4": ROOT / "notebooks/arc2026-opencode-qwen38-fp8-tp4-65k-c4-production-kaggle.ipynb",
    "tp2x2": ROOT / "notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-c6-fp8kv-production-kaggle.ipynb",
}

DEFAULT_TP2X2_WORKER_CONCURRENCY = 6
DEFAULT_TP2X2_MAX_NUM_SEQS = 3
SUPPORTED_TP2X2_SCHEDULERS = {
    (6, 3),
    (8, 4),
}

SUPPORTED_TP2X2_CAPS = {
    (12288, 1),
    (16384, 16384),
    (28672, 28672),
    (30000, 16384),
    (32768, 16384),
}


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one settings fragment, found {count}: {old}")
    return source.replace(old, new, 1)


def _eval_key_block(settings: str, visible_task_limit: int | None = None) -> str:
    match = re.search(r"EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR", settings, re.DOTALL)
    if match is None:
        raise RuntimeError("standalone visible evaluation key block is missing")
    block = match.group(0)
    if visible_task_limit is None:
        return block
    if visible_task_limit <= 0:
        raise ValueError("visible task limit must be positive")
    list_match = re.search(
        r"EVAL_ONLY_KEYS = (\[.*?\])\n\nCOMPETITION_DIR",
        block,
        re.DOTALL,
    )
    if list_match is None:
        raise RuntimeError("standalone visible task list is missing")
    task_ids = ast.literal_eval(list_match.group(1))
    if visible_task_limit > len(task_ids):
        raise ValueError(
            f"visible task limit {visible_task_limit} exceeds the {len(task_ids)}-task panel"
        )
    selected = task_ids[:visible_task_limit]
    rendered = ",\n    ".join(json.dumps(task_id) for task_id in selected)
    return f"EVAL_ONLY_KEYS = [\n    {rendered},\n]\n\nCOMPETITION_DIR"


def _production_settings(
    source: str,
    topology: str,
    *,
    output_limit: int | None = None,
    precommit_output_limit: int | None = None,
    tp2x2_worker_concurrency: int = DEFAULT_TP2X2_WORKER_CONCURRENCY,
    visible_task_limit: int | None = None,
) -> str:
    source, count = re.subn(
        r"EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR",
        _eval_key_block(standalone_builder.SETTINGS, visible_task_limit),
        source,
        count=1,
        flags=re.DOTALL,
    )
    if count != 1:
        raise RuntimeError("could not restore the visible production panel")
    gate_total_run_seconds = (
        "TOTAL_RUN_SECONDS = 100 * 60"
        if topology == "tp2x2"
        else "TOTAL_RUN_SECONDS = 72 * 60"
    )
    replacements = (
        (gate_total_run_seconds, "TOTAL_RUN_SECONDS = 12 * 3600"),
        (
            'EVALUATION_CHALLENGES_PATH = str(next(Path("/kaggle/input").rglob('
            '"arc-agi-2_evaluation_holdout30_challenges.json")))',
            'EVALUATION_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_challenges.json"',
        ),
        ('ENSEMBLE_OPENCODE_JOB_ORDER = "challenge"', 'ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"'),
    )
    for old, new in replacements:
        source = _replace_once(source, old, new)
    if topology == "tp2x2":
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_CONCURRENCY = 4",
            f"ENSEMBLE_OPENCODE_CONCURRENCY = {tp2x2_worker_concurrency}",
        )
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = False",
            "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True",
        )
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = False",
            "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True",
        )
        # The matched L4 kernels showed that xhigh consumes the entire
        # 16K-30K generation envelope before its first solver edit.  Use the
        # bounded medium/tool-first regime so every admitted task reaches
        # executable code, and cap each task at 30 minutes so six workers can
        # cover all 120 hidden tasks within the twelve-hour notebook window.
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 65536",
            "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 32768",
        )
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 3600",
            "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1800",
        )
        source = _replace_once(
            source,
            'ENSEMBLE_OPENCODE_VARIANT = "xhigh"',
            'ENSEMBLE_OPENCODE_VARIANT = "medium"',
        )
        source = _replace_once(
            source,
            'ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT = "xhigh"',
            'ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT = "medium"',
        )
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = False",
            "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = True",
        )
        selected_caps = (output_limit, precommit_output_limit)
        if selected_caps == (None, None):
            selected_caps = (12288, 1)
        if None in selected_caps or selected_caps not in SUPPORTED_TP2X2_CAPS:
            raise ValueError(
                "unsupported TP2x2 output/precommit cap pair: "
                f"{selected_caps}; expected one of {sorted(SUPPORTED_TP2X2_CAPS)}"
            )
        selected_output, selected_precommit = selected_caps
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 28672",
            f"ENSEMBLE_OPENCODE_OUTPUT_LIMIT = {selected_output}",
        )
        source = _replace_once(
            source,
            "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 28672",
            f"ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = {selected_precommit}",
        )
        if selected_caps in {(30000, 16384), (32768, 16384)}:
            source = _replace_once(
                source,
                "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = True",
                "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False",
            )
    elif output_limit is not None or precommit_output_limit is not None:
        raise ValueError("dynamic cap selection is supported only for TP2x2")
    return source


def _intro(
    topology: str,
    *,
    tp2x2_worker_concurrency: int = DEFAULT_TP2X2_WORKER_CONCURRENCY,
    tp2x2_max_num_seqs: int = DEFAULT_TP2X2_MAX_NUM_SEQS,
) -> str:
    if topology == "tp2x2":
        topology_text = (
            "Two independent TP=2 Qwen3.8-27B FP8 replicas each use two L4s, "
            "a 65K server context with FP8 KV and a 32K agent window, and up to "
            f"{tp2x2_max_num_seqs} admitted sequences; "
            f"{tp2x2_worker_concurrency} task workers fill the "
            f"{2 * tp2x2_max_num_seqs} measured KV-cache slots without "
            "aging extra requests in server queues."
        )
    else:
        topology_text = (
            "One TP=4 Qwen3.8-27B FP8 replica spans all four L4s with a 65K context and four global workers."
        )
    protocol_text = (
        "Each task runs one exact Phase-2 executable-code attempt without the "
        "non-additive direct precommit stage. Medium reasoning, a tool-first "
        "solver instruction, a 12K output ceiling, and a 30-minute task cap "
        "are used so the L4 topology can complete one full hidden pass."
        if topology == "tp2x2"
        else "Each task uses the matched single-view precommit-plus-code protocol."
    )
    return f"""# ARC Prize 2026 — standalone OpenCode Qwen3.8 FP8

Private, offline L4x4 submission candidate. {topology_text}

The topology is generated from the exact runtime and sandbox cells used by
the corresponding four-task Kaggle quality gate. Every hidden task is admitted
in a label-free visible-shortest-job-first order. Each task uses the matched
protocol selected by the GH200 cap sweep and validated by the Kaggle gate.
{protocol_text} Each workspace sees training examples
and visible test inputs, but only the training verifier executes inside the
agent sandbox. The trusted host freezes and applies the solver afterward.

The notebook atomically updates submission.json after each completed task and
keeps the last valid checkpoint at the twelve-hour cutoff. MTP and prefix
caching remain disabled until separately accepted on the real ARC workload.
"""


def build_notebook(
    topology: str,
    *,
    output_limit: int | None = None,
    precommit_output_limit: int | None = None,
    tp2x2_worker_concurrency: int = DEFAULT_TP2X2_WORKER_CONCURRENCY,
    tp2x2_max_num_seqs: int = DEFAULT_TP2X2_MAX_NUM_SEQS,
    visible_task_limit: int | None = None,
) -> dict:
    if topology not in OUTPUTS:
        raise ValueError(f"unknown topology: {topology}")
    scheduler = (tp2x2_worker_concurrency, tp2x2_max_num_seqs)
    if topology == "tp2x2" and scheduler not in SUPPORTED_TP2X2_SCHEDULERS:
        raise ValueError(
            "unsupported TP2x2 worker/slot pair: "
            f"{scheduler}; expected one of {sorted(SUPPORTED_TP2X2_SCHEDULERS)}"
        )
    if topology != "tp2x2" and scheduler != (
        DEFAULT_TP2X2_WORKER_CONCURRENCY,
        DEFAULT_TP2X2_MAX_NUM_SEQS,
    ):
        raise ValueError("TP2x2 scheduler selection is valid only for TP2x2")
    if topology != "tp2x2" and visible_task_limit is not None:
        raise ValueError("visible task limiting is supported only for TP2x2")
    notebook = tp2x2_builder.build_notebook() if topology == "tp2x2" else tp4_builder.build_notebook()
    notebook["cells"][0]["source"] = ensemble_builder._lines(
        _intro(
            topology,
            tp2x2_worker_concurrency=tp2x2_worker_concurrency,
            tp2x2_max_num_seqs=tp2x2_max_num_seqs,
        )
    )
    settings = ensemble_builder._text(notebook["cells"][1]["source"])
    notebook["cells"][1]["source"] = ensemble_builder._lines(
        _production_settings(
            settings,
            topology,
            output_limit=output_limit,
            precommit_output_limit=precommit_output_limit,
            tp2x2_worker_concurrency=tp2x2_worker_concurrency,
            visible_task_limit=visible_task_limit,
        )
    )
    runtime = ensemble_builder._text(notebook["cells"][4]["source"])
    if topology == "tp2x2" and tp2x2_max_num_seqs != DEFAULT_TP2X2_MAX_NUM_SEQS:
        runtime = _replace_once(
            runtime,
            f'"--max-num-seqs", "{DEFAULT_TP2X2_MAX_NUM_SEQS}",',
            f'"--max-num-seqs", "{tp2x2_max_num_seqs}",',
        )
    if "opencode_visible_throughput.json" not in runtime:
        runtime = runtime.rstrip() + "\n" + standalone_builder._visible_throughput_source().strip() + "\n"
    runtime = runtime.replace("Strict OpenCode sandbox and easy4", "Strict OpenCode production scheduler")
    notebook["cells"][4]["source"] = ensemble_builder._lines(runtime)
    return notebook


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", choices=sorted(OUTPUTS), required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--output-limit", type=int, default=None)
    parser.add_argument("--precommit-output-limit", type=int, default=None)
    parser.add_argument(
        "--tp2x2-worker-concurrency",
        type=int,
        default=DEFAULT_TP2X2_WORKER_CONCURRENCY,
    )
    parser.add_argument(
        "--tp2x2-max-num-seqs",
        type=int,
        default=DEFAULT_TP2X2_MAX_NUM_SEQS,
    )
    parser.add_argument("--visible-task-limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    output = args.output
    if output is None and args.topology == "tp2x2" and (
        (
            args.tp2x2_worker_concurrency,
            args.tp2x2_max_num_seqs,
        ) != (DEFAULT_TP2X2_WORKER_CONCURRENCY, DEFAULT_TP2X2_MAX_NUM_SEQS)
        or args.visible_task_limit is not None
    ):
        panel_slug = (
            f"-bounded{args.visible_task_limit}"
            if args.visible_task_limit is not None
            else ""
        )
        output = ROOT / (
            "notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-"
            f"c{args.tp2x2_worker_concurrency}{panel_slug}-fp8kv-production-kaggle.ipynb"
        )
    output = output or OUTPUTS[args.topology]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            build_notebook(
                args.topology,
                output_limit=args.output_limit,
                precommit_output_limit=args.precommit_output_limit,
                tp2x2_worker_concurrency=args.tp2x2_worker_concurrency,
                tp2x2_max_num_seqs=args.tp2x2_max_num_seqs,
                visible_task_limit=args.visible_task_limit,
            ),
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print("Wrote", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
