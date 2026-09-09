#!/usr/bin/env python3
"""Prepare/run the isolated width-four Uno proposal/threshold frontier.

The GPU phase is root-owned.  This probe runs one support-only prompt through
the trained gated proposal adapter, verifies width-four blocks with the
adapted teacher, materializes every strict-threshold sibling, and consumes the
whole returned frontier.  A matched serial teacher-only DFS is run in the same
process for candidate-membership and cumulative-score comparison.  It does not
claim an ARC score or a speedup: this is a search-semantics gate first.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import run_nvarc_uno_full4b_teacher_equivalence_20260909 as gate
import run_nvarc_uno_incremental_dfs_probe_20260909 as serial


RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_ROOT = RUN_BASE / "nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v4_reuse"
DEFAULT_SOURCE = DEFAULT_ROOT / "source"
DEFAULT_FORK_MANIFEST = DEFAULT_ROOT / "FORK_MANIFEST.json"
DEFAULT_MODEL = Path("/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle")
DEFAULT_TEACHER = RUN_BASE / "nvarc_uno_teacher_export_aa4ec2a5_20260909_shortipc/adapter"
DEFAULT_PROPOSAL = RUN_BASE / "nvarc_uno_bf16_canary_20260909/adapter"
DEFAULT_PROMPTS = RUN_BASE / "nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2/PROMPTS.json"

TASK_ID = "aa4ec2a5"
EOS_ID = 15
CAP = 931
BLOCK_LEN = 4
SEED = 20260909
SCHEMA = "nvarc-uno-speculative-dfs-frontier-v4"


class ProbeError(RuntimeError):
    pass


def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProbeError(f"cannot read {label}: {path}: {exc}") from exc


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ProbeError(f"missing {label}: {path}")
    return path


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def validate_proposal(adapter: Path) -> dict[str, Any]:
    adapter = adapter.expanduser().resolve()
    config_path = require_file(adapter / "adapter_config.json", "proposal adapter config")
    weights_path = require_file(adapter / "adapter_model.safetensors", "proposal adapter weights")
    config = read_json(config_path, "proposal adapter config")
    if config.get("peft_type") != "LORA" or int(config.get("r", 0)) != 8:
        raise ProbeError("proposal adapter is not the expected rank-8 LoRA")
    if float(config.get("lora_alpha", 0.0)) != 16.0:
        raise ProbeError("proposal adapter alpha is not 16")
    targets = set(config.get("target_modules") or [])
    expected = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if targets != expected:
        raise ProbeError(f"proposal target set mismatch: {sorted(targets)}")
    return {
        "path": str(adapter),
        "config_sha256": serial.sha256(config_path),
        "weights_sha256": serial.sha256(weights_path),
        "config": config,
    }


def validate_prompts(path: Path) -> dict[str, Any]:
    path = require_file(path, "support-only prompt bundle")
    payload = read_json(path, "support-only prompt bundle")
    if payload.get("task_id") != TASK_ID or payload.get("query_outputs_included") is not False:
        raise ProbeError("prompt bundle is not the frozen support-only fixture")
    rows = payload.get("prompts")
    if not isinstance(rows, list) or not rows:
        raise ProbeError("support-only prompt bundle has no prompts")
    return {"path": str(path), "sha256": serial.sha256(path), "task_id": TASK_ID, "query_outputs_included": False, "count": len(rows)}


def validate_source(source: Path, manifest: Path) -> dict[str, Any]:
    info = serial.validate_fork(source, manifest)
    spec = source.expanduser().resolve() / "nano_vllm_uno/engine/speculative_dfs.py"
    if not spec.is_file():
        raise ProbeError(f"speculative source module is missing: {spec}")
    text = spec.read_text(encoding="utf-8")
    required = {
        "block_forward": "def forward_block(" in (source / "nano_vllm_uno/engine/branch_dfs.py").read_text(encoding="utf-8"),
        "all_verifier_rows": "rows[position - 1]" in text,
        "eos_banked": "terminal_beams" in text and "token == EOS_ID" in text,
        "bf16_threshold": "cumulative_candidates" in text,
        "proposal_mask": "draft_mask" in text and "cached_tokens=max(0, parent.cached_tokens - 1)" in text,
        "frontier_search": "def speculative_threshold_search(" in text,
        "serial_control": "incremental_threshold_dfs(" in text and "initial_prefix" in (source / "nano_vllm_uno/engine/branch_dfs.py").read_text(encoding="utf-8"),
        "prefix_reuse": "def advance_from_prefix(" in (source / "nano_vllm_uno/engine/branch_dfs.py").read_text(encoding="utf-8") and "advance_from_prefix(" in text,
        "phase_timing": "proposal_forward_seconds" in text and "sibling_materialization_seconds" in text,
    }
    missing = sorted(key for key, value in required.items() if not value)
    if missing:
        raise ProbeError(f"speculative source contract missing: {missing}")
    info["speculative_api_sha256"] = serial.sha256(spec)
    info["speculative_contract"] = required
    return info


def run_cpu(source: Path) -> dict[str, Any]:
    source = source.expanduser().resolve()
    sys.path.insert(0, str(source))
    try:
        from nano_vllm_uno.engine.speculative_dfs import (
            cpu_frontier_probe,
            cpu_speculative_probe,
        )

        block_result = cpu_speculative_probe()
        frontier_result = cpu_frontier_probe()
        if (
            block_result.get("status") != "complete"
            or block_result.get("complete_width4_search") is not False
            or frontier_result.get("status") != "complete"
            or frontier_result.get("candidate_set_equal") is not True
        ):
            raise ProbeError("speculative CPU probe did not preserve bounded scope")
        return {
            "status": "complete",
            "block_probe": block_result,
            "frontier_probe": frontier_result,
            "complete_width4_search": False,
            "gpu_launched": False,
        }
    finally:
        if sys.path and sys.path[0] == str(source):
            sys.path.pop(0)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    root = args.prepared_root.expanduser().resolve()
    if root != args.source.expanduser().resolve().parent:
        raise ProbeError("prepared root must be the parent of the frozen source fork")
    if any((root / name).exists() for name in ("PLAN.json", "MANIFEST.json", "STATUS.json", "CPU_RESULT.json")):
        raise ProbeError(f"refusing to overwrite prepared output: {root}")
    source_info = validate_source(args.source, args.fork_manifest)
    model = gate.validate_model(args.model.expanduser().resolve())
    teacher = gate.validate_adapter(args.teacher_adapter.expanduser().resolve())
    proposal = validate_proposal(args.proposal_adapter)
    prompts = validate_prompts(args.prompts)
    plan = {
        "schema": SCHEMA,
        "status": "prepared_cpu_only",
        "gpu_launch_allowed": False,
        "gpu_launch_owner": "root",
        "task_id": TASK_ID,
        "model": model,
        "teacher_adapter": teacher,
        "proposal_adapter": proposal,
        "prompt_bundle": prompts,
        "uno_source": source_info,
        "speculative_contract": {
            "block_len": BLOCK_LEN,
            "teacher_verifier_rows": "root logits score row0; verifier row i-1 scores proposal position i",
            "proposal_layout": "clean replay seed mask 0, noise rows mask 1",
            "noise_token_range": "1..12 with mask_token_id=13",
            "arc_token_ids": list(range(11)) + [EOS_ID],
            "max_score": -math.log(0.2),
            "score_rounding": "BF16 cumulative score at every position",
            "eos_policy": "bank all admitted EOS before serial sibling traversal",
            "branch_policy": "COW prefix fork; all non-proposal admitted siblings materialized from verified-prefix KV",
            "sibling_optimization": "advance_from_prefix reuses verifier KV and forwards only the alternative edge",
            "frontier_consumption": "worklist consumes continuation and every materialized sibling",
            "serial_control": "same incremental teacher DFS and threshold contract",
            "complete_search": "only when neither pass hits deadline, length cap, or resource exhaustion",
        },
        "runtime": {
            "python": "/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python",
            "attention_backend": "fa2",
            "enforce_eager": True,
            "max_diffusion_block_size": BLOCK_LEN,
            "num_kvcache_blocks": 32,
            "decode_timing": False,
            "local_files_only": True,
            "query_outputs_read": False,
        },
        "claims": {
            "complete_width4_dfs": "only when the full frontier pass is complete and candidate sets match serial control",
            "candidate_set_comparison": True,
            "phase_timing": True,
            "arc_score": False,
            "speedup": False,
        },
    }
    atomic_json(root / "PLAN.json", plan)
    manifest = {
        "schema": SCHEMA + "-manifest",
        "plan_sha256": serial.sha256(root / "PLAN.json"),
        "script_sha256": serial.sha256(Path(__file__).resolve()),
        "fork_manifest_sha256": source_info["manifest_sha256"],
        "speculative_api_sha256": source_info["speculative_api_sha256"],
        "teacher_weights_sha256": teacher["weights_sha256"],
        "proposal_weights_sha256": proposal["weights_sha256"],
        "prompt_bundle_sha256": prompts["sha256"],
        "query_outputs_read": False,
        "gpu_launch_allowed": False,
    }
    atomic_json(root / "MANIFEST.json", manifest)
    cpu_result = run_cpu(args.source)
    atomic_json(root / "CPU_RESULT.json", cpu_result)
    atomic_json(root / "STATUS.json", {
        "schema": SCHEMA + "-status",
        "status": "prepared_cpu_only",
        "prepared_unix": time.time(),
        "gpu_launch_allowed": False,
        "plan": str(root / "PLAN.json"),
    })
    (root / "COMMANDS.txt").write_text(
        "CPU test:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python {Path(__file__).resolve()} --cpu-test --source {args.source}\n\n"
        "CPU validation:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python {Path(__file__).resolve()} --validate-only --prepared-root {root}\n\n"
        "Root-owned full frontier plus matched serial control after review:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python {Path(__file__).resolve()} --run --prepared-root {root}\n",
        encoding="utf-8",
    )
    return {"status": "prepared_cpu_only", "prepared_root": str(root), "cpu_result": cpu_result, "gpu_launch_allowed": False}


def validate_prepared(root: Path) -> dict[str, Any]:
    root = root.expanduser().resolve()
    plan = read_json(require_file(root / "PLAN.json", "speculative plan"), "speculative plan")
    manifest = read_json(require_file(root / "MANIFEST.json", "speculative manifest"), "speculative manifest")
    result = read_json(require_file(root / "CPU_RESULT.json", "speculative CPU result"), "speculative CPU result")
    status = read_json(require_file(root / "STATUS.json", "speculative status"), "speculative status")
    if plan.get("schema") != SCHEMA or plan.get("gpu_launch_allowed") is not False:
        raise ProbeError("speculative plan admission mismatch")
    if manifest.get("plan_sha256") != serial.sha256(root / "PLAN.json"):
        raise ProbeError("speculative plan changed after preparation")
    if manifest.get("script_sha256") != serial.sha256(Path(__file__).resolve()):
        raise ProbeError("speculative script changed after preparation")
    if result.get("status") != "complete" or result.get("complete_width4_search") is not False:
        raise ProbeError("speculative CPU result admission mismatch")
    if status.get("status") not in {"prepared_cpu_only", "running", "complete", "complete_for_block", "inconclusive", "failed"}:
        raise ProbeError(f"invalid speculative status: {status.get('status')!r}")
    source = Path(plan["uno_source"]["source_root"])
    fork_manifest = Path(plan["uno_source"]["manifest_path"])
    source_info = validate_source(source, fork_manifest)
    if source_info["speculative_api_sha256"] != manifest.get("speculative_api_sha256"):
        raise ProbeError("speculative source module changed after preparation")
    gate.validate_adapter(Path(plan["teacher_adapter"]["path"]))
    validate_proposal(Path(plan["proposal_adapter"]["path"]))
    validate_prompts(Path(plan["prompt_bundle"]["path"]))
    gate.validate_model(Path(plan["model"]["path"]))
    return {"status": "valid_cpu_only", "prepared_root": str(root), "task_id": TASK_ID, "gpu_launch_allowed": False, "query_outputs_read": False}


def _beam_rows(beams: list[tuple[float, tuple[int, ...]]]) -> list[dict[str, Any]]:
    """Serialize terminal beams without losing full-prefix comparison data."""
    return [
        {"score": float(score), "tokens": [int(token) for token in tokens]}
        for score, tokens in beams
    ]


def _compare_beams(
    serial_beams: list[tuple[float, tuple[int, ...]]],
    frontier_beams: list[tuple[float, tuple[int, ...]]],
) -> dict[str, Any]:
    """Compare candidate membership and BF16 cumulative scores exactly."""
    serial_map = {tuple(tokens): float(score) for score, tokens in serial_beams}
    frontier_map = {tuple(tokens): float(score) for score, tokens in frontier_beams}
    all_keys = sorted(set(serial_map) | set(frontier_map))
    first_difference: dict[str, Any] | None = None
    max_abs_score_diff = 0.0
    for key in all_keys:
        serial_score = serial_map.get(key)
        frontier_score = frontier_map.get(key)
        if serial_score is None or frontier_score is None:
            if first_difference is None:
                first_difference = {
                    "kind": "candidate_membership_difference",
                    "tokens": list(key),
                    "serial_score": serial_score,
                    "frontier_score": frontier_score,
                }
            continue
        difference = abs(serial_score - frontier_score)
        max_abs_score_diff = max(max_abs_score_diff, difference)
        if first_difference is None and difference != 0.0:
            first_difference = {
                "kind": "cumulative_score_difference",
                "tokens": list(key),
                "serial_score": serial_score,
                "frontier_score": frontier_score,
                "abs_difference": difference,
            }
    candidate_set_equal = set(serial_map) == set(frontier_map)
    scores_equal = candidate_set_equal and all(
        serial_map[key] == frontier_map[key] for key in serial_map
    )
    return {
        "candidate_set_equal": candidate_set_equal,
        "scores_equal_exact": scores_equal,
        "serial_candidate_count": len(serial_map),
        "frontier_candidate_count": len(frontier_map),
        "max_abs_score_difference": max_abs_score_diff,
        "first_difference": first_difference,
        "comparison_note": (
            "Exact score equality is reported only as an observation; full block "
            "verification can differ numerically from one-token serial replay."
        ),
    }


def run_gpu(root: Path) -> dict[str, Any]:
    """Run serial and full-frontier passes over one support-only prompt.

    This function is intentionally root-dispatched.  It owns no scheduler or
    dashboard action; it only emits an immutable result receipt after both
    passes and their page-pool cleanup have been checked.
    """
    import torch

    validate_prepared(root)
    plan = read_json(root / "PLAN.json", "speculative plan")
    status = read_json(root / "STATUS.json", "speculative status")
    if status.get("status") != "prepared_cpu_only":
        raise ProbeError(f"refusing GPU phase from status {status.get('status')!r}")
    if not torch.cuda.is_available():
        raise ProbeError("frontier DFS run requires CUDA")

    started = time.time()
    atomic_json(root / "STATUS.json", {
        "schema": SCHEMA + "-status",
        "status": "running",
        "started_unix": started,
        "gpu_launch_owner": "root",
        "gpu_launch_allowed": False,
    })
    source = Path(plan["uno_source"]["source_root"])
    sys.path.insert(0, str(source))
    runner = None
    try:
        from transformers import AutoTokenizer
        from nano_vllm_uno.engine.branch_dfs import (
            BranchError,
            BranchKVRunner,
            cumulative_candidates,
            incremental_threshold_dfs,
        )
        from nano_vllm_uno.engine.model_runner import ModelRunner
        from nano_vllm_uno.engine.noise import build_draft_batch
        from nano_vllm_uno.engine.sequence import Sequence
        from nano_vllm_uno.engine.speculative_dfs import speculative_threshold_search
        from nano_vllm_uno.sampling_params import SamplingParams
        from nano_vllm_uno.utils.context import reset_context

        model_path = Path(plan["model"]["path"])
        teacher = Path(plan["teacher_adapter"]["path"])
        proposal = Path(plan["proposal_adapter"]["path"])
        prompt_bundle = read_json(
            Path(plan["prompt_bundle"]["path"]), "support-only prompt bundle"
        )
        selected = next(
            (row for row in prompt_bundle["prompts"] if row.get("name") == "support_0_1"),
            None,
        )
        if selected is None:
            raise ProbeError("frozen support_0_1 prompt is missing")
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True
        )
        ids = tokenizer.encode(selected["text"], add_special_tokens=False)
        config = gate.runner_config(model_path, len(ids), CAP, teacher=teacher)
        config.gated_lora_path = str(proposal)
        config.max_diffusion_block_size = BLOCK_LEN
        config.cuda_graph_block_sizes = [1, BLOCK_LEN]
        config.enforce_eager = True
        config.num_kvcache_blocks = 32
        config.decode_timing = False
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        runner = ModelRunner(config, 0, [])
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=CAP,
            stop_token_ids=[EOS_ID],
            mask_token_id=13,
            noise_mode="deterministic_uniform",
            noise_salt=SEED,
            diffusion_block_size=BLOCK_LEN,
        )

        def run_serial_pass() -> dict[str, Any]:
            evaluator = BranchKVRunner(
                runner, Sequence, reset_context, max_completion_tokens=CAP
            )
            pass_started = time.perf_counter()
            root_state = None
            record: dict[str, Any] | None = None
            prefill_seconds = 0.0
            search_seconds = 0.0
            try:
                prefill_started = time.perf_counter()
                root_state, root_logits = evaluator.prefill(ids)
                prefill_seconds = time.perf_counter() - prefill_started
                root_candidates = [
                    {"score": float(score), "token": int(token)}
                    for score, token in cumulative_candidates(root_logits, 0.0)
                ]
                try:
                    search_started = time.perf_counter()
                    stats = incremental_threshold_dfs(
                        evaluator,
                        root_state,
                        root_logits,
                        max_new_tokens=CAP,
                        max_score=-math.log(0.2),
                        deadline_seconds=540.0,
                        initial_prefix=tuple(int(token) for token in ids),
                    )
                    search_seconds = time.perf_counter() - search_started
                except BranchError as exc:
                    search_seconds = time.perf_counter() - search_started
                    record = {
                        "status": "inconclusive_resource_exhausted",
                        "seconds": time.perf_counter() - pass_started,
                        "prefill_seconds": prefill_seconds,
                        "search_seconds": search_seconds,
                        "candidate_count": 0,
                        "candidate_scores_and_sequences": [],
                        "candidate_nonempty": False,
                        "all_terminal_eos": False,
                        "error": repr(exc),
                    }
                    return {
                        "record": record,
                        "beams": [],
                    }
                pass_status = (
                    "inconclusive_deadline"
                    if stats.deadline_hit
                    else "inconclusive_length_cap"
                    if stats.length_cap_hit
                    else "complete"
                )
                beams = list(stats.terminal_beams)
                record = {
                    "status": pass_status,
                    "seconds": time.perf_counter() - pass_started,
                    "prefill_seconds": prefill_seconds,
                    "search_seconds": search_seconds,
                    "root_candidates": root_candidates,
                    "candidate_count": len(beams),
                    "candidate_scores_and_sequences": _beam_rows(beams),
                    "candidate_nonempty": bool(beams),
                    "all_terminal_eos": bool(beams) and all(
                        tokens and tokens[-1] == EOS_ID for _, tokens in beams
                    ),
                    "stats": {
                        "nodes": stats.nodes,
                        "branch_forwards": stats.branch_forwards,
                        "admitted_edges": stats.admitted_edges,
                        "eos_candidates": stats.eos_candidates,
                        "max_depth": stats.max_depth,
                        "deadline_hit": stats.deadline_hit,
                        "length_cap_hit": stats.length_cap_hit,
                    },
                }
                return {"record": record, "beams": beams}
            finally:
                cleanup_started = time.perf_counter()
                if root_state is not None and not root_state.closed:
                    evaluator.close(root_state)
                evaluator.close_all()
                if evaluator.pages.live_pages != 0:
                    raise ProbeError(
                        f"serial branch page leak: {evaluator.pages.live_pages}"
                    )
                if record is not None:
                    record["cleanup_seconds"] = time.perf_counter() - cleanup_started
                    record["page_pool"] = {
                        "free_pages_after_cleanup": evaluator.pages.free_pages,
                        "live_pages_after_cleanup": evaluator.pages.live_pages,
                        "total_pages": evaluator.pages.total_pages,
                        "allocations": evaluator.pages.allocations,
                        "releases": evaluator.pages.releases,
                        "page_copies": evaluator.pages.page_copies,
                        "all_pages_reclaimed": evaluator.pages.live_pages == 0,
                    }

        def run_frontier_pass() -> dict[str, Any]:
            evaluator = BranchKVRunner(
                runner, Sequence, reset_context, max_completion_tokens=CAP
            )
            pass_started = time.perf_counter()
            root_state = None
            record: dict[str, Any] | None = None
            prefill_seconds = 0.0

            def noise_factory(branch: Any, width: int) -> list[int]:
                draft = build_draft_batch(
                    [branch.state.sequence],
                    width,
                    sampling,
                    vocab_size=16,
                    device=runner.kv_cache.device,
                )
                return [int(token) for token in draft[0, 1:].detach().cpu().tolist()]

            try:
                prefill_started = time.perf_counter()
                root_state, root_logits = evaluator.prefill(ids)
                prefill_seconds = time.perf_counter() - prefill_started
                search_started = time.perf_counter()
                search = speculative_threshold_search(
                    evaluator,
                    root_state,
                    root_logits,
                    noise_factory,
                    max_new_tokens=CAP,
                    block_len=BLOCK_LEN,
                    max_score=-math.log(0.2),
                    deadline_seconds=540.0,
                )
                beams = list(search.terminal_beams)
                record = {
                    "status": search.status,
                    "seconds": time.perf_counter() - pass_started,
                    "prefill_seconds": prefill_seconds,
                    "search_seconds": time.perf_counter() - search_started,
                    "candidate_count": len(beams),
                    "candidate_scores_and_sequences": _beam_rows(beams),
                    "candidate_nonempty": bool(beams),
                    "all_terminal_eos": bool(beams) and all(
                        tokens and tokens[-1] == EOS_ID for _, tokens in beams
                    ),
                    "stats": vars(search.stats),
                    "scope": "complete returned frontier with width-four proposal blocks plus serial tail",
                }
                return {"record": record, "beams": beams}
            finally:
                cleanup_started = time.perf_counter()
                if root_state is not None and not root_state.closed:
                    evaluator.close(root_state)
                evaluator.close_all()
                if evaluator.pages.live_pages != 0:
                    raise ProbeError(
                        f"frontier branch page leak: {evaluator.pages.live_pages}"
                    )
                if record is not None:
                    record["cleanup_seconds"] = time.perf_counter() - cleanup_started
                    record["page_pool"] = {
                        "free_pages_after_cleanup": evaluator.pages.free_pages,
                        "live_pages_after_cleanup": evaluator.pages.live_pages,
                        "total_pages": evaluator.pages.total_pages,
                        "allocations": evaluator.pages.allocations,
                        "releases": evaluator.pages.releases,
                        "page_copies": evaluator.pages.page_copies,
                        "all_pages_reclaimed": evaluator.pages.live_pages == 0,
                    }

        # Keep the order explicit in the receipt.  This is a correctness gate;
        # the two wall times are descriptive and are not a speed claim.
        serial_pass = run_serial_pass()
        frontier_pass = run_frontier_pass()
        comparison = _compare_beams(serial_pass["beams"], frontier_pass["beams"])
        serial_status = serial_pass["record"]["status"]
        frontier_status = frontier_pass["record"]["status"]
        both_complete = serial_status == "complete" and frontier_status == "complete"
        result_status = (
            "complete"
            if both_complete and comparison["candidate_set_equal"]
            else "complete_search_mismatch"
            if both_complete
            else "inconclusive"
        )
        result = {
            "schema": SCHEMA + "-result",
            "status": result_status,
            "started_unix": started,
            "finished_unix": time.time(),
            "prompt_name": "support_0_1",
            "prompt_tokens": len(ids),
            "pass_order": ["serial_teacher_dfs", "width4_frontier_dfs"],
            "serial_pass": serial_pass["record"],
            "frontier_pass": frontier_pass["record"],
            "comparison": comparison,
            "binding": {
                "plan_sha256": serial.sha256(root / "PLAN.json"),
                "source_manifest_sha256": plan["uno_source"]["manifest_sha256"],
                "speculative_api_sha256": plan["uno_source"]["speculative_api_sha256"],
                "teacher_weights_sha256": plan["teacher_adapter"]["weights_sha256"],
                "proposal_weights_sha256": plan["proposal_adapter"]["weights_sha256"],
                "prompt_bundle_sha256": plan["prompt_bundle"]["sha256"],
            },
            "claims": {
                "complete_width4_dfs": bool(
                    result_status == "complete"
                ),
                "candidate_set_complete": bool(both_complete),
                "arc_score": False,
                "speedup": False,
                "query_outputs_read": False,
            },
        }
        atomic_json(root / "RESULT.json", result)
        atomic_json(root / "STATUS.json", {
            "schema": SCHEMA + "-status",
            "status": result_status,
            "started_unix": started,
            "finished_unix": result["finished_unix"],
            "gpu_launch_allowed": False,
            "result": str(root / "RESULT.json"),
        })
        return result
    except Exception as exc:
        atomic_json(root / "ERROR.json", {
            "schema": SCHEMA + "-error",
            "status": "failed",
            "started_unix": started,
            "finished_unix": time.time(),
            "error": repr(exc),
        })
        atomic_json(root / "STATUS.json", {
            "schema": SCHEMA + "-status",
            "status": "failed",
            "started_unix": started,
            "finished_unix": time.time(),
            "gpu_launch_allowed": False,
            "error": str(exc),
        })
        raise
    finally:
        if runner is not None:
            runner.exit()
        if sys.path and sys.path[0] == str(source):
            sys.path.pop(0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-test", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--fork-manifest", type=Path, default=DEFAULT_FORK_MANIFEST)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--teacher-adapter", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--proposal-adapter", type=Path, default=DEFAULT_PROPOSAL)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    args = parser.parse_args()
    try:
        if args.cpu_test:
            print(json.dumps(run_cpu(args.source), indent=2, sort_keys=True))
        elif args.prepare:
            print(json.dumps(prepare(args), indent=2, sort_keys=True))
        elif args.validate_only:
            print(json.dumps(validate_prepared(args.prepared_root), indent=2, sort_keys=True))
        else:
            print(json.dumps(run_gpu(args.prepared_root), indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"speculative DFS probe failed: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
