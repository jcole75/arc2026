#!/usr/bin/env python3
"""Prepare/run the isolated incremental Uno threshold-DFS comparison.

The source fork on the 8T disk adds a copy-on-write branch KV pool and an
explicit-stack serial DFS.  It uses the real Uno ``ModelRunner`` teacher but
does not modify the pinned source or the active full-prefix worker.  The GPU
mode is root-owned; this agent only prepares and CPU-tests the artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_nvarc_uno_dfs_candidate_probe_20260909 as prep
import run_nvarc_uno_full4b_teacher_equivalence_20260909 as gate


RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_ROOT = RUN_BASE / (
    "nvarc_uno_dfs_incremental_aa4ec2a5_20260909_root_v5"
)
DEFAULT_FORK_MANIFEST = DEFAULT_ROOT / "FORK_MANIFEST.json"
DEFAULT_SOURCE = DEFAULT_ROOT / "source"
DEFAULT_PROMPT_RUN = prep.DEFAULT_PROMPT_RUN
DEFAULT_TEACHER = prep.DEFAULT_TEACHER
DEFAULT_MODEL = prep.DEFAULT_MODEL
DEFAULT_REFERENCE = RUN_BASE / (
    "nvarc_uno_real_dfs_probe_aa4ec2a5_20260909_v3/RESULT.json"
)

TASK_ID = prep.TASK_ID
EOS_ID = 15
MAX_NEW_TOKENS = 931  # QwenFormatter.max_new_tokens() for the pinned ARC vocab
MAX_SCORE = -math.log(0.2)
WIDTH = 1
SEED = 20260909
SCHEMA = "nvarc-uno-incremental-dfs-probe-v1"


class ProbeError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProbeError(f"cannot read {label}: {path}: {exc}") from exc


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ProbeError(f"missing {label}: {path}")
    return path


def require_fresh(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ProbeError(f"refusing to overwrite non-empty {label}: {path}")
    path.mkdir(parents=True, exist_ok=True)


def validate_fork(source: Path, manifest_path: Path) -> dict[str, Any]:
    source = source.expanduser().resolve()
    manifest_path = require_file(manifest_path, "incremental source fork manifest")
    manifest = read_json(manifest_path, "incremental source fork manifest")
    if manifest.get("schema") != "nvarc-uno-dfs-incremental-source-v1":
        raise ProbeError("unexpected incremental fork manifest schema")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ProbeError("incremental fork manifest has no files")
    for entry in entries:
        rel = Path(str(entry.get("path", "")))
        if rel.is_absolute() or ".." in rel.parts:
            raise ProbeError(f"unsafe fork path: {rel}")
        path = source / rel
        if not path.is_file():
            raise ProbeError(f"fork file missing: {path}")
        actual = sha256(path)
        if actual != entry.get("sha256"):
            raise ProbeError(f"fork file drift at {rel}: {actual}")
    branch = source / "nano_vllm_uno/engine/branch_dfs.py"
    text = branch.read_text(encoding="utf-8")
    required = {
        "newline_arc_token": "ARC_TOKEN_IDS = tuple(range(11)) + (15,)" in text,
        "bf16_roundtrip": "dtype=torch.bfloat16" in text,
        "strict_threshold": "< float(max_score)" in text,
        "cow_tail": "retain_shared_prefix" in text and "copy_page" in text,
        "explicit_stack": "SearchFrame" in text and "while stack" in text,
        "eos_terminal": "if token == EOS_ID" in text,
    }
    missing = sorted(key for key, value in required.items() if not value)
    if missing:
        raise ProbeError(f"incremental branch API contract missing: {missing}")
    return {
        "source_root": str(source),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "files_verified": len(entries),
        "branch_api_sha256": sha256(branch),
        "required_contract": required,
    }


def validate_inputs(args: argparse.Namespace) -> dict[str, Any]:
    source_info = validate_fork(args.source, args.fork_manifest)
    teacher = prep.validate_teacher(args.teacher_adapter.expanduser().resolve())
    prompts = prep.validate_support_prompts(args.prompt_run.expanduser().resolve())
    model = prep.validate_model(args.model.expanduser().resolve())
    if prompts["task_id"] != TASK_ID or prompts["query_outputs_included"] is not False:
        raise ProbeError("prompt bundle is not support-only")
    return {
        "uno_source": source_info,
        "teacher_adapter": teacher,
        "support_prompts": prompts,
        "model": model,
    }


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    root = args.prepared_root.expanduser().resolve()
    # The fork itself was created before this run root was populated.  A
    # prepared root may already contain source/FORK_MANIFEST, but output files
    # below must be new and immutable after preparation.
    source_info = validate_fork(args.source, args.fork_manifest)
    if root != args.source.parent.resolve():
        raise ProbeError("prepared root must be the parent of the frozen source fork")
    output_names = [
        "PLAN.json", "MANIFEST.json", "STATUS.json", "CPU_RESULT.json",
        "COMMANDS.txt", "API_EXTENSION.md",
    ]
    if any((root / name).exists() for name in output_names):
        raise ProbeError(f"prepared output already exists under {root}")
    bindings = validate_inputs(args)
    prompt_path = Path(bindings["support_prompts"]["path"])
    reference_path = args.reference.expanduser().resolve()
    reference_info = {
        "path": str(reference_path),
        "optional": False,
            "sha256": sha256(require_file(args.reference, "completed search reference")),
        "comparison": "candidate token sequences and cumulative NLL; no raw logits claim",
        "available_at_prepare": reference_path.is_file(),
    }
    if reference_path.is_file():
        reference_info["sha256_at_prepare"] = sha256(reference_path)
    plan = {
        "schema": SCHEMA,
        "status": "prepared_cpu_only",
        "gpu_launch_allowed": False,
        "gpu_launch_owner": "root",
        "task_id": TASK_ID,
        "scope": (
            "Exact serial teacher-only threshold DFS with copy-on-write Uno "
            "KV branches; support-only aa4ec2a5 prompts"
        ),
        **bindings,
        "prompt_bundle": {
            "path": str(prompt_path),
            "sha256": sha256(prompt_path),
            "query_outputs_included": False,
        },
        "reference_result": reference_info,
        "dfs_contract": {
            "arc_token_ids": list(range(11)) + [EOS_ID],
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_new_tokens_source": "QwenFormatter.max_new_tokens(): len(fmt_reply(30x30))+1 in arc_loader.py, pinned value 931",
            "max_score": MAX_SCORE,
            "threshold_probability": 0.2,
            "strict_comparison": "cumulative_nll < -log(0.2)",
            "score_rounding": "BF16 cumulative score tensor at every node",
            "terminal_eos": True,
            "branch_cache": "copy-on-write tail pages; shared full pages read-only",
            "deadline_seconds": 540,
            "node_cap": None,
        },
        "runtime": {
            "python": "/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python",
            "attention_backend": "fa2",
            "enforce_eager": True,
            "max_diffusion_block_size": 1,
            "teacher_lora_only": True,
            "local_files_only": True,
            "decode_timing": False,
            "num_kvcache_blocks": 32,
        },
        "claims": {
            "incremental_exact_dfs": "candidate set is complete only when deadline_hit=false and resources were sufficient",
            "width4_speed": False,
            "arc_score": False,
            "query_label_access": False,
        },
    }
    atomic_json(root / "PLAN.json", plan)
    manifest = {
        "schema": SCHEMA + "-manifest",
        "plan_sha256": sha256(root / "PLAN.json"),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "fork_manifest_sha256": source_info["manifest_sha256"],
        "branch_api_sha256": source_info["branch_api_sha256"],
        "teacher_weights_sha256": bindings["teacher_adapter"]["weights_sha256"],
        "prompt_bundle_sha256": sha256(prompt_path),
        "query_outputs_read": False,
        "gpu_launch_allowed": False,
    }
    atomic_json(root / "MANIFEST.json", manifest)
    atomic_json(root / "STATUS.json", {
        "schema": SCHEMA + "-status",
        "status": "prepared_cpu_only",
        "prepared_unix": time.time(),
        "gpu_launch_allowed": False,
        "plan": str(root / "PLAN.json"),
    })
    (root / "API_EXTENSION.md").write_text(
        "# Incremental branch API\n\n"
        "`nano_vllm_uno.engine.branch_dfs` is an isolated source-fork module. "
        "It uses `ModelRunner.stage_prefill` for the root and `_run_block` for "
        "one-token child advances. Full KV pages are retained by reference; a "
        "child copies the parent's partial tail page before writing. The "
        "explicit-stack DFS preserves every strict-threshold candidate and EOS "
        "suffix.\n\n"
        "The source fork is not the pinned production runner. The GPU command "
        "must be reviewed and launched by root. Resource exhaustion or the "
        "540-second profile deadline produces an inconclusive result rather "
        "than a pruned or greedy result.\n",
        encoding="utf-8",
    )
    (root / "COMMANDS.txt").write_text(
        "CPU test:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python "
        f"{Path(__file__).resolve()} --cpu-test --prepared-root {root}\n\n"
        "CPU validation:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python "
        f"{Path(__file__).resolve()} --validate-only --prepared-root {root}\n\n"
        "Root-owned GPU launch after review:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python "
        f"{Path(__file__).resolve()} --run --prepared-root {root}\n",
        encoding="utf-8",
    )
    cpu_result = run_cpu(args.source)
    atomic_json(root / "CPU_RESULT.json", cpu_result)
    return {
        "status": "prepared_cpu_only",
        "prepared_root": str(root),
        "cpu_result": cpu_result,
        "gpu_launch_allowed": False,
    }


def run_cpu(source: Path) -> dict[str, Any]:
    source = source.expanduser().resolve()
    sys.path.insert(0, str(source))
    try:
        from nano_vllm_uno.engine.branch_dfs import cpu_ownership_probe

        result = cpu_ownership_probe()
        if result.get("status") != "complete":
            raise ProbeError("CPU branch ownership probe did not complete")
        return result
    finally:
        if sys.path and sys.path[0] == str(source):
            sys.path.pop(0)


def validate_prepared(root: Path) -> dict[str, Any]:
    root = root.expanduser().resolve()
    plan = read_json(require_file(root / "PLAN.json", "incremental DFS plan"), "incremental DFS plan")
    manifest = read_json(require_file(root / "MANIFEST.json", "incremental DFS manifest"), "incremental DFS manifest")
    status = read_json(require_file(root / "STATUS.json", "incremental DFS status"), "incremental DFS status")
    result = read_json(require_file(root / "CPU_RESULT.json", "incremental CPU result"), "incremental CPU result")
    if plan.get("schema") != SCHEMA or plan.get("gpu_launch_allowed") is not False:
        raise ProbeError("incremental plan admission mismatch")
    if manifest.get("plan_sha256") != sha256(root / "PLAN.json"):
        raise ProbeError("incremental plan hash mismatch")
    if manifest.get("script_sha256") != sha256(Path(__file__).resolve()):
        raise ProbeError("incremental launch script changed after preparation")
    if status.get("status") not in {
        "prepared_cpu_only", "running", "complete", "inconclusive", "failed"
    }:
        raise ProbeError(f"invalid incremental status {status.get('status')!r}")
    if result.get("status") != "complete" or result.get("gpu_launched") is not False:
        raise ProbeError("incremental CPU result is not a clean CPU-only result")
    if sha256(Path(plan["reference_result"]["path"])) != plan["reference_result"]["sha256"]:
        raise ProbeError("reference drift")
    source = Path(plan["uno_source"]["source_root"])
    fork_manifest = Path(plan["uno_source"]["manifest_path"])
    fork_info = validate_fork(source, fork_manifest)
    if fork_info["branch_api_sha256"] != plan["uno_source"]["branch_api_sha256"]:
        raise ProbeError("branch API changed after preparation")
    prompt_path = Path(plan["prompt_bundle"]["path"])
    if sha256(prompt_path) != plan["prompt_bundle"]["sha256"]:
        raise ProbeError("support prompt bundle changed after preparation")
    return {
        "status": "valid_cpu_only",
        "prepared_root": str(root),
        "task_id": plan["task_id"],
        "max_new_tokens": plan["dfs_contract"]["max_new_tokens"],
        "arc_token_ids": plan["dfs_contract"]["arc_token_ids"],
        "gpu_launch_allowed": False,
        "query_outputs_read": False,
    }


def _reference_comparison(reference_path: Path, name: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare token sequences/scores when a completed full-prefix receipt exists."""
    if not reference_path.is_file():
        return {
            "status": "unavailable",
            "path": str(reference_path),
            "reason": "reference RESULT.json is not present",
        }
    payload = read_json(reference_path, "full-prefix reference result")
    rows = [row for row in payload.get("records", []) if row.get("name") == name]
    if len(rows) != 1:
        return {"status": "unavailable", "path": str(reference_path), "reason": "prompt name absent"}
    ref = rows[0].get("dfs", {})
    if ref.get("status") != "complete" or ref.get("deadline_hit") or ref.get("length_cap_hits"):
        raise ProbeError("reference search incomplete")
    ref_candidates = ref.get("candidates")
    if ref_candidates is None:
        ref_candidates = ref.get("candidate_scores_and_sequences")
    if not isinstance(ref_candidates, list):
        return {"status": "unavailable", "path": str(reference_path), "reason": "raw candidate receipt absent"}

    def key(row: dict[str, Any]) -> tuple[int, ...]:
        return tuple(int(token) for token in row.get("tokens", []))

    current_map = {key(row): float(row.get("score")) for row in candidates}
    ref_map = {key(row): float(row.get("score")) for row in ref_candidates}
    all_keys = sorted(set(current_map) | set(ref_map))
    first = None
    for sequence in all_keys:
        if sequence not in current_map or sequence not in ref_map:
            first = {
                "sequence": list(sequence),
                "incremental_score": current_map.get(sequence),
                "reference_score": ref_map.get(sequence),
                "kind": "candidate_membership_difference",
            }
            break
        if current_map[sequence] != ref_map[sequence]:
            first = {
                "sequence": list(sequence),
                "incremental_score": current_map[sequence],
                "reference_score": ref_map[sequence],
                "kind": "cumulative_score_difference",
            }
            break
    return {
        "status": "compared",
        "path": str(reference_path),
        "reference_status": payload.get("status"),
        "candidate_set_equal": set(current_map) == set(ref_map),
        "incremental_count": len(current_map),
        "reference_count": len(ref_map),
        "first_difference": first,
        "raw_logit_comparison": "unavailable; receipts contain candidate scores, not vectors",
    }


def run_gpu(root: Path) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise ProbeError("incremental DFS run requires CUDA")
    plan = read_json(root / "PLAN.json", "incremental DFS plan")
    validate_prepared(root)
    reference_info = plan.get("reference_result", {})
    reference_path = Path(reference_info.get("path", ""))
    if reference_info.get("available_at_prepare"):
        expected_reference_hash = reference_info.get("sha256_at_prepare")
        if not reference_path.is_file():
            raise ProbeError("bound full-prefix reference disappeared after preparation")
        if expected_reference_hash and sha256(reference_path) != expected_reference_hash:
            raise ProbeError("bound full-prefix reference changed after preparation")
    status = read_json(root / "STATUS.json", "incremental DFS status")
    if status.get("status") != "prepared_cpu_only":
        raise ProbeError(f"refusing to run from status {status.get('status')!r}")
    started = time.time()
    atomic_json(root / "STATUS.json", {
        "schema": SCHEMA + "-status",
        "status": "running",
        "started_unix": started,
        "gpu_launch_allowed": False,
        "gpu_launch_owner": "root",
    })
    source = Path(plan["uno_source"]["source_root"])
    sys.path.insert(0, str(source))
    from nano_vllm_uno.engine.branch_dfs import (
        BranchError,
        BranchKVRunner,
        cumulative_candidates,
        incremental_threshold_dfs,
    )
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.utils.context import reset_context
    from transformers import AutoTokenizer

    model_path = Path(plan["model"]["path"])
    teacher = Path(plan["teacher_adapter"]["path"])
    prompt_path = Path(plan["prompt_bundle"]["path"])
    prompts = read_json(prompt_path, "support-only prompt bundle")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    rows = [
        (str(row["name"]), tokenizer.encode(row["text"], add_special_tokens=False))
        for row in prompts["prompts"]
    ]
    rows = rows[:1]  # Frozen first prompt, matching completed full-prefix reference.
    if not rows:
        raise ProbeError("support prompt bundle is empty")
    prompt_max = max(len(ids) for _, ids in rows)
    config = gate.runner_config(model_path, prompt_max, MAX_NEW_TOKENS, teacher=teacher)
    config.max_diffusion_block_size = 1
    config.cuda_graph_block_sizes = [1]
    config.enforce_eager = True
    # Per-forward timing prints add substantial host overhead and are not
    # part of this correctness-first DFS measurement.  The parent runner can
    # enable a separate timing pass after candidate semantics are validated.
    config.decode_timing = False
    config.num_kvcache_blocks = 32
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    runner = ModelRunner(config, 0, [])
    evaluator = BranchKVRunner(
        runner,
        Sequence,
        reset_context,
        max_completion_tokens=MAX_NEW_TOKENS,
    )
    records: list[dict[str, Any]] = []
    try:
        for name, ids in rows:
            started_case = time.perf_counter()
            root_state, root_logits = evaluator.prefill(ids)
            root_candidates = [
                {"score": float(score), "token": int(token)}
                for score, token in cumulative_candidates(root_logits, 0.0)
            ]
            case_error = None
            try:
                stats = incremental_threshold_dfs(
                    evaluator,
                    root_state,
                    root_logits,
                    max_new_tokens=MAX_NEW_TOKENS,
                    max_score=MAX_SCORE,
                    deadline_seconds=540.0,
                )
                candidate_rows = [
                    {"score": float(score), "tokens": [int(token) for token in suffix]}
                    for score, suffix in stats.terminal_beams
                ]
                dfs_status = (
                    "inconclusive"
                    if stats.deadline_hit or stats.length_cap_hit
                    else "complete"
                )
                record = {
                    "name": name,
                    "prompt_tokens": len(ids),
                    "dfs": {
                        "status": dfs_status,
                        "seconds": time.perf_counter() - started_case,
                        "nodes": stats.nodes,
                        "branch_forwards": stats.branch_forwards,
                        "admitted_edges": stats.admitted_edges,
                        "eos_candidates": stats.eos_candidates,
                        "max_depth": stats.max_depth,
                        "deadline_hit": stats.deadline_hit,
                        "length_cap_hit": stats.length_cap_hit,
                        "root_candidates": root_candidates,
                        "candidate_count": len(candidate_rows),
                        "candidate_scores_and_sequences": candidate_rows,
                        "candidate_nonempty": bool(candidate_rows),
                        "all_terminal_eos": bool(candidate_rows) and all(
                            row["tokens"] and row["tokens"][-1] == EOS_ID
                            for row in candidate_rows
                        ),
                    },
                }
                record["reference_comparison"] = _reference_comparison(
                    Path(plan["reference_result"]["path"]),
                    name,
                    candidate_rows,
                )
            except BranchError as exc:
                case_error = repr(exc)
                record = {
                    "name": name,
                    "prompt_tokens": len(ids),
                    "dfs": {
                        "status": "resource_exhausted",
                        "seconds": time.perf_counter() - started_case,
                        "root_candidates": root_candidates,
                        "candidate_scores_and_sequences": [],
                        "candidate_count": 0,
                    },
                    "error": case_error,
                }
            finally:
                if not root_state.closed:
                    evaluator.close(root_state)
            record["page_pool"] = {
                "free_pages_after_case": evaluator.pages.free_pages,
                "live_pages_after_case": evaluator.pages.live_pages,
                "allocations": evaluator.pages.allocations,
                "releases": evaluator.pages.releases,
                "page_copies": evaluator.pages.page_copies,
            }
            if evaluator.pages.live_pages != 0:
                raise ProbeError(f"branch page leak after {name}: {evaluator.pages.live_pages}")
            records.append(record)
            atomic_json(root / "CURRENT.json", record)
            atomic_json(root / "RECORDS.json", records)
        complete = all(row["dfs"]["status"] == "complete" for row in records)
        result = {
            "schema": SCHEMA + "-result",
            "status": "complete" if complete else "inconclusive",
            "started_unix": started,
            "finished_unix": time.time(),
            "records": records,
            "binding": {
                "plan_sha256": sha256(root / "PLAN.json"),
                "fork_manifest_sha256": plan["uno_source"]["manifest_sha256"],
                "branch_api_sha256": plan["uno_source"]["branch_api_sha256"],
                "teacher_weights_sha256": plan["teacher_adapter"]["weights_sha256"],
                "prompt_bundle_sha256": sha256(prompt_path),
            },
            "claims": {
                "incremental_teacher_threshold_dfs": complete,
                "candidate_set_complete_when_no_deadline_or_resource_exhaustion": True,
                "width4_speed": False,
                "arc_score": False,
                "query_outputs_read": False,
            },
        }
        atomic_json(root / "RESULT.json", result)
        atomic_json(root / "STATUS.json", {
            "schema": SCHEMA + "-status",
            "status": result["status"],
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
        try:
            evaluator.close_all()
        except BranchError:
            pass
        runner.exit()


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
    parser.add_argument("--prompt-run", type=Path, default=DEFAULT_PROMPT_RUN)
    parser.add_argument("--teacher-adapter", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args()
    try:
        if args.cpu_test:
            result = run_cpu(args.source)
        elif args.prepare:
            result = prepare(args)
        elif args.validate_only:
            result = validate_prepared(args.prepared_root)
        else:
            result = run_gpu(args.prepared_root.expanduser().resolve())
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0
    except Exception as exc:
        print(f"incremental DFS probe failed: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
