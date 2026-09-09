#!/usr/bin/env python3
"""Prepare/run the isolated width-four Uno proposal/threshold frontier.

The GPU phase is root-owned.  This probe runs one support-only prompt through
the trained gated proposal adapter, verifies the resulting block with the
adapted teacher, materializes every strict-threshold sibling, and records EOS
beams.  It intentionally does not claim a complete DFS, ARC score, or speedup;
the returned branches still need the serial DFS continuation.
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
DEFAULT_ROOT = RUN_BASE / "nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v2"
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
SCHEMA = "nvarc-uno-speculative-dfs-probe-v2"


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
        from nano_vllm_uno.engine.speculative_dfs import cpu_speculative_probe

        result = cpu_speculative_probe()
        if result.get("status") != "complete" or result.get("complete_width4_search") is not False:
            raise ProbeError("speculative CPU probe did not preserve bounded scope")
        return result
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
            "branch_policy": "COW prefix fork; all non-proposal admitted siblings materialized",
            "complete_search": False,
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
            "complete_width4_dfs": False,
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
        "Root-owned one-prompt GPU frontier probe after review:\n"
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


def run_gpu(root: Path) -> dict[str, Any]:
    import torch

    validate_prepared(root)
    plan = read_json(root / "PLAN.json", "speculative plan")
    status = read_json(root / "STATUS.json", "speculative status")
    if status.get("status") != "prepared_cpu_only":
        raise ProbeError(f"refusing GPU phase from status {status.get('status')!r}")
    started = time.time()
    atomic_json(root / "STATUS.json", {"schema": SCHEMA + "-status", "status": "running", "started_unix": started, "gpu_launch_owner": "root", "gpu_launch_allowed": False})
    source = Path(plan["uno_source"]["source_root"])
    sys.path.insert(0, str(source))
    try:
        from transformers import AutoTokenizer
        from nano_vllm_uno.engine.branch_dfs import BranchKVRunner
        from nano_vllm_uno.engine.model_runner import ModelRunner
        from nano_vllm_uno.engine.sequence import Sequence
        from nano_vllm_uno.engine.noise import build_draft_batch
        from nano_vllm_uno.engine.speculative_dfs import generate_proposal_block, verify_proposal_block
        from nano_vllm_uno.sampling_params import SamplingParams
        from nano_vllm_uno.utils.context import reset_context

        if not torch.cuda.is_available():
            raise ProbeError("speculative GPU phase requires CUDA")
        model_path = Path(plan["model"]["path"])
        teacher = Path(plan["teacher_adapter"]["path"])
        proposal = Path(plan["proposal_adapter"]["path"])
        prompt_bundle = read_json(Path(plan["prompt_bundle"]["path"]), "support-only prompt bundle")
        selected = next((row for row in prompt_bundle["prompts"] if row.get("name") == "support_0_1"), None)
        if selected is None:
            raise ProbeError("frozen support_0_1 prompt is missing")
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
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
        evaluator = BranchKVRunner(runner, Sequence, reset_context, max_completion_tokens=CAP)
        sampling = SamplingParams(temperature=0.0, max_tokens=CAP, stop_token_ids=[EOS_ID], mask_token_id=13, noise_mode="deterministic_uniform", noise_salt=SEED, diffusion_block_size=BLOCK_LEN)
        root_state, root_logits = evaluator.prefill(ids)
        draft_batch = build_draft_batch([root_state.sequence], BLOCK_LEN, sampling, vocab_size=16, device=runner.kv_cache.device)
        proposal_tokens, draft_logits = generate_proposal_block(evaluator, root_state, noise_tokens=draft_batch[0, 1:].detach().cpu().tolist())
        expansion = verify_proposal_block(evaluator, root_state, root_logits, proposal_tokens)
        record = {
            "prompt_name": "support_0_1",
            "prompt_tokens": len(ids),
            "proposal_tokens": list(proposal_tokens),
            "draft_logit_shape": list(draft_logits.shape),
            "status": expansion.status,
            "proposal_rejected": expansion.proposal_rejected,
            "proposal_score": expansion.proposal_score,
            "terminal_beams": [{"score": float(score), "tokens": list(tokens)} for score, tokens in expansion.terminal_beams],
            "sibling_branches": [{"score": branch.score, "tokens": list(branch.prefix)} for branch in expansion.sibling_branches],
            "continuation": None if expansion.continuation is None else {"score": expansion.continuation.score, "tokens": list(expansion.continuation.prefix), "logit_shape": list(expansion.continuation.logits.shape)},
            "stats": vars(expansion.stats),
            "scope": "one support-only proposal/verifier block; serial continuation not run",
        }
        for branch in expansion.sibling_branches:
            evaluator.close(branch.state)
        if expansion.continuation is not None and not expansion.continuation.state.closed:
            evaluator.close(expansion.continuation.state)
        if not root_state.closed:
            evaluator.close(root_state)
        page_pool = {
            "free_pages_after_cleanup": evaluator.pages.free_pages,
            "live_pages_after_cleanup": evaluator.pages.live_pages,
            "total_pages": evaluator.pages.total_pages,
            "allocations": evaluator.pages.allocations,
            "releases": evaluator.pages.releases,
            "page_copies": evaluator.pages.page_copies,
            "all_pages_reclaimed": evaluator.pages.live_pages == 0 and evaluator.pages.free_pages == evaluator.pages.total_pages,
        }
        if not page_pool["all_pages_reclaimed"]:
            raise ProbeError(f"branch page leak after block cleanup: {page_pool}")
        atomic_json(root / "RESULT.json", {
            "schema": SCHEMA + "-result",
            "status": "complete_for_block",
            "started_unix": started,
            "finished_unix": time.time(),
            "record": record,
            "page_pool": page_pool,
            "binding": {"plan_sha256": serial.sha256(root / "PLAN.json"), "source_manifest_sha256": plan["uno_source"]["manifest_sha256"], "speculative_api_sha256": plan["uno_source"]["speculative_api_sha256"], "teacher_weights_sha256": plan["teacher_adapter"]["weights_sha256"], "proposal_weights_sha256": plan["proposal_adapter"]["weights_sha256"], "prompt_bundle_sha256": plan["prompt_bundle"]["sha256"]},
            "claims": {"complete_width4_dfs": False, "arc_score": False, "speedup": False, "query_outputs_read": False},
        })
        atomic_json(root / "STATUS.json", {"schema": SCHEMA + "-status", "status": "complete_for_block", "started_unix": started, "finished_unix": time.time(), "gpu_launch_allowed": False, "result": str(root / "RESULT.json")})
        return read_json(root / "RESULT.json", "speculative result")
    except Exception as exc:
        atomic_json(root / "ERROR.json", {"schema": SCHEMA + "-error", "status": "failed", "started_unix": started, "finished_unix": time.time(), "error": repr(exc)})
        atomic_json(root / "STATUS.json", {"schema": SCHEMA + "-status", "status": "failed", "started_unix": started, "finished_unix": time.time(), "gpu_launch_allowed": False, "error": str(exc)})
        raise
    finally:
        if "evaluator" in locals():
            try:
                evaluator.close_all()
            except Exception:
                pass
        if "runner" in locals():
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
