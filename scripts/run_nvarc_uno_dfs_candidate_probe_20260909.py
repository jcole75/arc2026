#!/usr/bin/env python3
"""Prepare and run a CPU-only candidate-equivalence probe for NVARC DFS.

This is deliberately a semantic probe, not a model run.  It binds the exact
``turbo_dfs`` source used by the NVARC profile and the frozen Uno source used
by the 4B teacher gate, then compares a serial threshold DFS with a width-4
batched implementation over a deterministic CPU teacher.  The fake teacher
exists only to test score, EOS, and cache-branch rules without allocating a
GPU or loading weights.

The prepared manifest contains support-prompt provenance and the authentic
train-only teacher adapter hashes.  It never copies query labels.  The
manifest's ``gpu_launch_allowed`` field is permanently false; root owns any
later full-model experiment.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable


RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_PREPARED = RUN_BASE / "nvarc_uno_dfs_candidate_probe_20260909_prepared"
DEFAULT_NVARC_SOURCE = RUN_BASE / (
    "nvarc_uno_teacher_export_aa4ec2a5_20260909_v6/source/arc_solver.py"
)
DEFAULT_UNO_SOURCE = RUN_BASE / "uno_ttt_tiny_gpu_gate_20260909_r2/source"
DEFAULT_UNO_MANIFEST = DEFAULT_UNO_SOURCE.parent / "SOURCE_MANIFEST.json"
DEFAULT_PROMPT_RUN = RUN_BASE / "nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2"
DEFAULT_TEACHER = RUN_BASE / (
    "nvarc_uno_teacher_export_aa4ec2a5_20260909_shortipc/adapter"
)
DEFAULT_MODEL = Path(
    "/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle"
)
TASK_ID = "aa4ec2a5"
EOS_ID = 15
ARC_TOKENS = tuple(range(10)) + (EOS_ID,)
PROBE_MAX_NEW_TOKENS = 3
PROBE_MAX_SCORE = 2.4
PROBE_WIDTH = 4
SCHEMA = "nvarc-uno-dfs-candidate-probe-v1"


class ProbeError(RuntimeError):
    """Fail-closed preparation or semantic-probe error."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProbeError(f"missing {label}: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ProbeError(f"cannot read {label} {path}: {exc}") from exc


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


def require_dir(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise ProbeError(f"missing {label}: {path}")
    return path


def require_fresh_directory(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ProbeError(f"refusing to overwrite non-empty prepared root: {path}")
    path.mkdir(parents=True, exist_ok=True)


def function_source(path: Path, name: str) -> tuple[str, dict[str, int]]:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            segment = ast.get_source_segment(text, node)
            if segment is None:
                raise ProbeError(f"could not extract {name} from {path}")
            return segment, {
                "lineno": int(node.lineno),
                "end_lineno": int(node.end_lineno or node.lineno),
            }
    raise ProbeError(f"{name} not found in {path}")


def validate_nvarc_source(path: Path) -> dict[str, Any]:
    path = require_file(path, "profile NVARC arc_solver.py")
    text = path.read_text(encoding="utf-8")
    turbo, lines = function_source(path, "turbo_dfs")
    inference, inference_lines = function_source(path, "inference_turbo_dfs")
    required = {
        "bf16_cumulative_score": "torch.tensor(scores, dtype=torch.bfloat16)" in turbo,
        "log_softmax_nll": ".log_softmax(-1)" in turbo,
        "strict_threshold": "if score < max_score" in turbo,
        "eos_terminal": "if t == EOS_ID" in turbo,
        "cache_forward": "past_key_values=cache" in turbo,
        "attention_mask_growth": "next_attention_mask" in turbo,
        "recursive_depth": "max_new_tokens - 1" in turbo,
        "prefix_cache": "cache=outputs.past_key_values" in inference,
    }
    missing = sorted(key for key, present in required.items() if not present)
    if missing:
        raise ProbeError(f"NVARC turbo_dfs source contract missing: {missing}")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "turbo_dfs_sha256": sha256_bytes(turbo.encode("utf-8")),
        "turbo_dfs_lines": lines,
        "inference_turbo_dfs_lines": inference_lines,
        "contract": required,
    }


def validate_uno_source(source: Path, manifest_path: Path) -> dict[str, Any]:
    source = require_dir(source, "frozen Uno source")
    manifest_path = require_file(manifest_path, "Uno source manifest")
    manifest = read_json(manifest_path, "Uno source manifest")
    if not isinstance(manifest.get("files"), list) or not manifest["files"]:
        raise ProbeError("Uno source manifest has no complete file list")
    verified = 0
    for entry in manifest["files"]:
        relative = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(relative, str):
            raise ProbeError(f"invalid Uno manifest entry: {entry!r}")
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise ProbeError(f"unsafe Uno manifest path: {relative}")
        path = source / rel
        if not path.is_file():
            raise ProbeError(f"Uno source manifest file missing: {path}")
        actual = sha256(path)
        if actual != entry.get("sha256"):
            raise ProbeError(f"Uno source drift at {relative}: {actual}")
        verified += 1

    runner = (source / "nano_vllm_uno/engine/model_runner.py").read_text(encoding="utf-8")
    two_pass = (source / "nano_vllm_uno/engine/two_pass_decoding.py").read_text(encoding="utf-8")
    sequence = (source / "nano_vllm_uno/engine/sequence.py").read_text(encoding="utf-8")
    linear = (source / "nano_vllm_uno/layers/linear.py").read_text(encoding="utf-8")
    required = {
        "teacher_before_proposal": (
            'role="teacher"' in runner
            and 'role="proposal"' in runner
            and runner.index('role="teacher"') < runner.index('role="proposal"')
        ),
        "proposal_noise_mask": "lora_mask_batch[:, 0] = 0.0" in two_pass,
        "proposal_gated_only": "lora_enabled" in linear and "_lora_row_mask" in linear,
        "teacher_always_on": "teacher_lora_slices" in linear and "Teacher remains active" in linear,
        "single_path_commit": "_apply_committed_rows" in two_pass and "seq.extend_tokens" in two_pass,
        "sequence_stats": '"forwards"' in sequence and '"accepts"' in sequence,
    }
    missing = sorted(key for key, present in required.items() if not present)
    if missing:
        raise ProbeError(f"frozen Uno source contract missing: {missing}")
    return {
        "source_root": str(source),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "manifest_schema": manifest.get("schema"),
        "files_verified": verified,
        "required_contract": required,
        "selected_file_sha256": {
            relative: sha256(source / relative)
            for relative in (
                "nano_vllm_uno/engine/model_runner.py",
                "nano_vllm_uno/engine/two_pass_decoding.py",
                "nano_vllm_uno/engine/sequence.py",
                "nano_vllm_uno/layers/linear.py",
                "nano_vllm_uno/utils/lora.py",
            )
        },
    }


def validate_teacher(adapter: Path) -> dict[str, Any]:
    adapter = require_dir(adapter, "authentic train-only teacher adapter")
    config_path = require_file(adapter / "adapter_config.json", "teacher adapter config")
    weights_path = require_file(adapter / "adapter_model.safetensors", "teacher adapter weights")
    receipt_path = require_file(adapter / "EXPORT_RECEIPT.json", "teacher export receipt")
    config = read_json(config_path, "teacher adapter config")
    receipt = read_json(receipt_path, "teacher export receipt")
    contract = receipt.get("adapter_contract", {})
    if receipt.get("schema") != "nvarc-ttt-teacher-adapter-export-v1" or receipt.get("status") != "complete":
        raise ProbeError("teacher adapter is not a completed authentic export")
    if receipt.get("task_id") != TASK_ID or receipt.get("query_outputs_read") is not False:
        raise ProbeError("teacher adapter query-label contract mismatch")
    expected = {"rank": 64, "lora_alpha": 64.0, "use_rslora": True, "scaling": 8.0, "tensor_count": 504}
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ProbeError(f"teacher adapter contract {key}={contract.get(key)!r}, expected {value!r}")
    if config.get("r") != 64 or float(config.get("lora_alpha")) != 64.0 or config.get("use_rslora") is not True:
        raise ProbeError("teacher adapter config rank/alpha/RS-LoRA mismatch")
    if sha256(weights_path) != receipt.get("files", {}).get("adapter_model.safetensors", {}).get("sha256"):
        raise ProbeError("teacher weights changed after export")
    if int(receipt.get("training", {}).get("global_step", 0) or 0) <= 0:
        raise ProbeError("teacher export has no completed optimizer steps")
    return {
        "path": str(adapter),
        "config_sha256": sha256(config_path),
        "weights_sha256": sha256(weights_path),
        "receipt_sha256": sha256(receipt_path),
        "task_id": TASK_ID,
        "query_outputs_read": False,
        "contract": expected,
        "global_step": int(receipt["training"]["global_step"]),
    }


def validate_support_prompts(prompt_run: Path) -> dict[str, Any]:
    prompt_run = require_dir(prompt_run, "support-prompt run")
    path = require_file(prompt_run / "PROMPTS.json", "support-only prompt bundle")
    payload = read_json(path, "support-only prompt bundle")
    if payload.get("task_id") != TASK_ID or payload.get("query_outputs_included") is not False:
        raise ProbeError("support prompt bundle is not aa4ec2a5/query-label safe")
    prompts = payload.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ProbeError("support prompt bundle is empty")
    rows = []
    for row in prompts:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ProbeError("invalid support prompt row")
        # Store only hashes and lengths: no grid or answer payload is copied.
        rows.append({
            "name": str(row["name"]),
            "text_sha256": sha256_bytes(row["text"].encode("utf-8")),
            "text_characters": len(row["text"]),
        })
    return {
        "path": str(path),
        "sha256": sha256(path),
        "task_id": TASK_ID,
        "query_outputs_included": False,
        "prompts": rows,
    }


def validate_model(model: Path) -> dict[str, Any]:
    model = require_dir(model, "Qwen3 model")
    config_path = require_file(model / "config.json", "model config")
    config = read_json(config_path, "model config")
    if config.get("architectures") != ["Qwen3ForCausalLM"] or config.get("vocab_size") != 16:
        raise ProbeError("unexpected NVARC Qwen3/vocab configuration")
    if config.get("torch_dtype") != "bfloat16" or config.get("quantization_config") is not None:
        raise ProbeError("DFS plan requires unquantized BF16 base metadata")
    return {
        "path": str(model),
        "config_sha256": sha256(config_path),
        "architecture": config.get("architectures"),
        "vocab_size": config.get("vocab_size"),
        "dtype": config.get("torch_dtype"),
        "query_outputs_read": False,
    }


@dataclass(frozen=True)
class CacheState:
    """Immutable stand-in for one branch's past_key_values."""

    uid: int
    parent_uid: int | None
    prefix: tuple[int, ...]


class FakeTeacher:
    """Deterministic CPU teacher with observable branch-cache ownership."""

    def __init__(self) -> None:
        self.next_uid = 1
        self.advance_edges: list[tuple[int, int]] = []
        self.forward_batches: list[int] = []

    def root(self, prefix: Iterable[int]) -> CacheState:
        return CacheState(0, None, tuple(int(x) for x in prefix))

    def logits(self, cache: CacheState) -> list[float]:
        # Two admitted ARC-token alternatives at shallow depths and EOS after
        # the initial prefix.  The table is deterministic and intentionally
        # has no relationship to the trained model's predictions.
        seed = sum((index + 1) * token for index, token in enumerate(cache.prefix))
        preferred = (seed + len(cache.prefix) + 2) % 10
        second = (preferred + 1) % 10
        values = [-7.0] * 16
        values[preferred] = 4.0
        values[second] = 2.5
        if len(cache.prefix) >= 2:
            values[EOS_ID] = 3.0
        return values

    def batch_logits(self, caches: list[CacheState]) -> list[list[float]]:
        self.forward_batches.append(len(caches))
        return [self.logits(cache) for cache in caches]

    def advance(self, cache: CacheState, token: int) -> CacheState:
        child = CacheState(self.next_uid, cache.uid, cache.prefix + (int(token),))
        self.next_uid += 1
        self.advance_edges.append((cache.uid, child.uid))
        return child


def log_softmax(values: list[float]) -> list[float]:
    maximum = max(values)
    normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in values))
    return [value - normalizer for value in values]


def admitted(logits: list[float], score: float, max_score: float) -> list[tuple[float, int]]:
    log_probs = log_softmax(logits)
    return sorted(
        ((score - log_probs[token], token) for token in ARC_TOKENS if score - log_probs[token] < max_score),
        key=lambda item: item[0],
    )


def serial_dfs(
    model: FakeTeacher,
    cache: CacheState,
    remaining: int,
    max_score: float,
    score: float,
) -> list[tuple[float, tuple[int, ...]]]:
    """CPU transcription of turbo_dfs' threshold/EOS recursion."""
    suffixes: list[tuple[float, tuple[int, ...]]] = []
    candidates: list[tuple[float, int]] = []
    for next_score, token in admitted(model.logits(cache), score, max_score):
        if token == EOS_ID:
            suffixes.append((next_score, (token,)))
        elif remaining > 1:
            candidates.append((next_score, token))
    for next_score, token in candidates:
        child = model.advance(cache, token)
        for child_score, child_suffix in serial_dfs(model, child, remaining - 1, max_score, next_score):
            suffixes.append((child_score, (token,) + child_suffix))
    return suffixes


def batched_dfs(
    model: FakeTeacher,
    root: CacheState,
    remaining: int,
    max_score: float,
    width: int,
) -> list[tuple[float, tuple[int, ...]]]:
    """Batch independent branch forwards while retaining every DFS branch."""
    frontier: list[tuple[CacheState, int, float, tuple[int, ...]]] = [(root, remaining, 0.0, ())]
    suffixes: list[tuple[float, tuple[int, ...]]] = []
    while frontier:
        batch = frontier[:width]
        del frontier[:width]
        logits_batch = model.batch_logits([state[0] for state in batch])
        for (cache, depth, score, prefix), logits in zip(batch, logits_batch, strict=True):
            for next_score, token in admitted(logits, score, max_score):
                if token == EOS_ID:
                    suffixes.append((next_score, prefix + (token,)))
                elif depth > 1:
                    child = model.advance(cache, token)
                    frontier.append((child, depth - 1, next_score, prefix + (token,)))
    return suffixes


def canonical_candidates(rows: list[tuple[float, tuple[int, ...]]]) -> list[dict[str, Any]]:
    return [
        {"score": float(score), "tokens": [int(token) for token in tokens]}
        for score, tokens in sorted(rows, key=lambda item: (item[0], item[1]))
    ]


def run_cpu_semantic_probe() -> dict[str, Any]:
    serial_model = FakeTeacher()
    serial = serial_dfs(serial_model, serial_model.root((4, 7)), PROBE_MAX_NEW_TOKENS, PROBE_MAX_SCORE, 0.0)
    batched_model = FakeTeacher()
    batched = batched_dfs(
        batched_model,
        batched_model.root((4, 7)),
        PROBE_MAX_NEW_TOKENS,
        PROBE_MAX_SCORE,
        PROBE_WIDTH,
    )
    serial_rows = canonical_candidates(serial)
    batched_rows = canonical_candidates(batched)
    if not serial_rows:
        raise ProbeError("CPU DFS fixture admitted no candidates")
    if serial_rows != batched_rows:
        raise ProbeError("width-4 batched candidate set differs from serial DFS")
    if any(not row["tokens"] or row["tokens"][-1] != EOS_ID for row in serial_rows):
        raise ProbeError("DFS returned a non-EOS terminal or post-EOS suffix")
    if any(len(row["tokens"]) > PROBE_MAX_NEW_TOKENS for row in serial_rows):
        raise ProbeError("DFS exceeded max_new_tokens")
    if not batched_model.forward_batches or max(batched_model.forward_batches) > PROBE_WIDTH:
        raise ProbeError("batched probe exceeded width-4 forward capacity")
    if len(set(child for _, child in serial_model.advance_edges)) != len(serial_model.advance_edges):
        raise ProbeError("serial branch cache IDs were reused")
    if len(set(child for _, child in batched_model.advance_edges)) != len(batched_model.advance_edges):
        raise ProbeError("batched branch cache IDs were reused")
    if any(parent == child for parent, child in serial_model.advance_edges + batched_model.advance_edges):
        raise ProbeError("branch cache advanced in place")

    # Explicit boundary cases from the source contract.
    # A uniform 16-way distribution has NLL log(16)≈2.77; use a separate
    # threshold here so the EOS admission boundary is exercised explicitly.
    one_step = admitted([0.0] * 16, 0.0, 3.0)
    if not one_step or not any(token == EOS_ID for _, token in one_step):
        raise ProbeError("EOS threshold admission test failed")
    if len(set(serial_model.logits(serial_model.root((4, 7)))) ) < 3:
        raise ProbeError("fixture does not exercise score ordering")
    return {
        "status": "complete",
        "algorithm": "CPU serial turbo_dfs transcription vs width-4 batched branch forwards",
        "max_new_tokens": PROBE_MAX_NEW_TOKENS,
        "max_score": PROBE_MAX_SCORE,
        "width": PROBE_WIDTH,
        "serial_candidate_count": len(serial_rows),
        "batched_candidate_count": len(batched_rows),
        "candidate_set_equal": True,
        "eos_all_terminal": True,
        "branch_cache_isolation": True,
        "serial_forward_batch_sizes": serial_model.forward_batches,
        "batched_forward_batch_sizes": batched_model.forward_batches,
        "candidates": serial_rows,
        "runtime_boundary": {
            "threshold": "strict cumulative score < max_score",
            "nll": "cumulative score minus log_softmax(logits) for each ARC token",
            "eos": "EOS is admitted as a terminal suffix even when remaining depth is 1",
            "cache": "each candidate branch receives a distinct immutable cache state",
            "uno_unsupported": [
                "Frozen Uno TwoPassDecoder commits one accepted path and exposes no all-alternatives DFS API.",
                "Frozen Uno width4 verification is greedy/speculative acceptance, not cumulative-NLL threshold search.",
                "This CPU probe does not compare trained-model logits, CUDA KV pages, or ARC outputs.",
            ],
        },
    }


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    root = args.prepared_root.expanduser().resolve()
    require_fresh_directory(root)
    nvarc = validate_nvarc_source(args.nvarc_source.expanduser().resolve())
    uno = validate_uno_source(args.uno_source.expanduser().resolve(), args.uno_manifest.expanduser().resolve())
    teacher = validate_teacher(args.teacher_adapter.expanduser().resolve())
    prompts = validate_support_prompts(args.prompt_run.expanduser().resolve())
    model = validate_model(args.model.expanduser().resolve())
    cpu_result = run_cpu_semantic_probe()
    plan = {
        "schema": SCHEMA,
        "status": "prepared_cpu_only",
        "gpu_launch_allowed": False,
        "gpu_launch_owner": "root",
        "task_id": TASK_ID,
        "scope": "Training-only support-prompt DFS candidate semantics; no query labels, ARC score, or model inference",
        "nvarc_profile_source": nvarc,
        "uno_source": uno,
        "teacher_adapter": teacher,
        "model": model,
        "support_prompts": prompts,
        "probe_contract": {
            "max_new_tokens": PROBE_MAX_NEW_TOKENS,
            "max_score": PROBE_MAX_SCORE,
            "width": PROBE_WIDTH,
            "comparison": "serial threshold DFS and width-4 batched independent branch forwards",
            "query_outputs_read": False,
            "cuda_or_model_launch": False,
        },
        "unsupported_integration": [
            "Uno TwoPassDecoder has one Sequence/cache frontier, while turbo_dfs keeps many candidate past_key_values branches.",
            "A real width-4 DFS adapter needs branch-local KV-page allocation/copy and score/NLL accumulation before candidate commit.",
            "The existing proposal LoRA can draft noise rows but does not implement threshold-admitted DFS alternatives.",
        ],
    }
    atomic_json(root / "PLAN.json", plan)
    atomic_json(root / "MANIFEST.json", {
        "schema": SCHEMA + "-manifest",
        "plan_sha256": sha256(root / "PLAN.json"),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "nvarc_source_sha256": nvarc["sha256"],
        "uno_manifest_sha256": uno["manifest_sha256"],
        "teacher_weights_sha256": teacher["weights_sha256"],
        "support_prompt_bundle_sha256": prompts["sha256"],
        "query_outputs_read": False,
        "gpu_launch_allowed": False,
    })
    atomic_json(root / "CPU_RESULT.json", cpu_result)
    atomic_json(root / "STATUS.json", {
        "schema": SCHEMA + "-status",
        "status": "prepared_cpu_complete",
        "prepared_unix": time.time(),
        "gpu_launch_allowed": False,
        "plan": str(root / "PLAN.json"),
        "cpu_result": str(root / "CPU_RESULT.json"),
    })
    (root / "COMMANDS.txt").write_text(
        "CPU validation:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python {Path(__file__).resolve()} --validate-only --prepared-root {root}\n"
        "\nNo GPU command is emitted by this probe. Root must design and launch any full-model branch-cache gate separately.\n",
        encoding="utf-8",
    )
    return {"status": "prepared_cpu_complete", "prepared_root": str(root), "cpu_result": cpu_result}


def validate_prepared(root: Path) -> dict[str, Any]:
    plan = read_json(require_file(root / "PLAN.json", "DFS plan"), "DFS plan")
    manifest = read_json(require_file(root / "MANIFEST.json", "DFS manifest"), "DFS manifest")
    result = read_json(require_file(root / "CPU_RESULT.json", "CPU result"), "CPU result")
    status = read_json(require_file(root / "STATUS.json", "DFS status"), "DFS status")
    if plan.get("schema") != SCHEMA or plan.get("gpu_launch_allowed") is not False:
        raise ProbeError("DFS plan admission mismatch")
    if manifest.get("plan_sha256") != sha256(root / "PLAN.json"):
        raise ProbeError("DFS manifest plan hash mismatch")
    if result.get("status") != "complete" or result.get("candidate_set_equal") is not True:
        raise ProbeError("CPU semantic result is not complete/equivalent")
    if status.get("status") != "prepared_cpu_complete":
        raise ProbeError("prepared status is not terminal CPU-complete")
    # Recheck only the exact bound sources and adapter; no model is loaded.
    validate_nvarc_source(Path(plan["nvarc_profile_source"]["path"]))
    validate_uno_source(Path(plan["uno_source"]["source_root"]), Path(plan["uno_source"]["manifest_path"]))
    validate_teacher(Path(plan["teacher_adapter"]["path"]))
    validate_support_prompts(Path(plan["support_prompts"]["path"]).parent)
    validate_model(Path(plan["model"]["path"]))
    return {
        "status": "valid_cpu_only",
        "prepared_root": str(root),
        "candidate_count": int(result["serial_candidate_count"]),
        "gpu_launch_allowed": False,
        "query_outputs_read": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--cpu-test", action="store_true")
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--nvarc-source", type=Path, default=DEFAULT_NVARC_SOURCE)
    parser.add_argument("--uno-source", type=Path, default=DEFAULT_UNO_SOURCE)
    parser.add_argument("--uno-manifest", type=Path, default=DEFAULT_UNO_MANIFEST)
    parser.add_argument("--prompt-run", type=Path, default=DEFAULT_PROMPT_RUN)
    parser.add_argument("--teacher-adapter", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        if args.cpu_test:
            print(json.dumps(run_cpu_semantic_probe(), indent=2, sort_keys=True))
        elif args.prepare:
            print(json.dumps(prepare(args), indent=2, sort_keys=True))
        else:
            print(json.dumps(validate_prepared(args.prepared_root.expanduser().resolve()), indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"DFS candidate probe failed: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
