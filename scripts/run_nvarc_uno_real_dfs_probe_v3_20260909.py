#!/usr/bin/env python3
"""Prepare/run a correctness-first real-model NVARC threshold-DFS probe.

The NVARC profile's ``turbo_dfs`` keeps one KV cache per live candidate and
admits a token only when its *cumulative* negative log likelihood is strictly
below ``-log(0.2)``.  The frozen Uno runner has no branch-cache fork API, so
the GPU path below deliberately recomputes every branch from its immutable
token prefix.  This is a correctness baseline, never a speed claim.

The run also records the existing Uno width-1 and width-4 teacher controls.
Width 4 remains the frozen greedy speculative verifier; it is not silently
reported as an implementation of threshold DFS.  A future efficient port
needs a branch-local KV API in the Uno engine.

Preparation and validation are CPU-only.  Root owns any ``--run`` launch.
Only support prompts from the train-only aa4ec2a5 bundle are read; query
outputs and labels are never loaded.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_nvarc_uno_dfs_candidate_probe_20260909 as prep
import run_nvarc_uno_full4b_teacher_equivalence_20260909 as gate


RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_PREPARED = RUN_BASE / (
    "nvarc_uno_real_dfs_probe_aa4ec2a5_20260909_v3"
)
DEFAULT_NVARC_SOURCE = prep.DEFAULT_NVARC_SOURCE
DEFAULT_UNO_SOURCE = prep.DEFAULT_UNO_SOURCE
DEFAULT_UNO_MANIFEST = prep.DEFAULT_UNO_MANIFEST
DEFAULT_PROMPT_RUN = prep.DEFAULT_PROMPT_RUN
DEFAULT_TEACHER = prep.DEFAULT_TEACHER
DEFAULT_MODEL = prep.DEFAULT_MODEL

TASK_ID = prep.TASK_ID
EOS_ID = 15
ARC_TOKENS = tuple(range(11)) + (EOS_ID,)
MAX_NEW_TOKENS = 931
THRESHOLD_PROBABILITY = 0.2
MAX_SCORE = -math.log(THRESHOLD_PROBABILITY)
UNO_WIDTH = 4
PROBE_SEED = 20260909
SCHEMA = "nvarc-uno-real-dfs-probe-v1"


class ProbeError(RuntimeError):
    """Fail-closed preparation or run error."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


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


def require_dir(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise ProbeError(f"missing {label}: {path}")
    return path


def require_fresh(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ProbeError(f"refusing to overwrite non-empty {label}: {path}")
    path.mkdir(parents=True, exist_ok=True)


def validate_bindings(args: argparse.Namespace) -> dict[str, Any]:
    """Validate all immutable inputs without importing CUDA/model code."""
    nvarc = prep.validate_nvarc_source(args.nvarc_source.expanduser().resolve())
    parsed = ast.parse(args.nvarc_source.read_text())
    source_vocab = next(ast.literal_eval(n.value) for n in parsed.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ARC_VOCAB' for t in n.targets))
    if tuple(source_vocab.values()) != ARC_TOKENS:
        raise ProbeError('token admission differs from actual NVARC source, including newline')
    uno = prep.validate_uno_source(
        args.uno_source.expanduser().resolve(),
        args.uno_manifest.expanduser().resolve(),
    )
    teacher = prep.validate_teacher(args.teacher_adapter.expanduser().resolve())
    prompts = prep.validate_support_prompts(args.prompt_run.expanduser().resolve())
    model = prep.validate_model(args.model.expanduser().resolve())
    if prompts["task_id"] != TASK_ID or prompts["query_outputs_included"] is not False:
        raise ProbeError("support prompt bundle is not query-label safe")
    return {
        "nvarc_profile_source": nvarc,
        "uno_source": uno,
        "teacher_adapter": teacher,
        "support_prompts": prompts,
        "model": model,
    }


def write_api_extension(path: Path) -> None:
    path.write_text(
        "# Required Uno API for an efficient threshold-DFS port\n\n"
        "The current probe is a real-model width-1 correctness baseline. It "
        "recomputes each immutable prefix with `ModelRunner.stage_prefill` "
        "because the frozen Uno `TwoPassDecoder` commits one accepted path.\n\n"
        "A real width-4 threshold-DFS implementation needs a reviewed API "
        "between `ModelRunner` and `TwoPassDecoder` with these properties:\n\n"
        "1. `prefill_branch(prefix_tokens)` returns logits for the next token "
        "and a branch-local KV handle.\n"
        "2. `fork_branch(parent_handle, token_ids)` copies or aliases the "
        "parent KV pages with copy-on-write ownership; siblings may not share "
        "a mutable sequence frontier.\n"
        "3. A batched `advance_branches(handles, token_ids)` returns one logits "
        "vector per branch and preserves branch IDs.\n"
        "4. The caller can retain all candidates admitted by strict cumulative "
        "NLL `< -log(0.2)`, including terminal EOS, before committing one "
        "chosen answer.\n\n"
        "`TwoPassDecoder._apply_committed_rows` currently publishes one path "
        "to one `Sequence`; its width-4 verifier therefore cannot satisfy this "
        "contract. The frozen source is not modified by this probe.\n",
        encoding="utf-8",
    )


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    root = args.prepared_root.expanduser().resolve()
    require_fresh(root, "real DFS prepared root")
    bindings = validate_bindings(args)
    prompt_path = Path(bindings["support_prompts"]["path"])
    plan = {
        "schema": SCHEMA,
        "status": "prepared_cpu_only",
        "gpu_launch_allowed": False,
        "gpu_launch_owner": "root",
        "task_id": TASK_ID,
        "scope": (
            "Real NVARC teacher threshold-DFS baseline on support-only "
            "aa4ec2a5 prompts; no query labels, ARC score, or speed claim"
        ),
        **bindings,
        "prompt_bundle": {
            "path": str(prompt_path),
            "sha256": sha256(prompt_path),
            "query_outputs_included": False,
        },
        "dfs_contract": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_id": EOS_ID,
            "arc_token_ids": list(ARC_TOKENS),
            "threshold_probability": THRESHOLD_PROBABILITY,
            "max_score": MAX_SCORE,
            "strict_comparison": "cumulative_nll < -log(0.2)",
            "score_rounding": (
                "each recursion starts from torch.tensor(scores, "
                "dtype=torch.bfloat16), matching profile turbo_dfs"
            ),
            "deadline_seconds": 540,
            "node_cap": None,
            "branch_policy": "fresh prefill of each immutable token prefix",
            "terminal_policy": "EOS is retained as a terminal candidate",
        },
        "prompt_selection": "first frozen prompt, both support pairs; independent of outputs",
        "width4_control": {
            "enabled": True,
            "width": UNO_WIDTH,
            "description": (
                "frozen Uno teacher-only speculative verifier control; "
                "not threshold DFS"
            ),
            "temperature": 0.0,
            "noise_mode": "deterministic_uniform",
            "mask_token_id": 13,
            "seed": PROBE_SEED,
        },
        "runtime": {
            "python": "/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python",
            "attention_backend": "fa2",
            "enforce_eager": True,
            "base_dtype": "bfloat16",
            "teacher_lora_always_on": True,
            "local_files_only": True,
            "no_proposal_adapter": True,
        },
        "unsupported_claims": [
            "A complete DFS candidate set is inconclusive if the 540-second profile deadline is hit.",
            "Width-4 Uno output is a verifier control, not proof of threshold-DFS equivalence.",
            "Fresh-prefix recomputation is intentionally not a throughput estimate.",
            "Support prompts are not scored because query outputs are excluded.",
        ],
    }
    atomic_json(root / "PLAN.json", plan)
    manifest = {
        "schema": SCHEMA + "-manifest",
        "plan_sha256": sha256(root / "PLAN.json"),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "nvarc_source_sha256": bindings["nvarc_profile_source"]["sha256"],
        "uno_manifest_sha256": bindings["uno_source"]["manifest_sha256"],
        "teacher_weights_sha256": bindings["teacher_adapter"]["weights_sha256"],
        "support_prompt_bundle_sha256": sha256(prompt_path),
        "query_outputs_read": False,
        "gpu_launch_allowed": False,
    }
    atomic_json(root / "MANIFEST.json", manifest)
    write_api_extension(root / "API_EXTENSION.md")
    atomic_json(root / "STATUS.json", {
        "schema": SCHEMA + "-status",
        "status": "prepared_cpu_only",
        "prepared_unix": time.time(),
        "gpu_launch_allowed": False,
        "plan": str(root / "PLAN.json"),
    })
    (root / "COMMANDS.txt").write_text(
        "CPU validation:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python "
        f"{Path(__file__).resolve()} --validate-only --prepared-root {root}\n\n"
        "Root-owned GPU launch after review:\n"
        f"/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python "
        f"{Path(__file__).resolve()} --run --prepared-root {root}\n",
        encoding="utf-8",
    )
    return {
        "status": "prepared_cpu_only",
        "prepared_root": str(root),
        "plan_sha256": manifest["plan_sha256"],
        "gpu_launch_allowed": False,
        "query_outputs_read": False,
    }


def validate_prepared(root: Path) -> dict[str, Any]:
    root = root.expanduser().resolve()
    plan = read_json(require_file(root / "PLAN.json", "real DFS plan"), "real DFS plan")
    manifest = read_json(require_file(root / "MANIFEST.json", "real DFS manifest"), "real DFS manifest")
    status = read_json(require_file(root / "STATUS.json", "real DFS status"), "real DFS status")
    if plan.get("schema") != SCHEMA or plan.get("gpu_launch_allowed") is not False:
        raise ProbeError("real DFS plan admission mismatch")
    if manifest.get("plan_sha256") != sha256(root / "PLAN.json"):
        raise ProbeError("real DFS manifest plan hash mismatch")
    if status.get("status") not in {
        "prepared_cpu_only", "running", "complete", "inconclusive", "failed"
    }:
        raise ProbeError(f"invalid real DFS status: {status.get('status')!r}")
    if manifest.get('script_sha256') != sha256(Path(__file__)):
        raise ProbeError('script drift after preparation')
    extension = require_file(root / "API_EXTENSION.md", "Uno API extension note")
    if "branch-local KV" not in extension.read_text(encoding="utf-8"):
        raise ProbeError("API extension note lost branch-local KV requirement")
    args = argparse.Namespace(
        nvarc_source=Path(plan["nvarc_profile_source"]["path"]),
        uno_source=Path(plan["uno_source"]["source_root"]),
        uno_manifest=Path(plan["uno_source"]["manifest_path"]),
        teacher_adapter=Path(plan["teacher_adapter"]["path"]),
        prompt_run=Path(plan["support_prompts"]["path"]).parent,
        model=Path(plan["model"]["path"]),
    )
    bindings = validate_bindings(args)
    if bindings["nvarc_profile_source"]["sha256"] != plan["nvarc_profile_source"]["sha256"]:
        raise ProbeError("NVARC source drift after preparation")
    if bindings["uno_source"]["manifest_sha256"] != plan["uno_source"]["manifest_sha256"]:
        raise ProbeError("Uno source manifest drift after preparation")
    if bindings["teacher_adapter"]["weights_sha256"] != plan["teacher_adapter"]["weights_sha256"]:
        raise ProbeError("teacher adapter drift after preparation")
    prompt_path = Path(plan["support_prompts"]["path"])
    if sha256(prompt_path) != plan["prompt_bundle"]["sha256"]:
        raise ProbeError("support prompt bundle drift after preparation")
    return {
        "status": "valid_cpu_only",
        "prepared_root": str(root),
        "task_id": plan["task_id"],
        "max_new_tokens": plan["dfs_contract"]["max_new_tokens"],
        "threshold_probability": plan["dfs_contract"]["threshold_probability"],
        "gpu_launch_allowed": False,
        "query_outputs_read": False,
    }


def _bf16_score(score: float) -> float:
    """Round one cumulative score exactly as profile turbo_dfs does."""
    import torch

    return float(torch.tensor([score], dtype=torch.bfloat16).item())


def _candidate_scores(logits: Any, score: float) -> list[tuple[float, int]]:
    """Return strict-threshold ARC candidates with profile BF16 score roundtrip."""
    import torch

    rounded_score = torch.tensor([score], dtype=torch.bfloat16).view(1, 1)
    log_probs = logits.float().cpu().log_softmax(-1).view(1, -1)
    nll = rounded_score - log_probs
    rows = []
    for token in ARC_TOKENS:
        value = float(nll[0, token].item())
        if value < MAX_SCORE:
            rows.append((value, int(token)))
    return sorted(rows, key=lambda row: row[0])


@dataclasses.dataclass
class DFSRunState:
    started_unix: float
    end_time: float
    nodes: int = 0
    prefill_forwards: int = 0
    eos_candidates: int = 0
    admitted_edges: int = 0
    max_depth: int = 0
    deadline_hit: bool = False
    length_cap_hits: int = 0
    terminal_beams: list[tuple[float, tuple[int, ...]]] = dataclasses.field(default_factory=list)

    def timed_out(self) -> bool:
        if time.time() >= self.end_time:
            self.deadline_hit = True
            return True
        return False


def _serial_real_dfs(
    eval_prefix: Callable[[list[int]], Any],
    prefix: list[int],
    remaining: int,
    score: float,
    depth: int,
    state: DFSRunState,
) -> list[tuple[float, tuple[int, ...]]]:
    """Serial transcription of profile ``turbo_dfs`` over a real teacher."""
    if state.timed_out():
        return []
    state.nodes += 1
    state.max_depth = max(state.max_depth, depth)
    if state.nodes % 50 == 0:
        print(json.dumps({'stage':'dfs','nodes':state.nodes,'max_depth':state.max_depth,'elapsed':time.time()-state.started_unix}), flush=True)
    logits = eval_prefix(prefix)
    state.prefill_forwards += 1
    candidates = _candidate_scores(logits, score)
    suffixes: list[tuple[float, tuple[int, ...]]] = []
    recursive_candidates: list[tuple[float, int]] = []
    for next_score, token in candidates:
        state.admitted_edges += 1
        if token == EOS_ID:
            state.eos_candidates += 1
            suffixes.append((next_score, (token,)))
        elif remaining > 1:
            recursive_candidates.append((next_score, token))
        else:
            state.length_cap_hits += 1
    for next_score, token in recursive_candidates:
        if state.timed_out():
            break
        child = _serial_real_dfs(
            eval_prefix,
            prefix + [token],
            remaining - 1,
            next_score,
            depth + 1,
            state,
        )
        for child_score, child_suffix in child:
            suffixes.append((child_score, (token,) + child_suffix))
    state.timed_out()  # A final forward can cross the deadline without another child.
    return suffixes


def _new_sequence(Sequence: Any, runner: Any, ids: list[int]) -> Any:
    """Create a fresh sequence with a private table for one prefill/control."""
    block_size = int(runner.block_size)
    table_blocks = math.ceil((len(ids) + 1) / block_size)
    capacity = int(getattr(runner.block_workspace, "max_blocks_per_seq", 0))
    if capacity <= 0 or table_blocks > capacity:
        raise ProbeError(
            f"prefix requires {table_blocks} blocks but Uno workspace capacity is {capacity}"
        )
    seq = Sequence(ids, max_completion_tokens=MAX_NEW_TOKENS)
    # A single direct prefill is isolated by reset_context(); reusing these
    # physical pages across sequential calls is safe because no branch lives
    # after its logits are copied to CPU.
    seq.block_table = list(range(table_blocks))
    return seq


def _real_prefill_factory(runner: Any, Sequence: Any, reset_context: Callable[[], None]):
    import torch

    def evaluate(ids: list[int]) -> Any:
        seq = _new_sequence(Sequence, runner, ids)
        input_ids, positions = runner.stage_prefill([seq])
        try:
            with torch.inference_mode():
                hidden = runner.model(input_ids, positions)
                logits = runner.model.compute_logits(hidden)[-1].detach().float().cpu()
            return logits
        finally:
            reset_context()

    return evaluate


def _width_control(
    runner: Any,
    Sequence: Any,
    SamplingParams: Any,
    ids: list[int],
    width: int,
) -> dict[str, Any]:
    import torch

    seq = gate._direct_sequence(Sequence, runner, ids, MAX_NEW_TOKENS)
    params = SamplingParams(
        temperature=0.0,
        top_k=None,
        top_p=None,
        max_tokens=MAX_NEW_TOKENS,
        ignore_eos=False,
        stop_token_ids=[EOS_ID],
        noise_mode="deterministic_uniform",
        mask_token_id=13,
        noise_salt=PROBE_SEED,
        diffusion_block_size=width,
    )
    torch.cuda.synchronize()
    started = time.perf_counter()
    out: list[int] = []
    first = runner.run([seq], True, params) or [[]]
    if first[0]:
        out.extend(int(token) for token in first[0])
    while len(out) < MAX_NEW_TOKENS and (not out or out[-1] != EOS_ID):
        step = runner.run([seq], False, params) or [[]]
        if not step[0]:
            break
        out.extend(int(token) for token in step[0])
    torch.cuda.synchronize()
    return {
        "tokens": out,
        "seconds": time.perf_counter() - started,
        "eos": bool(out and out[-1] == EOS_ID),
        "cap_hit": len(out) >= MAX_NEW_TOKENS,
        "stats": dict(seq.stats),
        "cuda_graph_hits": int(getattr(runner, "cuda_graph_hits", 0)),
        "cuda_graph_misses": int(getattr(runner, "cuda_graph_misses", 0)),
        "width": width,
    }


def run_gpu(root: Path) -> dict[str, Any]:
    import torch
    sys.setrecursionlimit(max(sys.getrecursionlimit(), MAX_NEW_TOKENS + 1000))

    if not torch.cuda.is_available():
        raise ProbeError("real DFS run requires CUDA")
    plan = read_json(root / "PLAN.json", "real DFS plan")
    validate_prepared(root)
    status = read_json(root / "STATUS.json", "real DFS status")
    if status.get("status") != "prepared_cpu_only":
        raise ProbeError(f"refusing to run from status {status.get('status')!r}")
    started_unix = time.time()
    atomic_json(root / "STATUS.json", {
        "schema": SCHEMA + "-status",
        "status": "running",
        "started_unix": started_unix,
        "gpu_launch_allowed": False,
        "gpu_launch_owner": "root",
        "plan": str(root / "PLAN.json"),
    })
    model_path = Path(plan["model"]["path"])
    teacher = Path(plan["teacher_adapter"]["path"])
    source = Path(plan["uno_source"]["source_root"])
    prompt_path = Path(plan["prompt_bundle"]["path"])
    sys.path.insert(0, str(source))
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.sampling_params import SamplingParams
    from nano_vllm_uno.utils.context import reset_context
    from transformers import AutoTokenizer

    prompts_payload = read_json(prompt_path, "support-only prompt bundle")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    prompt_ids: list[tuple[str, list[int]]] = []
    for row in prompts_payload["prompts"]:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ProbeError("invalid support-only prompt row")
        prompt_ids.append((str(row["name"]), tokenizer.encode(row["text"], add_special_tokens=False)))
    prompt_ids = prompt_ids[:1]  # Frozen first prompt: both supplied support pairs, no label-based selection.
    atomic_json(root / 'PROMPT_SELECTION.json', {'names':[name for name, _ in prompt_ids], 'reason':'first frozen prompt includes both support pairs; correctness-first actual search', 'query_labels_used':False})
    if not prompt_ids:
        raise ProbeError("no support prompts")
    prompt_max = max(len(ids) for _, ids in prompt_ids)
    config = gate.runner_config(model_path, prompt_max, MAX_NEW_TOKENS, teacher=teacher)
    config.max_diffusion_block_size = UNO_WIDTH
    config.cuda_graph_block_sizes = [1, UNO_WIDTH]
    config.enforce_eager = True
    config.decode_timing = False
    torch.manual_seed(PROBE_SEED)
    torch.cuda.manual_seed_all(PROBE_SEED)
    runner = ModelRunner(config, 0, [])
    records: list[dict[str, Any]] = []
    try:
        evaluate = _real_prefill_factory(runner, Sequence, reset_context)
        # One warmup is deliberately outside the measured records. It is only
        # a model/context sanity check and is retained in the receipt.
        warmup_logits = evaluate(prompt_ids[0][1])
        if tuple(warmup_logits.shape) != (16,):
            raise ProbeError(f"unexpected Uno logits shape: {tuple(warmup_logits.shape)}")
        atomic_json(root / "WARMUP.json", {
            "status": "complete",
            "prompt": prompt_ids[0][0],
            "vocab": int(warmup_logits.numel()),
        })
        for index, (name, ids) in enumerate(prompt_ids):
            started = time.perf_counter()
            state = DFSRunState(
                started_unix=time.time(),
                end_time=time.time() + 540.0,
            )
            beams = _serial_real_dfs(
                evaluate,
                list(ids),
                MAX_NEW_TOKENS,
                0.0,
                0,
                state,
            )
            beams = sorted(beams, key=lambda row: (row[0], row[1]))
            record: dict[str, Any] = {
                "name": name,
                "prompt_tokens": len(ids),
                "dfs": {
                    "status": "inconclusive" if state.deadline_hit or state.length_cap_hits else "complete",
                    "length_cap_hits": state.length_cap_hits,
                    "seconds": time.perf_counter() - started,
                    "nodes": state.nodes,
                    "prefill_forwards": state.prefill_forwards,
                    "admitted_edges": state.admitted_edges,
                    "eos_candidates": state.eos_candidates,
                    "max_depth": state.max_depth,
                    "deadline_hit": state.deadline_hit,
                    "candidate_count": len(beams),
                    "all_terminal_eos": bool(beams) and all(row[1] and row[1][-1] == EOS_ID for row in beams),
                    "candidates": [
                        {"score": float(score), "tokens": [int(token) for token in suffix]}
                        for score, suffix in beams
                    ],
                },
            }
            atomic_json(root / "DFS_RESULT.json", record)
            print(json.dumps({'stage':'dfs_finished','status':record['dfs']['status'],'nodes':state.nodes,'candidates':len(beams)}), flush=True)
            # The width controls are measured after DFS. Their outputs are
            # separate evidence and never turn an incomplete DFS into a pass.
            record["width1_control"] = _width_control(runner, Sequence, SamplingParams, ids, 1)
            record["width4_control"] = _width_control(runner, Sequence, SamplingParams, ids, UNO_WIDTH)
            record["width_controls_exact"] = bool(
                record["width1_control"]["tokens"] == record["width4_control"]["tokens"]
                and record["width1_control"]["eos"]
                and record["width4_control"]["eos"]
                and not record["width1_control"]["cap_hit"]
                and not record["width4_control"]["cap_hit"]
            )
            atomic_json(root / "CURRENT.json", record)
            records.append(record)
            atomic_json(root / "RECORDS.json", records)
        finished = time.time()
        complete = all(row["dfs"]["status"] == "complete" for row in records)
        result = {
            "schema": SCHEMA + "-result",
            "status": "complete" if complete else "inconclusive",
            "started_unix": started_unix,
            "finished_unix": finished,
            "records": records,
            "binding": {
                "plan_sha256": sha256(root / "PLAN.json"),
                "prompt_bundle_sha256": sha256(prompt_path),
                "teacher_weights_sha256": plan["teacher_adapter"]["weights_sha256"],
            },
            "claims": {
                "real_model_width1_threshold_dfs": complete,
                "width4_threshold_dfs_equivalence": False,
                "width4_control_is_frozen_uno_speculative_verifier": True,
                "speed_claim": False,
                "arc_score_claim": False,
            },
        }
        atomic_json(root / "RESULT.json", result)
        atomic_json(root / "STATUS.json", {
            "schema": SCHEMA + "-status",
            "status": result["status"],
            "started_unix": started_unix,
            "finished_unix": finished,
            "gpu_launch_allowed": False,
            "gpu_launch_owner": "root",
            "result": str(root / "RESULT.json"),
        })
        return result
    except Exception as exc:
        atomic_json(root / "ERROR.json", {
            "schema": SCHEMA + "-error",
            "status": "failed",
            "started_unix": started_unix,
            "finished_unix": time.time(),
            "error": repr(exc),
        })
        atomic_json(root / "STATUS.json", {
            "schema": SCHEMA + "-status",
            "status": "failed",
            "started_unix": started_unix,
            "finished_unix": time.time(),
            "gpu_launch_allowed": False,
            "gpu_launch_owner": "root",
            "error": str(exc),
        })
        raise
    finally:
        runner.exit()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--nvarc-source", type=Path, default=DEFAULT_NVARC_SOURCE)
    parser.add_argument("--uno-source", type=Path, default=DEFAULT_UNO_SOURCE)
    parser.add_argument("--uno-manifest", type=Path, default=DEFAULT_UNO_MANIFEST)
    parser.add_argument("--prompt-run", type=Path, default=DEFAULT_PROMPT_RUN)
    parser.add_argument("--teacher-adapter", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        root = args.prepared_root.expanduser().resolve()
        if args.prepare:
            result = prepare(args)
        elif args.validate_only:
            result = validate_prepared(root)
        else:
            result = run_gpu(root)
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0
    except Exception as exc:
        print(f"real DFS probe failed: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
