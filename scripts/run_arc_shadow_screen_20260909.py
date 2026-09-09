#!/usr/bin/env python3
"""Label-safe shadow screening for ARC task difficulty.

This utility performs only a screening request.  It does not solve tasks,
execute Python/REPL code, read query labels, sort a panel, route inference,
or alter another runner's queue.  A separate full solver may use the
screening estimate later, but this module never does so.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

EXPECTED_PANEL = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_task_triage_development15_20260909/challenges.json"
)
ARTIFACT_ROOT = Path("/media/jcole75/8T")
SCHEMA = "arc2-shadow-screen-v1"
RECEIPT_SCHEMA = "arc2-shadow-screen-task-receipt-v1"
SUMMARY_SCHEMA = "arc2-shadow-screen-summary-v1"
TARGET_SEMANTICS = (
    "Expected fraction of this task's visible query items for which at least one "
    "of up to two candidate answers from a full executable-solver run is exactly "
    "correct within the stated effort budget; not probability that at least one "
    "query is solved."
)
ESTIMATE_KEYS = {
    "solve_probability",
    "expected_seconds",
    "rule_hypothesis",
    "uncertainty",
}
ACCEPTED_FINISH_REASONS = {"stop", "eos_token"}


class ScreenError(ValueError):
    pass


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )


def _regular_file(path: Path, label: str) -> Path:
    path = path.expanduser()
    if path.is_symlink() or not path.is_file():
        raise ScreenError(f"{label} must be a regular file: {path}")
    return path


def _require_artifact_path(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_relative_to(ARTIFACT_ROOT.resolve()):
        raise ScreenError(f"{label} must be under {ARTIFACT_ROOT}: {path}")
    return path


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    _atomic_bytes(path, text.encode("utf-8"))


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(_regular_file(path, label).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScreenError(f"invalid {label}: {path}: {exc}") from exc


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _validate_grid(grid: Any, label: str) -> None:
    if not isinstance(grid, list) or not grid:
        raise ScreenError(f"{label} must be a nonempty grid")
    width = None
    for row in grid:
        if not isinstance(row, list) or not row:
            raise ScreenError(f"{label} has an empty or invalid row")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ScreenError(f"{label} is not rectangular")
        if any(type(cell) is not int or not 0 <= cell <= 9 for cell in row):
            raise ScreenError(f"{label} contains a non-ARC cell")


def _validate_panel(panel: Any) -> tuple[list[str], int]:
    if not isinstance(panel, dict) or not panel:
        raise ScreenError("panel must be a nonempty task mapping")
    task_ids = list(panel.keys())
    query_count = 0
    for task_id in task_ids:
        task = panel[task_id]
        if not isinstance(task, dict):
            raise ScreenError(f"task {task_id} is not an object")
        train = task.get("train")
        test = task.get("test")
        if not isinstance(train, list) or not train:
            raise ScreenError(f"task {task_id} has no training pairs")
        if not isinstance(test, list) or not test:
            raise ScreenError(f"task {task_id} has no query inputs")
        for pair_index, pair in enumerate(train):
            if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
                raise ScreenError(f"task {task_id} train pair {pair_index} is not input/output-only")
            _validate_grid(pair["input"], f"{task_id} train {pair_index} input")
            _validate_grid(pair["output"], f"{task_id} train {pair_index} output")
        for query_index, query in enumerate(test):
            if not isinstance(query, dict) or set(query) != {"input"}:
                raise ScreenError(f"task {task_id} query {query_index} contains non-input fields")
            _validate_grid(query["input"], f"{task_id} query {query_index} input")
        query_count += len(test)
    return task_ids, query_count


def visible_prompt(
    task: Mapping[str, Any],
    *,
    task_budget_seconds: float,
    model: str,
    hardware: str,
    concurrency_reference: int,
    max_candidates_per_query: int,
) -> str:
    """Build the label-safe screen prompt from visible fields only."""
    lines = [
        "You are performing a label-safe ARC-AGI-2 difficulty screen.",
        f"Estimate whether a separate full run could produce a correct executable "
        f"solver within the explicit per-task effort budget of {task_budget_seconds:.6f} seconds.",
        f"The reference run uses the same served model {model!r} on {hardware} "
        f"with {concurrency_reference} concurrent task slots (c{concurrency_reference}).",
        "That full run would be allowed to use a Python REPL and verify candidate "
        "programs against the visible training pairs only.",
        "This screen itself must not execute code, call tools, write solver code, "
        "or generate answer grids. Do not infer or invent hidden query outputs.",
        f"The full run may submit at most {max_candidates_per_query} candidate answers "
        "for each query. Count a query as solved when one of those candidates is "
        "exact. The solve_probability is the expected fraction of this task's "
        "query items solved this way within budget; it is not the chance of solving "
        "at least one query.",
        "Return exactly one JSON object with exactly these keys: "
        "solve_probability, expected_seconds, rule_hypothesis, uncertainty.",
        "expected_seconds is the estimated full-run time conditional on attempting "
        "the task successfully, and must be within the stated budget.",
        "",
        "VISIBLE TRAINING PAIRS:",
    ]
    for index, pair in enumerate(task["train"], start=1):
        lines.append(f"Training pair {index} input:")
        lines.append(json.dumps(pair["input"], separators=(",", ":")))
        lines.append(f"Training pair {index} output:")
        lines.append(json.dumps(pair["output"], separators=(",", ":")))
    lines.append("")
    lines.append("VISIBLE QUERY INPUTS (their outputs are withheld):")
    for index, query in enumerate(task["test"], start=1):
        lines.append(f"Query input {index}:")
        lines.append(json.dumps(query["input"], separators=(",", ":")))
    lines.extend(
        [
            "",
            "Give a brief rule hypothesis and state the main ambiguity or uncertainty. "
            "Do not include markdown fences or any additional JSON fields.",
        ]
    )
    return "\n".join(lines)


def _validate_base_url(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScreenError("base_url is required; no live endpoint is assumed")
    value = value.rstrip("/")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ScreenError(f"base_url must be an http(s) URL: {value!r}")
    if parsed.username or parsed.password:
        raise ScreenError("base_url may not contain credentials")
    if parsed.path not in ("", "/v1") or parsed.query or parsed.fragment:
        raise ScreenError("base_url may contain only an origin or an optional /v1 path")
    # Canonicalize both caller forms to one origin; _request appends the
    # OpenAI-compatible /v1/chat/completions path exactly once.
    return f"{parsed.scheme}://{parsed.netloc}"


def _validate_config(config: Mapping[str, Any], config_path: Path) -> tuple[Path, dict[str, Any], list[str]]:
    if config.get("schema") != SCHEMA:
        raise ScreenError("unsupported screen config schema")
    if config.get("shadow_only") is not True:
        raise ScreenError("screen config must declare shadow_only=true")
    if config.get("query_outputs_read") is not False or config.get("solver_code_executed") is not False:
        raise ScreenError("screen config violates label-safe isolation")
    output_root = _require_artifact_path(Path(str(config.get("output_root") or config_path.parent)), "output_root")
    if output_root != config_path.parent.resolve():
        raise ScreenError("config output_root must match its containing artifact root")
    panel_rel = Path(str(config.get("panel_artifact") or ""))
    if panel_rel.is_absolute() or ".." in panel_rel.parts:
        raise ScreenError("panel_artifact must be a relative path inside output_root")
    artifact_panel = _regular_file((output_root / panel_rel).resolve(), "panel artifact")
    if not artifact_panel.is_relative_to(output_root):
        raise ScreenError("panel_artifact escapes output_root")
    expected_panel_sha = str(config.get("panel_sha256") or "")
    observed_panel_sha = sha256_file(artifact_panel)
    if not expected_panel_sha or observed_panel_sha != expected_panel_sha:
        raise ScreenError(f"panel SHA-256 mismatch: {observed_panel_sha} != {expected_panel_sha}")
    panel = _read_json(artifact_panel, "panel artifact")
    task_ids, query_count = _validate_panel(panel)
    configured_ids = config.get("task_ids")
    if configured_ids != task_ids:
        raise ScreenError("config task_ids do not match panel order")
    if int(config.get("task_count") or -1) != len(task_ids):
        raise ScreenError("config task_count does not match panel")
    if int(config.get("query_count") or -1) != query_count:
        raise ScreenError("config query_count does not match panel")
    if not isinstance(config.get("model"), str) or not config["model"].strip():
        raise ScreenError("model is required")
    _validate_base_url(config.get("base_url"))
    if type(config.get("seed")) is not int:
        raise ScreenError("seed must be an integer")
    budget = config.get("task_budget_seconds")
    if not _finite_number(budget) or float(budget) <= 0:
        raise ScreenError("task_budget_seconds must be positive")
    global_budget = config.get("global_budget_seconds")
    if global_budget is not None and (not _finite_number(global_budget) or float(global_budget) <= 0):
        raise ScreenError("global_budget_seconds must be positive when supplied")
    concurrency = config.get("concurrency")
    if type(concurrency) is not int or not 1 <= concurrency <= 256:
        raise ScreenError("concurrency must be in [1,256]")
    concurrency_reference = config.get("concurrency_reference")
    if type(concurrency_reference) is not int or not 1 <= concurrency_reference <= 256:
        raise ScreenError("concurrency_reference must be in [1,256]")
    if not isinstance(config.get("hardware"), str) or not config["hardware"].strip():
        raise ScreenError("hardware reference is required")
    if config.get("max_candidates_per_query") != 2:
        raise ScreenError("screen contract requires at most two candidates per query")
    for name, low, high in (
        ("temperature", 0.0, 2.0),
        ("top_p", 0.0, 1.0),
        ("request_timeout_seconds", 0.1, float(budget)),
    ):
        value = config.get(name)
        if not _finite_number(value) or not low <= float(value) <= high:
            raise ScreenError(f"{name} is outside its allowed range")
    max_tokens = config.get("max_tokens")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 32768:
        raise ScreenError("max_tokens is outside its allowed range")
    if type(config.get("enable_thinking")) is not bool:
        raise ScreenError("enable_thinking must be boolean")
    if config.get("response_format") != {"type": "json_object"}:
        raise ScreenError("screen response_format must be JSON object mode")
    semantics = config.get("target_semantics")
    if semantics != TARGET_SEMANTICS:
        raise ScreenError("unexpected solve_probability semantics")
    api_key_env = config.get("api_key_env")
    if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.isidentifier()):
        raise ScreenError("api_key_env must be an environment variable name")
    return output_root, panel, task_ids


def prepare_config(
    *,
    panel_path: Path,
    panel_sha256: str,
    output_root: Path,
    model: str,
    base_url: str,
    seed: int,
    task_budget_seconds: float,
    concurrency: int = 15,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    request_timeout_seconds: float | None = None,
    global_budget_seconds: float | None = None,
    api_key_env: str | None = None,
    enable_thinking: bool = True,
) -> Path:
    panel_path = _regular_file(panel_path, "panel")
    if panel_path.resolve() != EXPECTED_PANEL.resolve():
        raise ScreenError(f"panel must be the fixed development panel: {EXPECTED_PANEL}")
    output_root = _require_artifact_path(output_root, "output_root")
    if output_root.exists():
        raise ScreenError(f"refusing to overwrite existing artifact root: {output_root}")
    observed = sha256_file(panel_path)
    if observed != panel_sha256:
        raise ScreenError(f"panel SHA-256 mismatch: {observed} != {panel_sha256}")
    panel = _read_json(panel_path, "panel")
    task_ids, query_count = _validate_panel(panel)
    if request_timeout_seconds is None:
        request_timeout_seconds = float(task_budget_seconds)
    base_url = _validate_base_url(base_url)
    output_root.mkdir(parents=True)
    artifact_panel = output_root / "panel" / "challenges.json"
    artifact_panel.parent.mkdir(parents=True)
    shutil.copyfile(panel_path, artifact_panel)
    config = {
        "schema": SCHEMA,
        "status": "prepared",
        "shadow_only": True,
        "solver_code_executed": False,
        "query_outputs_read": False,
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": query_count,
        "panel_source": str(panel_path.resolve()),
        "panel_artifact": "panel/challenges.json",
        "panel_sha256": observed,
        "model": model,
        "base_url": base_url,
        "hardware": "GH200",
        "seed": seed,
        "concurrency": concurrency,
        "concurrency_reference": concurrency,
        "max_candidates_per_query": 2,
        "task_budget_seconds": float(task_budget_seconds),
        "global_budget_seconds": None if global_budget_seconds is None else float(global_budget_seconds),
        "max_tokens": max_tokens,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "enable_thinking": bool(enable_thinking),
        "request_timeout_seconds": float(request_timeout_seconds),
        "api_key_env": api_key_env,
        "response_format": {"type": "json_object"},
        "target_semantics": TARGET_SEMANTICS,
        "screen_prompt_contract": (
            "visible training input/output pairs plus query inputs; no query outputs; "
            "full-run may use training-only Python REPL and verification, but this "
            "screen call executes neither"
        ),
        "sorting_or_routing": False,
        "created_unix": time.time(),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
    }
    config_path = output_root / "CONFIG.json"
    _atomic_json(config_path, config)
    _atomic_json(output_root / "PREPARED.json", {
        "schema": "arc2-shadow-screen-prepared-v1",
        "status": "prepared",
        "config_sha256": sha256_file(config_path),
        "panel_sha256": observed,
        "task_count": len(task_ids),
        "query_count": query_count,
        "remote_action": False,
        "gpu_action": False,
    })
    return config_path


def _lower_bound(value: Any, text: str) -> tuple[int, str]:
    if type(value) is int and value >= 0:
        return value, "api_usage"
    return (1 if text else 0), "conservative_nonempty_text"


def _extract_content(payload: Mapping[str, Any]) -> tuple[str, str | None]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
        raise ScreenError("response choices must contain exactly one item")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise ScreenError("response choice has no message")
    content = message.get("content")
    if isinstance(content, str):
        return content, finish_reason if isinstance(finish_reason, str) else None
    if isinstance(content, list):
        parts = [part.get("text") for part in content if isinstance(part, Mapping) and isinstance(part.get("text"), str)]
        if parts and len(parts) == len(content):
            return "".join(parts), finish_reason if isinstance(finish_reason, str) else None
    raise ScreenError("response message content is not text")


def _parse_estimate(content: str, budget: float) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ScreenError(f"response content is not JSON: {exc}") from exc
    if not isinstance(value, dict) or set(value) != ESTIMATE_KEYS:
        raise ScreenError("estimate is not the closed four-field JSON schema")
    probability = value["solve_probability"]
    seconds = value["expected_seconds"]
    if not _finite_number(probability) or not 0.0 <= float(probability) <= 1.0:
        raise ScreenError("solve_probability is outside [0,1]")
    if not _finite_number(seconds) or not 0.0 < float(seconds) <= float(budget):
        raise ScreenError("expected_seconds is outside the task budget")
    for key in ("rule_hypothesis", "uncertainty"):
        if not isinstance(value[key], str) or not value[key].strip() or len(value[key]) > 1000:
            raise ScreenError(f"{key} must be a brief nonempty string")
    return {
        "solve_probability": float(probability),
        "expected_seconds": float(seconds),
        "rule_hypothesis": value["rule_hypothesis"],
        "uncertainty": value["uncertainty"],
    }


def _request(
    *,
    base_url: str,
    body: Mapping[str, Any],
    timeout: float,
    api_key_env: str | None,
) -> tuple[int | None, str, Any, str | None]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key_env:
        secret = os.environ.get(api_key_env)
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
    request = Request(
        _validate_base_url(base_url) + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=max(0.1, timeout)) as response:
            raw = response.read()
            status = response.getcode()
    except HTTPError as exc:
        raw = exc.read()
        return exc.code, raw.decode("utf-8", errors="replace"), None, f"http_{exc.code}"
    except (URLError, TimeoutError, OSError) as exc:
        return None, "", None, f"{type(exc).__name__}: {exc}"
    text = raw.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return status, text, None, "invalid_json_response"
    return status, text, payload, None


def _usage_receipt(usage: Any, prompt: str, content: str) -> dict[str, Any]:
    usage = usage if isinstance(usage, Mapping) else {}
    prompt_lb, prompt_basis = _lower_bound(usage.get("prompt_tokens"), prompt)
    completion_lb, completion_basis = _lower_bound(usage.get("completion_tokens"), content)
    total_value = usage.get("total_tokens")
    if type(total_value) is int and total_value >= 0:
        total_lb, total_basis = max(total_value, prompt_lb + completion_lb), "api_usage"
    else:
        total_lb, total_basis = prompt_lb + completion_lb, "sum_of_component_lower_bounds"
    return {
        "api_usage": dict(usage),
        "prompt_tokens_lower_bound": prompt_lb,
        "completion_tokens_lower_bound": completion_lb,
        "total_tokens_lower_bound": total_lb,
        "lower_bound_basis": {
            "prompt": prompt_basis,
            "completion": completion_basis,
            "total": total_basis,
        },
    }


def _task_receipt(
    *,
    root: Path,
    task_id: str,
    task: Mapping[str, Any],
    config: Mapping[str, Any],
    started_unix: float,
    global_deadline: float | None,
) -> dict[str, Any]:
    task_started = time.time()
    prompt = visible_prompt(
        task,
        task_budget_seconds=float(config["task_budget_seconds"]),
        model=str(config["model"]),
        hardware=str(config["hardware"]),
        concurrency_reference=int(config["concurrency_reference"]),
        max_candidates_per_query=int(config["max_candidates_per_query"]),
    )
    body = {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "seed": config["seed"],
        "max_tokens": config["max_tokens"],
        "response_format": config["response_format"],
        "chat_template_kwargs": {"enable_thinking": config["enable_thinking"]},
    }
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "task_id": task_id,
        "status": "abstain",
        "started_unix": task_started,
        "request_seed": config["seed"],
        "model": config["model"],
        "base_url": config["base_url"],
        "hardware": config["hardware"],
        "concurrency_reference": config["concurrency_reference"],
        "max_candidates_per_query": config["max_candidates_per_query"],
        "sampling": {
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "max_tokens": config["max_tokens"],
            "enable_thinking": config["enable_thinking"],
            "response_format": config["response_format"],
        },
        "task_budget_seconds": config["task_budget_seconds"],
        "target_semantics": TARGET_SEMANTICS,
        "prompt": prompt,
        "request_body": body,
        "http_status": None,
        "finish_reason": None,
        "response_text": "",
        "response_payload": None,
        "estimate": None,
        "error": None,
    }
    if global_deadline is not None and time.time() >= global_deadline:
        receipt["error"] = "global_budget_exhausted_before_request"
        receipt["finished_unix"] = time.time()
        receipt["seconds"] = receipt["finished_unix"] - task_started
        receipt.update(_usage_receipt({}, prompt, ""))
        _atomic_json(root / "tasks" / task_id / "RECEIPT.json", receipt)
        return receipt

    remaining = float(config["task_budget_seconds"])
    if global_deadline is not None:
        remaining = min(remaining, max(0.1, global_deadline - time.time()))
    status, response_text, payload, transport_error = _request(
        base_url=config["base_url"],
        body=body,
        timeout=min(float(config["request_timeout_seconds"]), remaining),
        api_key_env=config.get("api_key_env"),
    )
    receipt["http_status"] = status
    receipt["response_text"] = response_text
    receipt["response_payload"] = payload
    content = ""
    if isinstance(payload, Mapping):
        try:
            content, finish_reason = _extract_content(payload)
            receipt["finish_reason"] = finish_reason
        except ScreenError as exc:
            transport_error = str(exc)
        receipt.update(_usage_receipt(payload.get("usage"), prompt, content))
    else:
        receipt.update(_usage_receipt({}, prompt, content))
    if transport_error:
        receipt["error"] = transport_error
    elif receipt["finish_reason"] not in ACCEPTED_FINISH_REASONS:
        receipt["error"] = f"abstain_finish_reason:{receipt['finish_reason']!r}"
    else:
        try:
            receipt["estimate"] = _parse_estimate(content, float(config["task_budget_seconds"]))
            receipt["status"] = "complete"
        except ScreenError as exc:
            receipt["error"] = str(exc)
    receipt["finished_unix"] = time.time()
    receipt["seconds"] = receipt["finished_unix"] - task_started
    _atomic_json(root / "tasks" / task_id / "RECEIPT.json", receipt)
    return receipt


def run_config(config_path: Path) -> dict[str, Any]:
    config_path = _regular_file(config_path, "screen config")
    config = _read_json(config_path, "screen config")
    root, panel, task_ids = _validate_config(config, config_path)
    status_path = root / "RUN_STATUS.json"
    if status_path.exists():
        raise ScreenError(f"refusing to overwrite existing run status: {status_path}")
    started = time.time()
    global_budget = config.get("global_budget_seconds")
    global_deadline = None if global_budget is None else started + float(global_budget)
    _atomic_text(root / "GLOBAL_STARTED_UNIX", f"{started:.6f}\n")
    _atomic_json(status_path, {
        "schema": "arc2-shadow-screen-run-status-v1",
        "status": "running",
        "started_unix": started,
        "task_count": len(task_ids),
        "concurrency": config["concurrency"],
    })
    receipts: dict[str, dict[str, Any]] = {}
    tasks = list(panel.items())
    try:
        with ThreadPoolExecutor(max_workers=min(config["concurrency"], len(tasks))) as pool:
            futures = {
                pool.submit(
                    _task_receipt,
                    root=root,
                    task_id=task_id,
                    task=task,
                    config=config,
                    started_unix=started,
                    global_deadline=global_deadline,
                ): task_id
                for task_id, task in tasks
            }
            for future in as_completed(futures):
                task_id = futures[future]
                try:
                    receipts[task_id] = future.result()
                except Exception as exc:
                    # A worker-level failure is still an explicit abstention,
                    # never a missing/filtered task.
                    now = time.time()
                    receipts[task_id] = {
                        "schema": RECEIPT_SCHEMA,
                        "task_id": task_id,
                        "status": "abstain",
                        "started_unix": now,
                        "finished_unix": now,
                        "seconds": 0.0,
                        "request_seed": config["seed"],
                        "model": config["model"],
                        "base_url": config["base_url"],
                        "target_semantics": TARGET_SEMANTICS,
                        "estimate": None,
                        "error": f"worker_{type(exc).__name__}: {exc}",
                        "prompt": None,
                        "response_payload": None,
                        "response_text": "",
                        "finish_reason": None,
                        "http_status": None,
                        "prompt_tokens_lower_bound": 0,
                        "completion_tokens_lower_bound": 0,
                        "total_tokens_lower_bound": 0,
                    }
                    _atomic_json(root / "tasks" / task_id / "RECEIPT.json", receipts[task_id])
    finally:
        finished = time.time()
        # If the caller interrupts the executor, every panel item still gets
        # an explicit abstention receipt rather than disappearing from the
        # denominator or being silently filtered.
        for task_id in task_ids:
            if task_id in receipts:
                continue
            interrupted = {
                "schema": RECEIPT_SCHEMA,
                "task_id": task_id,
                "status": "abstain",
                "started_unix": finished,
                "finished_unix": finished,
                "seconds": 0.0,
                "request_seed": config["seed"],
                "model": config["model"],
                "base_url": config["base_url"],
                "target_semantics": TARGET_SEMANTICS,
                "estimate": None,
                "error": "run_interrupted_before_task_receipt",
                "prompt": None,
                "response_payload": None,
                "response_text": "",
                "finish_reason": None,
                "http_status": None,
                "prompt_tokens_lower_bound": 0,
                "completion_tokens_lower_bound": 0,
                "total_tokens_lower_bound": 0,
            }
            receipts[task_id] = interrupted
            _atomic_json(root / "tasks" / task_id / "RECEIPT.json", interrupted)
        ordered = [receipts[task_id] for task_id in task_ids]
        summary = {
            "schema": SUMMARY_SCHEMA,
            "status": "complete",
            "started_unix": started,
            "finished_unix": finished,
            "seconds": finished - started,
            "config_sha256": sha256_file(config_path),
            "panel_sha256": config["panel_sha256"],
            "model": config["model"],
            "base_url": config["base_url"],
            "seed": config["seed"],
            "concurrency": config["concurrency"],
            "task_budget_seconds": config["task_budget_seconds"],
            "target_semantics": TARGET_SEMANTICS,
            "task_order": task_ids,
            "results": [
                {
                    "task_id": receipt["task_id"],
                    "status": receipt["status"],
                    "estimate": receipt.get("estimate"),
                    "error": receipt.get("error"),
                    "seconds": receipt.get("seconds"),
                    "finish_reason": receipt.get("finish_reason"),
                }
                for receipt in ordered
            ],
            "complete_count": sum(r["status"] == "complete" for r in ordered),
            "abstain_count": sum(r["status"] == "abstain" for r in ordered),
            "full_token_lower_bounds": {
                "prompt_tokens": sum(int(r.get("prompt_tokens_lower_bound", 0)) for r in ordered),
                "completion_tokens": sum(int(r.get("completion_tokens_lower_bound", 0)) for r in ordered),
                "total_tokens": sum(int(r.get("total_tokens_lower_bound", 0)) for r in ordered),
            },
            "shadow_only": True,
            "query_outputs_read": False,
            "solver_code_executed": False,
            "sorting_or_routing": False,
        }
        _atomic_json(root / "SUMMARY.json", summary)
        _atomic_text(root / "GLOBAL_ENDED_UNIX", f"{finished:.6f}\n")
        _atomic_json(status_path, {
            "schema": "arc2-shadow-screen-run-status-v1",
            "status": "complete",
            "started_unix": started,
            "finished_unix": finished,
            "task_count": len(task_ids),
            "complete_count": summary["complete_count"],
            "abstain_count": summary["abstain_count"],
            "full_token_lower_bounds": summary["full_token_lower_bounds"],
        })
    return summary


def _config_from_args(args: argparse.Namespace) -> Path:
    panel = Path(args.panel).expanduser()
    panel_sha256 = args.panel_sha256
    output_root = Path(args.output_root).expanduser()
    return prepare_config(
        panel_path=panel,
        panel_sha256=panel_sha256,
        output_root=output_root,
        model=args.model,
        base_url=args.base_url,
        seed=args.seed,
        task_budget_seconds=args.budget_seconds,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        request_timeout_seconds=args.request_timeout_seconds,
        global_budget_seconds=args.global_budget_seconds,
        api_key_env=args.api_key_env,
        enable_thinking=not args.disable_thinking,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="freeze a panel/config without contacting a model")
    prepare.add_argument("--panel", required=True)
    prepare.add_argument("--panel-sha256", required=True)
    prepare.add_argument("--output-root", required=True)
    prepare.add_argument("--model", required=True)
    prepare.add_argument("--base-url", required=True)
    prepare.add_argument("--seed", required=True, type=int)
    prepare.add_argument("--budget-seconds", required=True, type=float)
    prepare.add_argument("--global-budget-seconds", type=float)
    prepare.add_argument("--concurrency", type=int, default=15)
    prepare.add_argument("--max-tokens", type=int, default=1024)
    prepare.add_argument("--temperature", type=float, default=0.0)
    prepare.add_argument("--top-p", type=float, default=1.0)
    prepare.add_argument("--request-timeout-seconds", type=float)
    prepare.add_argument("--api-key-env")
    prepare.add_argument("--disable-thinking", action="store_true")
    dry = sub.add_parser("dry-run", help="validate a frozen config without contacting a model")
    dry.add_argument("--config", required=True)
    run = sub.add_parser("run", help="explicitly execute screening requests")
    run.add_argument("--config", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        config_path = _config_from_args(args)
        print(json.dumps({
            "status": "prepared",
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
        }, sort_keys=True))
        return 0
    config_path = Path(args.config).expanduser()
    config = _read_json(config_path, "screen config")
    root, panel, task_ids = _validate_config(config, config_path)
    if args.command == "dry-run":
        print(json.dumps({
            "status": "dry_run_valid",
            "config": str(config_path.resolve()),
            "config_sha256": sha256_file(config_path),
            "panel_sha256": config["panel_sha256"],
            "task_ids": task_ids,
            "task_count": len(task_ids),
            "query_count": config["query_count"],
            "model": config["model"],
            "base_url": config["base_url"],
            "concurrency": config["concurrency"],
            "task_budget_seconds": config["task_budget_seconds"],
            "shadow_only": True,
        }, sort_keys=True))
        return 0
    summary = run_config(config_path)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
