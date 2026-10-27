#!/usr/bin/env python3
"""Build and statically check a self-contained ARC-2 chain notebook, without a GPU.

The frozen 10-09 second-guess notebook supplies every solver source. Slot 2 now
defaults to NVARC first; --slot2 follow_up_first reproduces the historical base.
--streams 16 --tier 32 --nvarc-seconds-per-key 180 --slot2 nvarc_first reproduces
the 10-11 nvslot2 candidate. Every build checks syntax, file hashes and primary settings.
--dry-run prints the same check and SETTINGS diff without writing a notebook.
--no-nvarc builds a direct-only notebook with an early complete zero-grid fallback.
--task-order prompt_tokens orders whole task chains by the sum of their fresh
prompt token counts; --direct-max-tokens changes only the hidden first-turn cap.
--attention flashinfer pins main and MTP attention to the C10b winning backend;
the default preserves every historical notebook's attention behavior.
--llm flashnext-sglang builds C25 with the byte-identical 38.61 NVARC phase,
isolated stock SGLang, inline prune12, and restartable direct answer chains.
--llm fp8-lora uses the official FP8 mirror and an offline LoRA adapter;
--no-nvarc --speed-canary builds a visible-only 60-minute n16 speed probe.
"""

from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import asdict, dataclass
import difflib
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys

import notebook_27b_only as direct_only


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-v030-20261009.ipynb"
BASE_SHA256 = "eace403ec843d4a448c8d40931de5c4897472da38a23429e383b5dc9a9da04fb"
DEFAULT_OUTPUT = ROOT / "notebooks/arc2026-direct-built.ipynb"
# --fnx-plugins: the arc2_fnx_plugins wheel the q27 speed study served the 27B with (jobs/q27_speed/_bundle, 10-25)
FNX_PLUGINS_DATASET = "jcole75/arc2026-fnx-plugins-27b"
FNX_PLUGINS_WHEEL = "arc2_fnx_plugins-0.1.0-py3-none-any.whl"
FNX_PLUGINS_SHA256 = "b6d0b01590965158bdc3014b3437f7ff76c96efed6fb51d4100078deb5aa73b8"
VERIFY_ALT_PROMPT = (
    "Check your answer. Apply the transformation you used to each training input, one example at a time, "
    "and compare your result with the given training output cell by cell. If any example does not match, "
    "your rule is wrong: find the rule that reproduces every training pair, apply it to the test input, "
    "and give the corrected output grid. If every example matches, give instead the output grid of your "
    "best alternative interpretation, which must differ from your first answer. End with only the grid."
)
PRELOAD_SOURCE = '''def preload_weight_files(model_root, phase_deadline):
    """Read the validated weight shards into the OS page cache before vLLM starts."""
    started = now()
    total_bytes = completed_files = 0
    names = sorted(STATE["model"]["weights"])
    buffer = bytearray(8 * 1024 * 1024)
    try:
        for name in names:
            with (model_root / name).open("rb") as handle:
                while True:
                    if now() >= phase_deadline or remaining() <= ARCHIVE_RESERVE + 30:
                        raise TimeoutError("weight preload exhausted the server startup budget")
                    count = handle.readinto(buffer)
                    if not count:
                        break
                    total_bytes += count
            completed_files += 1
    finally:
        STATE["weight_preload"] = {
            "bytes": total_bytes, "completed_files": completed_files,
            "total_files": len(names), "seconds": now() - started,
            "complete": completed_files == len(names),
        }
        write_json("WEIGHT_PRELOAD.json", STATE["weight_preload"])


'''


@dataclass(frozen=True)
class Options:
    streams: int = 32
    tier: float = 0
    fp8_kv: bool = False
    follow_up: str = "second_guess"
    nvarc_seconds_per_key: int = 1200
    nvarc_train_permute: int = 4  # TRAIN_AUG_PERMUTE_N: 8 geometry variants x N color permutations per task
    nvarc_inference_permute: int = 1  # INFERENCE_AUG_PERMUTE_N: prompts per test item = 8 x N
    nvarc_rescore_permute: int = 1  # RESCORE_AUG_PERMUTE_N: rescoring prompts per candidate = 8 x N
    nvarc_dfs_timeout: float = 540.0  # DFS_HARD_TIMEOUT_SECONDS: per-group inference hard cap
    preload_weights: bool = False
    batched_tokens: int = 8192
    slot2: str = "nvarc_first"
    no_nvarc: bool = False
    task_order: str = "smallest"
    direct_max_tokens: int | None = None
    attention: str = "triton"
    llm: str = "27b"
    llm_streams: int = 4
    max_context: int = 139264
    sglang_batched_tokens: int = 2048
    kv_dtype: str = "fp8_e4m3"
    prune_mask: str | None = None
    prune_mask_sha256: str | None = None
    adapter_dataset: str = "jcole75/arc2-c1f-r16-adapter"
    adapter_rank: int = 16
    speed_canary: bool = False
    validation_eval120: bool = False
    visible_skip: bool = False
    admission_kv_high: float | None = None
    admission_floor: int = 16
    admission_cooldown: float = 90.0
    followup_gate: bool = False
    validation_time_scale: float = 0.5
    fnx_kv_cache: str = "auto"            # flashnext-vllm: vLLM --kv-cache-dtype (auto = bf16 KV, the accurate choice 10-21)
    fnx_moe_backend: str = "humming"      # flashnext-vllm: --moe-backend (humming ~2x Marlin on W4A16 experts)
    fnx_dense_bits: str = "INT8"          # flashnext-vllm: dense requant of the overlay (label only; INT4 dense is accuracy-broken)
    fnx_ssm_state: str = "float32"        # flashnext-vllm: --mamba-ssm-cache-dtype (float32 in every accurate 10-21 panel arm)
    fnx_timed_visible_seconds: int = 0    # flashnext-vllm: >0 builds a TEST notebook: full public evaluation set in visible mode, capped at N s
    fnx_timed_nvarc_seconds: int = 5400   # flashnext-vllm timed TEST: NVARC primary-pass budget inside the window
    fnx_timed_task_limit: int = 0         # flashnext-vllm timed TEST: 0 = all public evaluation tasks, else the first N (sorted ids)
    tail_pass: bool = False               # flashnext-vllm: spend leftover clock on capped outputs and empty second slots
    tail_resume: bool = False             # flashnext-vllm: the first tail try of a capped output resumes its reasoning
    tail_branch: int = 0                  # flashnext-vllm: tail tries of answered outputs branch, dropping this many reasoning tokens
    fnx_overlay_dataset: str | None = None  # flashnext-vllm: overlay dataset (default jcole75/arc2fnx-k384jack-overlay)
    thinking_budget: int | None = None    # 27B: vLLM thinking_token_budget per request (soft commit nudge at 80%, hard cut at 100%)
    no_follow_up: bool = False            # 27B: no second-guess/follow-up turn (one pass per output)
    mtp_tokens: int = 2                   # 27B: MTP draft tokens; 0 = no speculative decoding (q27 depth window: faster at 64+ lanes)
    kv_cache_27b: str = "auto"            # 27B: --kv-cache-dtype (auto = the checkpoint's FP8; int4_per_token_head = ~2x the tokens)
    kv_cache_gib: float | None = None     # 27B: --kv-cache-memory-bytes per GPU in GiB (None keeps the frozen 11 GiB)
    fnx_plugins: bool = False             # 27B: install arc2_fnx_plugins (top-20 logits gather, INT4 KV hadacore padding, preemption log)

    def validate(self) -> None:
        if self.llm not in {"27b", "flashnext-sglang", "flashnext-vllm", "fp8-lora"}:
            raise ValueError("llm must be 27b, fp8-lora, flashnext-sglang or flashnext-vllm")
        if self.llm == "fp8-lora":
            import notebook_fp8_lora
            notebook_fp8_lora.validate_options(self)
        elif self.speed_canary or self.adapter_dataset != "jcole75/arc2-c1f-r16-adapter" or self.adapter_rank != 16:
            raise ValueError("adapter options and --speed-canary require --llm fp8-lora")
        if self.llm == "flashnext-sglang":
            if (self.no_nvarc or self.nvarc_seconds_per_key != 1200 or self.slot2 != "nvarc_first"
                    or self.follow_up != "second_guess" or self.task_order != "smallest"
                    or self.streams != 32 or self.tier or self.fp8_kv or self.preload_weights
                    or self.attention != "triton" or self.batched_tokens != 8192
                    or self.direct_max_tokens not in (None, 102400)):
                raise ValueError("Flash-Next keeps frozen NVARC/direct policy; use --llm-streams, --max-context, --sglang-batched-tokens and --kv-dtype for serving")
            if bool(self.prune_mask) != bool(self.prune_mask_sha256):
                raise ValueError("replacement --prune-mask requires an explicit --prune-mask-sha256")
        if self.llm == "flashnext-vllm":
            if (self.no_nvarc or self.nvarc_seconds_per_key != 1200 or self.slot2 != "nvarc_first"
                    or self.follow_up != "second_guess" or self.task_order != "smallest"
                    or self.streams != 32 or self.tier or self.fp8_kv or self.preload_weights
                    or self.attention != "triton" or self.batched_tokens != 8192 or self.prune_mask):
                raise ValueError("Flash-Next (vLLM) keeps frozen NVARC/direct policy; use --llm-streams, --max-context, "
                                 "--sglang-batched-tokens, --kv-dtype bf16|fp8 (indexer cache) and --direct-max-tokens")
            if self.kv_dtype not in ("bf16", "fp8"):
                raise ValueError("--kv-dtype for flashnext-vllm is the indexer cache dtype: bf16 or fp8")
            if self.fnx_kv_cache not in ("auto", "fp8_e4m3", "int4_per_token_head") or self.fnx_moe_backend not in ("marlin", "humming"):
                raise ValueError("--fnx-kv-cache auto|fp8_e4m3|int4_per_token_head, --fnx-moe-backend marlin|humming")
            if self.fnx_ssm_state not in ("float32", "bfloat16"):
                raise ValueError("--fnx-ssm-state must be float32 or bfloat16")
            if self.fnx_timed_visible_seconds and (self.fnx_timed_visible_seconds < 3600 or self.visible_skip):
                raise ValueError("--fnx-timed-visible-seconds needs >= 3600 and no --visible-skip")
        if not self.validation_eval120 and self.validation_time_scale != 0.5:
            raise ValueError("--validation-time-scale requires --validation-eval120")
        if self.admission_kv_high is not None and not (0.5 <= self.admission_kv_high < 1.0
                and 1 <= self.admission_floor <= self.streams and self.admission_cooldown >= 0):
            raise ValueError("admission needs 0.5 <= kv-high < 1, 1 <= floor <= streams, cooldown >= 0")
        if self.followup_gate and (self.llm == "flashnext-sglang" or self.no_nvarc or self.slot2 != "nvarc_first"
                                   or self.follow_up != "second_guess"):
            raise ValueError("--followup-gate needs the 27B with NVARC, slot2 nvarc_first and the second_guess follow-up")
        if self.visible_skip and self.validation_eval120:
            raise ValueError("--visible-skip is for submission notebooks, not --validation-eval120")
        if type(self.no_nvarc) is not bool:
            raise ValueError("no_nvarc must be a boolean")
        if self.thinking_budget is not None and not (8192 <= self.thinking_budget <= 131072):
            raise ValueError("--thinking-budget must be between 8192 and 131072 tokens")
        if (self.thinking_budget is not None or self.no_follow_up) and self.llm != "27b":
            raise ValueError("--thinking-budget / --no-follow-up are 27B client options")
        if (self.mtp_tokens != 2 or self.kv_cache_27b != "auto" or self.kv_cache_gib is not None
                or self.fnx_plugins) and self.llm != "27b":
            raise ValueError("--mtp-tokens / --kv-cache-27b / --kv-cache-gib / --fnx-plugins are 27B serving options")
        if type(self.mtp_tokens) is not int or not 0 <= self.mtp_tokens <= 3:
            raise ValueError("--mtp-tokens must be 0..3")
        if self.kv_cache_27b not in ("auto", "int4_per_token_head"):
            raise ValueError("--kv-cache-27b must be auto or int4_per_token_head")
        if self.kv_cache_27b != "auto" and (self.fp8_kv or self.attention != "triton"):
            raise ValueError("--kv-cache-27b int4 replaces --fp8-kv and runs with the default (auto) attention")
        if self.kv_cache_gib is not None and not (8 <= self.kv_cache_gib <= 16):
            raise ValueError("--kv-cache-gib must be between 8 and 16 GiB per GPU")
        if self.mtp_tokens == 0 and (self.fp8_kv or self.attention == "flashinfer"):
            raise ValueError("--mtp-tokens 0 is not combined with the MTP attention pins")
        for name in ("streams", "nvarc_seconds_per_key", "batched_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.tier, (int, float)) or not math.isfinite(self.tier) or self.tier < 0:
            raise ValueError("tier must be finite and nonnegative (0 disables host KV offload)")
        if self.follow_up not in {"second_guess", "verify_alt", "low"}:
            raise ValueError("follow_up must be second_guess, verify_alt or low")
        if self.slot2 not in {"follow_up_first", "nvarc_first"}:
            raise ValueError("slot2 must be follow_up_first or nvarc_first")
        if self.task_order not in {"smallest", "prompt_tokens"}:
            raise ValueError("task_order must be smallest or prompt_tokens")
        if self.attention not in {"triton", "flashinfer"}:
            raise ValueError("attention must be triton or flashinfer")
        if self.task_order != "smallest" and not self.no_nvarc:
            raise ValueError("prompt_tokens ordering is validated only with --no-nvarc")
        if self.direct_max_tokens is not None and (type(self.direct_max_tokens) is not int
                or not 49152 <= self.direct_max_tokens <= 245760):
            raise ValueError("direct_max_tokens must be an integer from 49152 to 245760")


def source(cell: dict) -> str:
    value = cell["source"]
    return value if isinstance(value, str) else "".join(value)


def set_source(cell: dict, value: str) -> None:
    cell["source"] = value.splitlines(keepends=True)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def notebook_bytes(notebook: dict) -> bytes:
    return (json.dumps(notebook, indent=1) + "\n").encode()


def load_base() -> dict:
    payload = BASE.read_bytes()
    if sha256(payload) != BASE_SHA256:
        raise ValueError("frozen base notebook SHA-256 changed; review the template before rebuilding")
    return json.loads(payload)


def _one_cell(notebook: dict, predicate) -> dict:
    cells = [cell for cell in notebook["cells"] if predicate(source(cell))]
    if len(cells) != 1:
        raise ValueError(f"expected one matching cell, found {len(cells)}")
    return cells[0]


def _assignment(notebook: dict, name: str) -> tuple[dict, ast.expr]:
    matches = []
    for cell in notebook["cells"]:
        text = source(cell)
        if cell["cell_type"] != "code" or text.startswith("%%"):
            continue
        for node in ast.parse(text).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets
            ):
                matches.append((cell, node.value))
    if len(matches) != 1:
        raise ValueError(f"expected one {name} assignment, found {len(matches)}")
    return matches[0]


def literal(notebook: dict, name: str):
    return ast.literal_eval(_assignment(notebook, name)[1])


def _offset(text: str, line: int, column: int) -> int:
    lines = text.splitlines(keepends=True)
    # AST column offsets count UTF-8 bytes, rather than Python characters.
    return sum(map(len, lines[:line - 1])) + len(lines[line - 1].encode()[:column].decode())


def _replace_node(text: str, node: ast.AST, replacement: str) -> str:
    start = _offset(text, node.lineno, node.col_offset)
    end = _offset(text, node.end_lineno, node.end_col_offset)
    return text[:start] + replacement + text[end:]


def _set_literal(notebook: dict, name: str, value) -> None:
    cell, node = _assignment(notebook, name)
    set_source(cell, _replace_node(source(cell), node, repr(value)))


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"template anchor must occur once: {old!r}")
    return text.replace(old, new)


def _writefile(text: str) -> tuple[str, bytes] | None:
    if not text.startswith("%%writefile "):
        return None
    header, separator, body = text.partition("\n")
    words = shlex.split(header)
    if not separator or len(words) != 2 or words[0] != "%%writefile":
        raise ValueError(f"unsupported writefile header: {header}")
    return words[1], body.encode()


def inline_files(notebook: dict) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Inventory explicit source cells, including the empty package initializer."""
    runtime, inline = {}, {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = source(cell)
        written = _writefile(text)
        if written:
            path, body = written
            is_inline = "/bundle/" in path
            name = path.split("/bundle/", 1)[1] if is_inline else path
            inventory = inline if is_inline else runtime
            if name in inventory:
                raise ValueError(f"duplicate inline source: {name}")
            inventory[name] = body
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            target = node.func.value
            if not (isinstance(target, ast.BinOp) and isinstance(target.op, ast.Div)
                    and isinstance(target.left, ast.Name) and target.left.id == "INLINE_ROOT"):
                continue
            if node.func.attr != "touch" or node.args or node.keywords:
                raise ValueError("unsupported inline source materialization")
            name = ast.literal_eval(target.right)
            if name in inline:
                raise ValueError(f"duplicate inline source: {name}")
            inline[name] = b""
    return runtime, inline


def _runtime_hashes(payload: bytes) -> list[str]:
    written = payload if payload.endswith(b"\n") else payload + b"\n"
    return list(dict.fromkeys((sha256(payload), sha256(written))))


def _static_value(node: ast.expr, values: dict):
    """Resolve primary knobs without importing or executing any notebook code."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add, ast.Sub)):
        left, right = _static_value(node.left, values), _static_value(node.right, values)
        if isinstance(node.op, ast.Mult):
            return left * right
        return left + right if isinstance(node.op, ast.Add) else left - right
    if isinstance(node, ast.Dict):
        return {_static_value(k, values): _static_value(v, values) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "CFG":
        return values[node.attr]
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        if isinstance(node.func, ast.Name) and node.func.id in {"int", "str"}:
            value = _static_value(node.args[0], values)
            return int(value) if node.func.id == "int" else str(value)
    if (isinstance(node, ast.Call) and not node.args and not node.keywords
            and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "CFG"
            and node.func.attr in {"train_aug_count", "inference_aug_count", "rescore_aug_count"}):
        prefix = node.func.attr.removesuffix("_aug_count").upper()
        exact = values[prefix + "_AUG_EXACT_COUNT"]
        return int(exact) if exact is not None else (
            int(values["AUG_GEOMETRY_MULTIPLIER"]) * max(0, int(values[prefix + "_AUG_PERMUTE_N"]))
        )
    raise ValueError(f"unsupported static settings expression: {ast.dump(node)}")


def resolved_primary_settings(notebook: dict) -> dict:
    cell = _one_cell(notebook, lambda s: s.startswith("%%writefile settings.py\n"))
    values = {}
    for node in ast.parse(source(cell).split("\n", 1)[1]).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            try:
                value = _static_value(node.value, values)
            except (ValueError, KeyError):
                continue
            for target in targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
    return _static_value(_assignment(notebook, "resolved_primary_settings")[1], values)


def resolved_direct_settings(notebook: dict) -> dict:
    settings = literal(notebook, "SETTINGS")
    return {key: settings[key] for key in direct_only.DIRECT_SETTING_KEYS if key in settings}


def regenerate_guards(notebook: dict) -> None:
    runtime, inline = inline_files(notebook)
    previous = literal(notebook, "INLINE_SOURCE_SHA256")
    if set(previous) != set(inline):
        raise ValueError("inline source file list differs from the base manifest")
    _set_literal(notebook, "INLINE_SOURCE_SHA256", {name: sha256(inline[name]) for name in previous})
    previous = literal(notebook, "expected_runtime_hashes")
    if set(previous) != set(runtime):
        raise ValueError("runtime source file list differs from the base hash guard")
    updated = {}
    for name, old_hashes in previous.items():
        computed = _runtime_hashes(runtime[name])
        # Preserve the historic order of the two IPython newline variants.
        updated[name] = old_hashes if set(old_hashes) == set(computed) else computed
    _set_literal(notebook, "expected_runtime_hashes", updated)
    if literal(notebook, "SETTINGS").get("no_nvarc") is True:
        _set_literal(notebook, "expected_direct_settings", resolved_direct_settings(notebook))
    else:
        _set_literal(notebook, "expected_primary_settings", resolved_primary_settings(notebook))


def check_notebook(notebook: dict, base: dict | None = None) -> dict:
    """Parse every code cell and verify all source guards, without executing cells."""
    checked, python_parsed, non_python = [], [], []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        text = source(cell)
        written = _writefile(text)
        if written:
            path, payload = written
            wrapper = f"get_ipython().run_cell_magic('writefile', {path!r}, {payload.decode()!r})"
            compile(ast.parse(wrapper), f"cell {index} writefile", "exec")
            if Path(path).suffix == ".py":
                compile(ast.parse(payload.decode()), f"cell {index}: {path}", "exec")
                python_parsed.append(index)
            else:
                non_python.append({"index": index, "path": path})
        else:
            compile(ast.parse(text), f"cell {index}", "exec")
            python_parsed.append(index)
        checked.append(index)
    runtime, inline = inline_files(notebook)
    manifest = literal(notebook, "INLINE_SOURCE_SHA256")
    if manifest != {name: sha256(payload) for name, payload in inline.items()}:
        raise ValueError("inline source hashes or file inventory differ from INLINE_SOURCE_SHA256")
    accepted = literal(notebook, "expected_runtime_hashes")
    if set(accepted) != set(runtime):
        raise ValueError("runtime hash guard has missing or extra writefile cells")
    for name, payload in runtime.items():
        if set(accepted[name]) != set(_runtime_hashes(payload)) or len(accepted[name]) != len(set(accepted[name])):
            raise ValueError(f"runtime source hash mismatch: {name}")
    no_nvarc = literal(notebook, "SETTINGS").get("no_nvarc") is True
    if no_nvarc:
        primary = resolved_direct_settings(notebook)
        if literal(notebook, "expected_direct_settings") != primary:
            raise ValueError("expected_direct_settings differs from direct SETTINGS")
        direct_only.check_contract(notebook, source, runtime, inline)
    else:
        primary = resolved_primary_settings(notebook)
        if literal(notebook, "expected_primary_settings") != primary:
            raise ValueError("expected_primary_settings differs from inline settings.py")
    report = {
        "sha256": sha256(notebook_bytes(notebook)), "bytes": len(notebook_bytes(notebook)),
        "code_cells_checked": checked, "python_cells_parsed": python_parsed,
        "non_python_payloads": non_python, "runtime_files_verified": len(runtime),
        "inline_files_verified": len(inline),
        ("direct_settings_verified" if no_nvarc else "primary_settings_verified"): primary,
    }
    if base is not None:
        before, after = literal(base, "SETTINGS"), literal(notebook, "SETTINGS")
        report["settings_diff"] = {
            key: {"before": before.get(key), "after": after.get(key)}
            for key in sorted(before.keys() | after.keys())
            if key not in before or key not in after or before[key] != after[key]
        }
        report["settings_unified_diff"] = "".join(difflib.unified_diff(
            (json.dumps(before, indent=2, sort_keys=True) + "\n").splitlines(keepends=True),
            (json.dumps(after, indent=2, sort_keys=True) + "\n").splitlines(keepends=True),
            fromfile="base/SETTINGS", tofile="built/SETTINGS",
        ))
        flashnext = str(literal(notebook, "SETTINGS").get("llm", "")).startswith("flashnext-")
        if len(base["cells"]) != len(notebook["cells"]) and not flashnext:
            raise ValueError("builder changed the notebook cell count")
        layout = notebook["metadata"].get("c25_reference_layout") if flashnext and len(base["cells"]) != len(notebook["cells"]) else None
        if layout and len(base["cells"]) != len(layout):
            raise ValueError("C25 comparison must use a matching notebook or a 36-cell reference")
        report["changed_cells"] = [
            {"index": index, "type": cell["cell_type"], "first_line": source(cell).splitlines()[0]}
            for index, original in enumerate(base["cells"])
            if (cell := notebook["cells"][int(layout[str(index)]) if layout else index]) != original
        ]
        if flashnext:
            report["added_cells"] = notebook["metadata"]["c25_added_cells"]
    if literal(notebook, "SETTINGS").get("llm") == "flashnext-sglang":
        import notebook_flashnext_sglang as flashnext_builder
        flashnext_builder.check_contract(notebook, sys.modules[__name__])
    if literal(notebook, "SETTINGS").get("llm") == "flashnext-vllm":
        import notebook_flashnext_vllm
        notebook_flashnext_vllm.check_contract(notebook, sys.modules[__name__])
    if literal(notebook, "SETTINGS").get("llm") == "fp8-lora":
        import notebook_fp8_lora
        notebook_fp8_lora.check_contract(notebook, sys.modules[__name__])
    if literal(notebook, "SETTINGS").get("visible_skip"):
        import notebook_visible_skip
        notebook_visible_skip.check_contract(notebook, sys.modules[__name__])
    if "validation_eval120_time_scale" in literal(notebook, "SETTINGS"):
        import notebook_validation
        notebook_validation.check_contract(notebook, sys.modules[__name__])
    return report


def _follow_up_source(notebook: dict) -> None:
    cell = _one_cell(notebook, lambda s: s.startswith("%%writefile ")
                     and s.split("\n", 1)[0].endswith("/scripts/direct_arm.py"))
    header, body = source(cell).split("\n", 1)
    body = _replace_once(body, "def with_before_response(prompt, text):",
                         f"VERIFY_ALT = {VERIFY_ALT_PROMPT!r}\n\n\ndef with_before_response(prompt, text):")
    anchor = '    ap.add_argument("--second-guess-max-tokens", type=int, default=16384)'
    body = _replace_once(body, anchor, anchor + '\n    ap.add_argument("--follow-up", choices=["second_guess", "verify_alt", "low"], default="second_guess")')
    main = next(n for n in ast.parse(body).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    function = next(n for n in main.body if isinstance(n, ast.FunctionDef) and n.name == "second_guess")
    old = ast.get_source_segment(body, function)
    new = _replace_once(old, "        max_tokens = args.second_guess_max_tokens",
                        '        prompt = VERIFY_ALT if args.follow_up == "verify_alt" else SECOND_GUESS\n'
                        '        effort = "low" if args.follow_up == "low" else args.effort\n'
                        "        max_tokens = args.second_guess_max_tokens")
    new = _replace_once(new, "len(SECOND_GUESS)", "len(prompt)")
    new = _replace_once(new, '"content": SECOND_GUESS', '"content": prompt')
    new = _replace_once(new, '"reasoning_effort": args.effort', '"reasoning_effort": effort')
    new = new.replace('"second_guess": True,', '"second_guess": True, "follow_up": args.follow_up,')
    set_source(cell, header + "\n" + _replace_node(body, function, new))


def _prompt_order_source(notebook: dict) -> None:
    """Patch only the dispatch key; keep atomic task chains and the complete fallback."""
    cell = _one_cell(notebook, lambda s: s.startswith("%%writefile ")
                     and s.split("\n", 1)[0].endswith("/scripts/direct_arm.py"))
    header, body = source(cell).split("\n", 1)
    helper = '''def task_prompt_tokens(template, task, tokenizer):
    """Cheap pre-request cost: fresh prompt tokens summed over all test inputs.

    The fixed 52-token chat wrapper matches the saved xhigh eval120 receipts.
    Only training pairs and test inputs enter build_prompt; no test outputs.
    This cost proxy intentionally does not inspect generated chain histories.
    """
    return sum(len(tokenizer.encode(build_prompt(template, task, j)).ids) + 52
               for j in range(len(task["test"])))


'''
    body = _replace_once(body, "def main():", helper + "def main():")
    anchor = '    ap.add_argument("--max-tokens", type=int, default=65536)'
    body = _replace_once(body, anchor, anchor +
        '\n    ap.add_argument("--task-order", choices=["smallest", "prompt_tokens"], default="smallest")'
        '\n    ap.add_argument("--prompt-tokenizer", help="local tokenizer.json; required for prompt_tokens ordering")')
    anchor = '    jobs.sort(key=lambda x: (x[2], priority[(x[0], x[1])], len(json.dumps(ch[x[0]]))))'
    body = _replace_once(body, anchor,
        '    if args.task_order == "prompt_tokens":\n'
        '        if not args.prompt_tokenizer:\n'
        '            ap.error("--task-order prompt_tokens requires a local --prompt-tokenizer")\n'
        '        from tokenizers import Tokenizer\n'
        '        tokenizer = Tokenizer.from_file(args.prompt_tokenizer)\n'
        '        costs = {t: task_prompt_tokens(template, ch[t], tokenizer) for t in {p[0] for p in pairs}}\n'
        '        jobs.sort(key=lambda x: (x[2], priority[(x[0], x[1])], costs[x[0]], x[0]))\n'
        '    else:\n    ' + anchor)
    set_source(cell, header + "\n" + body)
    runtime_cell = _one_cell(notebook, lambda s: s.startswith("# Run the configured ARC solver"))
    runtime = source(runtime_cell)
    anchor = '    env["PYTHONUNBUFFERED"] = "1"\n    started = now()\n    deadline = min(STARTED + MAX_SECONDS - ARCHIVE_RESERVE, started + budget)'
    runtime = _replace_once(runtime, anchor,
        '    env["PYTHONUNBUFFERED"] = "1"\n'
        '    # tokenizers comes from the already validated offline wheelhouse.\n'
        '    env["PYTHONPATH"] = str(STATE["wheelhouse"]["site"]) + os.pathsep + env.get("PYTHONPATH", "")\n'
        '    started = now()\n    deadline = min(STARTED + MAX_SECONDS - ARCHIVE_RESERVE, started + budget)')
    anchor = '        *(["--second-guess"] if SETTINGS.get("direct_second_guess") else []),\n'
    runtime = _replace_once(runtime, anchor, anchor +
        '        "--task-order", SETTINGS["direct_task_order"],\n'
        '        "--prompt-tokenizer", str(Path(STATE["model"]["root"]) / "tokenizer.json"),\n')
    set_source(runtime_cell, runtime)


def _recipe_source(notebook: dict, options: Options) -> None:
    """60s-band recipe knobs (10-21): a per-request vLLM thinking_token_budget (the 80% nudge is the soft commit; the
    hard </think> only at 100%) and/or no follow-up turn. The client already sends --thinking-budget."""
    settings = literal(notebook, "SETTINGS")
    runtime_cell = _one_cell(notebook, lambda s: s.startswith("# Run the configured ARC solver"))
    runtime = source(runtime_cell)
    if options.thinking_budget is not None:
        settings["direct_thinking_budget"] = options.thinking_budget
        anchor = '        *(["--second-guess"] if SETTINGS.get("direct_second_guess") else []),\n'
        runtime = _replace_once(runtime, anchor, anchor +
            '        *(["--thinking-budget", str(SETTINGS["direct_thinking_budget"])]\n'
            '          if SETTINGS.get("direct_thinking_budget") else []),\n')
        settings["run_id"] += f"_tb{options.thinking_budget // 1024}k"
    if options.no_follow_up:
        settings["direct_second_guess"] = False
        settings["run_id"] += "_nofu"
    _set_literal(notebook, "SETTINGS", settings)
    set_source(runtime_cell, runtime)


def _admission_source(notebook: dict, options: Options) -> None:
    """KV-aware adaptive admission in the 27B client (scripts/patch_direct_admission.py); server max_num_seqs = streams."""
    import patch_direct_admission
    cell = _one_cell(notebook, lambda s: s.startswith("%%writefile ")
                     and s.split("\n", 1)[0].endswith("/scripts/direct_arm.py"))
    header, body = source(cell).split("\n", 1)
    set_source(cell, header + "\n" + patch_direct_admission.patch(body))
    settings = literal(notebook, "SETTINGS")
    settings["direct_admission"] = {"kv_high": options.admission_kv_high, "floor": options.admission_floor,
                                    "cooldown": options.admission_cooldown}
    settings["run_id"] += f"_adm{int(round(options.admission_kv_high * 100))}f{options.admission_floor}"
    _set_literal(notebook, "SETTINGS", settings)
    runtime_cell = _one_cell(notebook, lambda s: s.startswith("# Run the configured ARC solver"))
    anchor = '        "--attempts", str(SETTINGS["direct_attempts"]), "--concurrency", str(SETTINGS["direct_concurrency"]),\n'
    set_source(runtime_cell, _replace_once(source(runtime_cell), anchor, anchor +
        '        *(["--admission-kv-high", str(SETTINGS["direct_admission"]["kv_high"]),\n'
        '           "--admission-floor", str(SETTINGS["direct_admission"]["floor"]),\n'
        '           "--admission-cooldown", str(SETTINGS["direct_admission"]["cooldown"])]\n'
        '          if SETTINGS.get("direct_admission") else []),\n'))


def _followup_gate_source(notebook: dict) -> None:
    """Skip 27B follow-ups the direct_first merge would discard (scripts/patch_direct_followup_gate.py)."""
    import patch_direct_followup_gate
    cell = _one_cell(notebook, lambda s: s.startswith("%%writefile ")
                     and s.split("\n", 1)[0].endswith("/scripts/direct_arm.py"))
    header, body = source(cell).split("\n", 1)
    set_source(cell, header + "\n" + patch_direct_followup_gate.patch(body))
    settings = literal(notebook, "SETTINGS")
    settings["direct_followup_gate"] = True
    settings["run_id"] += "_fugate"
    _set_literal(notebook, "SETTINGS", settings)
    runtime_cell = _one_cell(notebook, lambda s: s.startswith("# Run the configured ARC solver"))
    anchor = '        *(["--second-guess"] if SETTINGS.get("direct_second_guess") else []),\n'
    set_source(runtime_cell, _replace_once(source(runtime_cell), anchor, anchor +
        '        *(["--nvarc-submission", "/kaggle/working/nvarc_submission.json"]\n'
        '          if SETTINGS.get("direct_followup_gate") else []),\n'))


def _flashnext_module(options: Options):
    import notebook_flashnext_sglang
    import notebook_flashnext_vllm
    return {"flashnext-sglang": notebook_flashnext_sglang, "flashnext-vllm": notebook_flashnext_vllm}[options.llm]


def build_notebook(options: Options = Options()) -> tuple[dict, dict]:
    options.validate()
    if options.llm.startswith("flashnext-"):
        return _flashnext_module(options).build(options, sys.modules[__name__])
    base = load_base()
    notebook = copy.deepcopy(base)
    settings = literal(notebook, "SETTINGS")
    settings.update(max_num_seqs=options.streams, direct_concurrency=options.streams,
                    max_batched_tokens=options.batched_tokens)
    run_id = settings["run_id"]
    primary_cell = _one_cell(notebook, lambda s: s.startswith("%%writefile settings.py\n"))
    primary_text = source(primary_cell)
    if options.nvarc_seconds_per_key != 1200 and not options.no_nvarc:
        annotation = ("  # long-27B: NVARC fast pass (10-04 fast-pass knobs)"
                      if options.nvarc_seconds_per_key == 180 else "  # notebook builder: per-key time cap")
        primary_text = _replace_once(primary_text, "MAX_SECONDS_PER_KEY = 1200",
                                     f"MAX_SECONDS_PER_KEY = {options.nvarc_seconds_per_key}{annotation}")
        if options.nvarc_seconds_per_key < 1200:
            primary_text = _replace_once(primary_text, "TRAIN_AUG_PERMUTE_N = 4",
                                         "TRAIN_AUG_PERMUTE_N = 1  # long-27B: NVARC fast pass")
            run_id += "_long27b"
        if options.nvarc_seconds_per_key != 180:
            run_id += f"_nvarc{options.nvarc_seconds_per_key}"
    if options.nvarc_train_permute != 4 and not options.no_nvarc:
        if options.nvarc_seconds_per_key < 1200:
            raise SystemExit("--nvarc-train-permute needs the long NVARC pass (>=1200 s per key)")
        primary_text = _replace_once(primary_text, "TRAIN_AUG_PERMUTE_N = 4",
                                     f"TRAIN_AUG_PERMUTE_N = {options.nvarc_train_permute}  # notebook builder: 8 x {options.nvarc_train_permute} = {8 * options.nvarc_train_permute} training items per task")
        run_id += f"_aug{8 * options.nvarc_train_permute}"
    if options.nvarc_inference_permute != 1 and not options.no_nvarc:
        primary_text = _replace_once(primary_text, "INFERENCE_AUG_PERMUTE_N = 1",
                                     f"INFERENCE_AUG_PERMUTE_N = {options.nvarc_inference_permute}  # notebook builder: 8 x {options.nvarc_inference_permute} = {8 * options.nvarc_inference_permute} prompts per test item")
        run_id += f"_inf{8 * options.nvarc_inference_permute}"
    if options.nvarc_rescore_permute != 1 and not options.no_nvarc:
        primary_text = _replace_once(primary_text, "RESCORE_AUG_PERMUTE_N = 1",
                                     f"RESCORE_AUG_PERMUTE_N = {options.nvarc_rescore_permute}  # notebook builder: 8 x {options.nvarc_rescore_permute} = {8 * options.nvarc_rescore_permute} rescoring prompts")
        run_id += f"_res{8 * options.nvarc_rescore_permute}"
    if options.nvarc_dfs_timeout != 540.0 and not options.no_nvarc:
        # the DFS cap lives in arc_solver.py, not settings.py
        solver_cell = _one_cell(notebook, lambda s: s.startswith("%%writefile arc_solver.py\n"))
        set_source(solver_cell, _replace_once(source(solver_cell), "DFS_HARD_TIMEOUT_SECONDS = 540.0",
                   f"DFS_HARD_TIMEOUT_SECONDS = {options.nvarc_dfs_timeout}  # notebook builder: inference hard cap"))
        run_id += f"_dfs{int(options.nvarc_dfs_timeout)}"
    set_source(primary_cell, primary_text)
    if options.tier:
        size = str(int(options.tier)) if options.tier == int(options.tier) else str(options.tier)
        settings["server_extra_args"] += ["--kv-offloading-size", size, "--kv-offloading-backend", "native"]
        run_id += "_offload" + ("" if options.tier == 32 else "_tier" + size.replace(".", "p"))
    if options.streams != 32:
        run_id += f"_n{options.streams}"
    runtime_cell = _one_cell(notebook, lambda s: s.startswith("# Run the configured ARC solver"))
    runtime = source(runtime_cell)
    if options.fp8_kv:
        settings["kv_cache_dtype"] = "fp8"
        run_id += "_fp8kv"
    if options.fp8_kv or options.attention == "flashinfer":
        backend = "FLASHINFER" if options.attention == "flashinfer" else "TRITON_ATTN"
        settings["server_extra_args"] += ["--attention-backend", backend]
        # vLLM 0.30 selects draft attention separately; the legacy env var is not a pin.
        settings["server_env"] = {} if options.attention == "flashinfer" else {"VLLM_FORCE_ATTN_BACKEND": backend}
        runtime = _replace_once(runtime,
                                'json.dumps({"method": "mtp", "num_speculative_tokens": SETTINGS["mtp_tokens"]})',
                                'json.dumps({"method": "mtp", "num_speculative_tokens": SETTINGS["mtp_tokens"], '
                                f'"attention_backend": "{backend}"}})')
        environment = '    env.update(SETTINGS.get("server_env", {}))\n'
        if options.attention == "flashinfer":
            environment += '    env.pop("VLLM_FORCE_ATTN_BACKEND", None)\n'
        runtime = _replace_once(runtime, '    # NVARC\'s utility path contains compiled packages for a different Python.',
                                environment +
                                '    # NVARC\'s utility path contains compiled packages for a different Python.')
    if options.attention == "flashinfer":
        run_id += "_flashinfer"
    if options.mtp_tokens != 2:
        settings["mtp_tokens"] = options.mtp_tokens
        runtime = _replace_once(runtime,
                                '        "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": SETTINGS["mtp_tokens"]}),\n',
                                '        *(["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": SETTINGS["mtp_tokens"]})]\n'
                                '          if SETTINGS["mtp_tokens"] else []),\n')
        run_id += "_nomtp" if options.mtp_tokens == 0 else f"_mtp{options.mtp_tokens}"
    if options.kv_cache_27b != "auto":
        settings["kv_cache_dtype"] = options.kv_cache_27b
        run_id += "_int4kv"
    if options.kv_cache_gib is not None:
        settings["kv_cache_bytes"] = int(options.kv_cache_gib * 2**30)
        run_id += f"_kv{options.kv_cache_gib:g}g"
    if options.fnx_plugins:
        # q27 speed study 10-25 (flashnext_vllm/jobs/q27_speed): the same wheel served the 27B at 442 tok/s, 64 lanes,
        # 0 preemptions over a 90-min depth window. Every feature is opt-in by environment variable.
        settings["fnx_plugins"] = {"dataset": FNX_PLUGINS_DATASET, "wheel": FNX_PLUGINS_WHEEL,
                                   "sha256": FNX_PLUGINS_SHA256,
                                   "env": {"ARC2_FNX_LOGITS_TOPK": "20",  # exact at the 27B's top_k 20; no logprobs requested
                                           "ARC2_FNX_PREEMPT_LOG": "WORK:preempt_log.jsonl",
                                           **({"ARC2_FNX_HADA_PAD": "128"}  # bitwise; removes the INT4 KV short-batch overrun
                                              if options.kv_cache_27b == "int4_per_token_head" else {})}}
        runtime = _replace_once(runtime, '    # NVARC\'s utility path contains compiled packages for a different Python.',
                                '    for key, value in (SETTINGS.get("fnx_plugins") or {}).get("env", {}).items():\n'
                                '        env[key] = str(WORK / value[5:]) if value.startswith("WORK:") else value\n'
                                '    # NVARC\'s utility path contains compiled packages for a different Python.')
        anchor = ('    if pip_result.returncode != 0:\n'
                  '        raise RuntimeError(f"offline vLLM wheel installation failed ({pip_result.returncode})")\n')
        runtime = _replace_once(runtime, anchor, anchor +
                                '    plugins = SETTINGS.get("fnx_plugins")\n'
                                '    if plugins:\n'
                                '        wheel = first_named(find_input(plugins["dataset"]), plugins["wheel"])\n'
                                '        if digest(wheel) != plugins["sha256"]:\n'
                                '            raise RuntimeError("arc2_fnx_plugins wheel hash mismatch")\n'
                                '        with pip_log.open("a") as stream:\n'
                                '            plugin_result = subprocess.run(\n'
                                '                [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",\n'
                                '                 "--target", str(site), str(wheel)],\n'
                                '                stdout=stream, stderr=subprocess.STDOUT, text=True, timeout=300, check=False)\n'
                                '        if plugin_result.returncode != 0:\n'
                                '            raise RuntimeError(f"arc2_fnx_plugins installation failed ({plugin_result.returncode})")\n')
        run_id += "_fnxplug"
    if options.follow_up != "second_guess":
        settings["direct_follow_up"] = options.follow_up
        _follow_up_source(notebook)
        anchor = '        *(["--second-guess"] if SETTINGS.get("direct_second_guess") else []),\n'
        runtime = _replace_once(runtime, anchor, anchor +
                                '        *(["--follow-up", SETTINGS["direct_follow_up"]] if SETTINGS.get("direct_follow_up") else []),\n')
        run_id += "_" + options.follow_up
    if options.preload_weights:
        settings["preload_weights"] = True
        anchor = "def start_server(model_root, site, runtime, phase_deadline):\n    global SERVER\n"
        runtime = _replace_once(runtime, anchor, PRELOAD_SOURCE + anchor +
                                '    if SETTINGS.get("preload_weights"):\n'
                                '        preload_weight_files(model_root, phase_deadline)\n')
        run_id += "_preload"
    if options.batched_tokens != 8192:
        run_id += f"_bt{options.batched_tokens}"
    if options.direct_max_tokens is not None:
        settings["direct_max_tokens"] = options.direct_max_tokens
        run_id += f"_cap{options.direct_max_tokens}"
    if options.task_order != "smallest":
        settings["direct_task_order"] = options.task_order
        run_id += "_prompttokens"
    if options.slot2 == "nvarc_first" and not options.no_nvarc:
        runtime = _replace_once(runtime,
                                '    """Fill plan-empty slots, replace admitted attempt-2 slots; every other NVARC slot stays identical."""',
                                '    """Take two distinct valid grids in [27B first, NVARC top, 27B follow-up, NVARC second] order.\n'
                                '\n'
                                '    Other slot policies fill plan-empty slots and replace admitted attempt-2 slots.\n'
                                '    """')
        runtime = _replace_once(runtime,
                                "            # 27B answers first, then NVARC's: holdout30 23.1/50 vs 18.8 for NVARC-first (2026-10-05).",
                                "            # 27B first answer, NVARC top, 27B follow-up, then NVARC second; keep two distinct valid grids.")
        runtime = _replace_once(runtime, "            order = []\n            for grid in answers + nvarc:\n",
                                "            # 2026-10-11: NVARC's top answer keeps slot 2; "
                                "the 27B follow-up (answers[1:]) fills only holes and\n"
                                "            # duplicates (the 10-09 entry let the follow-up displace NVARC "
                                "and scored 34.03 vs 36.94/38.61).\n"
                                "            order = []\n"
                                "            for grid in answers[:1] + nvarc[:1] + answers[1:] + nvarc[1:]:\n")
        run_id += "_nvslot2"
    settings["run_id"] = run_id
    _set_literal(notebook, "SETTINGS", settings)
    set_source(runtime_cell, runtime)
    if options.no_nvarc:
        direct_only.convert(notebook, source, set_source, literal, _set_literal)
    if options.task_order == "prompt_tokens":
        _prompt_order_source(notebook)
    if options.llm == "fp8-lora":
        import notebook_fp8_lora
        notebook_fp8_lora.convert(notebook, options, sys.modules[__name__])
    if options.admission_kv_high is not None:
        _admission_source(notebook, options)
    if options.followup_gate:
        _followup_gate_source(notebook)
    if options.thinking_budget is not None or options.no_follow_up:
        _recipe_source(notebook, options)
    if options.visible_skip:
        import notebook_visible_skip
        notebook_visible_skip.convert(notebook, sys.modules[__name__])
    if options.validation_eval120:
        import notebook_validation
        notebook_validation.convert(notebook, options.validation_time_scale, sys.modules[__name__])
    regenerate_guards(notebook)
    report = check_notebook(notebook, base)
    report.update(base=str(BASE.relative_to(ROOT)), base_sha256=BASE_SHA256, options=asdict(options))
    return notebook, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", choices=["27b", "flashnext-sglang", "flashnext-vllm", "fp8-lora"], default="27b")
    parser.add_argument("--adapter-dataset", default="jcole75/arc2-c1f-r16-adapter", help="offline LoRA dataset for --llm fp8-lora")
    parser.add_argument("--adapter-rank", type=int, default=16, help="maximum LoRA rank; must match adapter_config.json")
    parser.add_argument("--speed-canary", action="store_true", help="FP8+LoRA visible-only 60-minute direct speed probe; requires --no-nvarc")
    parser.add_argument("--llm-streams", type=int, default=4, help="Flash-Next client/admission/state slots")
    parser.add_argument("--max-context", type=int, default=139264, help="Flash-Next context; must fit 102400 plus prompt")
    parser.add_argument("--sglang-batched-tokens", type=int, default=2048, help="Flash-Next prefill chunk/token cap")
    parser.add_argument("--thinking-budget", type=int, default=None, help="27B: vLLM thinking_token_budget (e.g. 61440 = nudge at 49k with the 65,536 cap)")
    parser.add_argument("--no-follow-up", action="store_true", help="27B: no second-guess follow-up turn")
    parser.add_argument("--mtp-tokens", type=int, default=2, help="27B: MTP draft tokens; 0 = no speculative decoding")
    parser.add_argument("--kv-cache-27b", choices=["auto", "int4_per_token_head"], default="auto",
                        help="27B: KV cache dtype (auto = the checkpoint's FP8)")
    parser.add_argument("--kv-cache-gib", type=float, help="27B: KV cache GiB per GPU (default: the frozen 11 GiB)")
    parser.add_argument("--fnx-plugins", action="store_true",
                        help="27B: arc2_fnx_plugins (top-20 logits gather; INT4 KV hadacore padding; preemption log)")
    parser.add_argument("--fnx-kv-cache", default="auto", choices=["auto", "fp8_e4m3", "int4_per_token_head"],
                        help="flashnext-vllm KV cache dtype (fp8_e4m3 = QSA FP8 main KV via the plugin: 781k tokens / 20 lanes on L4, 10-22)")
    parser.add_argument("--fnx-moe-backend", default="humming", choices=["marlin", "humming"], help="flashnext-vllm MoE kernels")
    parser.add_argument("--fnx-dense-bits", default="INT8", choices=["INT8", "BF16", "INT4"], help="flashnext-vllm overlay dense precision (label; must match the overlay dataset)")
    parser.add_argument("--fnx-overlay-dataset", default=None, help="flashnext-vllm overlay dataset (default jcole75/arc2fnx-k384jack-overlay)")
    parser.add_argument("--kv-dtype", default="fp8_e4m3", choices=["fp8_e4m3", "bf16", "fp8"],
                        help="SGLang KV dtype (fp8_e4m3|bf16); for --llm flashnext-vllm the indexer cache dtype (bf16|fp8)")
    parser.add_argument("--prune-mask", help="replacement mask JSON, embedded verbatim")
    parser.add_argument("--prune-mask-sha256", help="independent frozen hash required for replacement mask")
    parser.add_argument("--streams", type=int, default=32, metavar="N")
    parser.add_argument("--tier", type=float, default=0, metavar="GB", help="host KV offload in GB; 0 disables it")
    parser.add_argument("--fp8-kv", action="store_true", help="FP8 KV with the selected main-model and MTP attention backend")
    parser.add_argument("--attention", choices=["triton", "flashinfer"], default="triton",
                        help="main and MTP backend; default preserves historical attention settings")
    parser.add_argument("--no-nvarc", action="store_true", help="skip all NVARC setup/training/inference; use 27B first and distinct follow-up slots")
    parser.add_argument("--task-order", choices=["smallest", "prompt_tokens"], default="smallest",
                        help="27B-only task-chain order; prompt_tokens uses local tokenizer metadata and all test inputs")
    parser.add_argument("--direct-max-tokens", type=int,
                        help="hidden primary output cap (49152..245760); default preserves the frozen 102400 cap")
    parser.add_argument("--follow-up", choices=["second_guess", "verify_alt", "low"], default="second_guess",
                        help="low lowers only the follow-up effort; first answers retain xhigh")
    parser.add_argument("--slot2", choices=["follow_up_first", "nvarc_first"], default="nvarc_first",
                        help="prefer NVARC's top answer in slot 2 (default), or reproduce the historical follow-up priority")
    parser.add_argument("--nvarc-seconds-per-key", type=int, default=1200,
                        help="caps below 1200 also use the historic fast pass: 1 training permutation, 8 augmentations")
    parser.add_argument("--nvarc-inference-permute", type=int, default=1,
                        help="INFERENCE_AUG_PERMUTE_N (prompts per test item = 8 x N; 1 = 8, the 39.31 entry)")
    parser.add_argument("--nvarc-rescore-permute", type=int, default=1,
                        help="RESCORE_AUG_PERMUTE_N (rescoring prompts per candidate = 8 x N; 1 = 8)")
    parser.add_argument("--nvarc-dfs-timeout", type=float, default=540.0,
                        help="DFS_HARD_TIMEOUT_SECONDS per inference group (540 in the 39.31 entry)")
    parser.add_argument("--nvarc-train-permute", type=int, default=4,
                        help="TRAIN_AUG_PERMUTE_N for hidden runs (training items per task = 8 x N; 4 = 32, the 39.31 entry; public recipe used 16 = 128)")
    parser.add_argument("--admission-kv-high", type=float,
                        help="adaptive admission in the 27B client: admit above the floor only while vLLM KV usage < this (e.g. 0.85)")
    parser.add_argument("--admission-floor", type=int, default=16, help="adaptive admission: always admit below this many in flight")
    parser.add_argument("--admission-cooldown", type=float, default=90.0, help="adaptive admission: seconds after a preemption before admitting above the floor")
    parser.add_argument("--followup-gate", action="store_true",
                        help="skip 27B follow-ups whose grid the merge would discard (NVARC top exists and differs from the 27B first answer)")
    parser.add_argument("--visible-skip", action="store_true",
                        help="visible run writes a placeholder submission and skips every later cell (minutes of quota); hidden rerun unchanged; no canary")
    parser.add_argument("--validation-eval120", action="store_true",
                        help="offline sweep notebook: hidden-rerun path on the public eval120 set, scaled clock, inline score; never submit")
    parser.add_argument("--validation-time-scale", type=float, default=0.5,
                        help="fraction of the 12 h clock for --validation-eval120 (0.5: hidden set ~2x eval120 in work)")
    parser.add_argument("--preload-weights", action="store_true")
    parser.add_argument("--fnx-ssm-state", default="float32", choices=["float32", "bfloat16"],
                        help="flashnext-vllm: GDN/Mamba state cache dtype (float32 = the tested accurate config)")
    parser.add_argument("--fnx-timed-visible-seconds", type=int, default=0, metavar="N",
                        help="flashnext-vllm TEST build: run the full public evaluation set in a visible Kaggle session with hidden-run caps, capped at N seconds (never submit this build)")
    parser.add_argument("--fnx-timed-nvarc-seconds", type=int, default=5400, metavar="N", help="timed TEST: NVARC primary-pass seconds")
    parser.add_argument("--tail-pass", action="store_true", help="flashnext-vllm: tail attempts with leftover clock (capped outputs, then empty second slots)")
    parser.add_argument("--tail-resume", action="store_true", help="flashnext-vllm: capped outputs resume their own reasoning on the first tail try")
    parser.add_argument("--tail-branch", type=int, default=0, help="flashnext-vllm: answered outputs' first tail try branches from their reasoning minus the last N tokens")
    parser.add_argument("--fnx-timed-task-limit", type=int, default=0, metavar="N", help="timed TEST: first N evaluation tasks (0 = all)")
    parser.add_argument("--batched-tokens", type=int, default=8192, help="vLLM max-num-batched-tokens; e.g. 2048 or 4096")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true", help="check and diff only; do not write any files")
    parser.add_argument("--compare", type=Path, help="report the SETTINGS/cell diff against this notebook (also works with --dry-run)")
    args = parser.parse_args(argv)
    try:
        options = Options(**{name: getattr(args, name) for name in Options.__dataclass_fields__})
        notebook, report = build_notebook(options)
        if options.llm.startswith("flashnext-") and args.output == DEFAULT_OUTPUT:
            mod = _flashnext_module(options)
            args.output = ROOT / "notebooks" / (getattr(mod, "ACTIVE_SLUG", mod.SLUG) + ".ipynb")
        if args.compare is not None:
            comparison_bytes = args.compare.read_bytes()
            comparison = json.loads(comparison_bytes)
            diff = check_notebook(notebook, comparison)
            for key in ("settings_diff", "settings_unified_diff", "changed_cells"):
                report[key] = diff[key]
            report.update(comparison=str(args.compare), comparison_sha256=sha256(comparison_bytes))
        report.update(dry_run=args.dry_run, output=str(args.output))
        if not args.dry_run:
            protected = [BASE]
            if options.llm.startswith("flashnext-"):
                import notebook_flashnext_sglang as flashnext_builder
                protected += [flashnext_builder.REFERENCE, flashnext_builder.TONIGHT]
            if args.output.resolve() in [path.resolve() for path in protected]:
                raise ValueError("output cannot overwrite the frozen base notebook")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(notebook_bytes(notebook))
            if options.llm.startswith("flashnext-"):
                metadata = _flashnext_module(options).kernel_metadata(args.output.name)
                args.output.with_suffix(".kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    except (ValueError, SyntaxError, OSError) as exc:
        parser.exit(1, f"build_notebook: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
