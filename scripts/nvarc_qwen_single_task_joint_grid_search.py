#!/usr/bin/env python3
"""
Curated joint training+inference sweep for the original single-task-at-a-time NVARC Qwen notebook runner.

This sweep is intentionally narrow. It combines:
  - the best exact-solve training profile from the LoRA sweeps
  - the best coverage-oriented larger-rank training profile from the LoRA sweeps
with the most informative inference profiles from the dedicated inference sweep.

By default, exact baseline combinations already covered by the earlier single-task
inference sweep are skipped automatically when matching reports are found in
`test_reports/`. Pass `--allow-repeats` to rerun them anyway.
"""

from __future__ import annotations

import argparse
from html import unescape
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_HARD_TASK_IDS = "task_18,task_31,task_32,task_53,task_62"
DEFAULT_JOINT_MAX_SEQ_LENGTH = 3072
INFERENCE_SWEEP_REPORT_PREFIX = "nvarc_qwen_single_task_inference_grid_search_report_"

JOINT_BASE_PROFILES: list[dict[str, Any]] = [
    {
        "name": "r64_kgmon_p025_g2",
        "lora_r": 64,
        "lora_alpha": 128.0,
        "dfs_min_prob": 0.25,
        "num_guesses": 2,
        "selection_algorithm": "score_kgmon",
        "rerank_enabled": True,
    },
    {
        "name": "r64_fullprob_p020_g2",
        "lora_r": 64,
        "lora_alpha": 128.0,
        "dfs_min_prob": 0.20,
        "num_guesses": 2,
        "selection_algorithm": "score_full_probmul_3",
        "rerank_enabled": True,
    },
    {
        "name": "r64_fullprob_p025_g2",
        "lora_r": 64,
        "lora_alpha": 128.0,
        "dfs_min_prob": 0.25,
        "num_guesses": 2,
        "selection_algorithm": "score_full_probmul_3",
        "rerank_enabled": True,
    },
    {
        "name": "r64_beamonly_p015_g3",
        "lora_r": 64,
        "lora_alpha": 128.0,
        "dfs_min_prob": 0.15,
        "num_guesses": 3,
        "selection_algorithm": "score_beam_only_probmul_3",
        "rerank_enabled": False,
    },
]

SUCCESS_ROW_RE = re.compile(r"<tr class='status-success'>(.*?)</tr>", re.S)
PARAM_ITEM_RE = re.compile(r"<strong>([^<]+)</strong>=<code>([^<]*)</code>")


def _parse_task_id_list(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def _parse_float_list(raw: str, *, default: float = 5e-6) -> list[float]:
    values: list[float] = []
    for token in str(raw or "").split(","):
        text = token.strip()
        if not text:
            continue
        try:
            values.append(float(text))
        except ValueError as exc:
            raise ValueError(f"Could not parse float from {text!r}") from exc
    if not values:
        return [default]
    return values


def _parse_int_list(raw: str, *, default: int = 8) -> list[int]:
    values: list[int] = []
    for token in str(raw or "").split(","):
        text = token.strip()
        if not text:
            continue
        try:
            values.append(int(text))
        except ValueError as exc:
            raise ValueError(f"Could not parse int from {text!r}") from exc
    if not values:
        return [default]
    return values


def _arc_1_5_data_path() -> str:
    candidates = [
        PROJECT_ROOT / "data" / "arc-agi-1-5_challenges.json",
        Path("/kaggle/input/arc-1-5-json/challenges.json"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return str(candidates[0])


def _expand_task_keys_from_arc_json(data_path: str, requested_ids: list[str]) -> list[str]:
    try:
        raw_data = json.loads(Path(data_path).read_text())
    except FileNotFoundError as exc:
        raise RuntimeError(f"ARC data file not found: {data_path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ARC data file is not valid JSON: {data_path}") from exc

    if not isinstance(raw_data, dict):
        raise RuntimeError(f"ARC data file must contain a JSON object at top level: {data_path}")

    expanded: list[str] = []
    available_ids = set(raw_data.keys())
    for item in requested_ids:
        tid = str(item).strip()
        if not tid:
            continue
        if tid in available_ids:
            challenge = raw_data.get(tid, {})
            test_examples = challenge.get("test", []) if isinstance(challenge, dict) else []
            if not isinstance(test_examples, list):
                test_examples = []
            expanded.extend(f"{tid}_{index}" for index, _ in enumerate(test_examples))
            continue
        if tid.count("_") >= 2:
            base_id, index_str = tid.rsplit("_", 1)
            if base_id in available_ids:
                try:
                    index = int(index_str)
                except ValueError:
                    continue
                challenge = raw_data.get(base_id, {})
                test_examples = challenge.get("test", []) if isinstance(challenge, dict) else []
                if 0 <= index < len(test_examples):
                    expanded.append(tid)
    return sorted(dict.fromkeys(expanded))


def resolve_test_mode_task_ids(
    task_ids_arg: str,
    *,
    hard_task_ids: str = DEFAULT_HARD_TASK_IDS,
    data_path: str | None = None,
) -> tuple[list[str], str, str]:
    selected_data_path = str(data_path or _arc_1_5_data_path())
    raw_ids = str(task_ids_arg or "").strip()
    if raw_ids:
        requested = _parse_task_id_list(raw_ids)
        source = "explicit"
    else:
        requested = _parse_task_id_list(hard_task_ids)
        source = "hard_cluster"
    expanded = _expand_task_keys_from_arc_json(selected_data_path, requested)
    if not expanded:
        raise RuntimeError(
            f"Resolved zero task keys from {selected_data_path} using source={source} ids={requested}"
        )
    return expanded, source, selected_data_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NVARC Qwen curated single-task joint training+inference sweep"
    )
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="nvarc_qwen_single_task_joint_grid_search_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="NVARC Qwen: Single-Task Joint Train+Inference Sweep",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        default="NVARC Joint {combo_id}",
        help="Per-run RUN_TITLE template passed through to implicit runner",
    )
    parser.add_argument(
        "--task-ids",
        default="",
        help="Optional comma-separated task ids. When omitted, the ARC 1.5 hard cluster is used.",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=20,
        help="TEST_MODE_NUM_TASKS override when no explicit task ids are selected.",
    )
    parser.add_argument("--sample-seed", type=int, default=42, help="TEST_MODE_SAMPLE_SEED override")
    parser.add_argument("--ttt-items", type=int, default=200, help="TEST_MODE_TTT_ITEMS override")
    parser.add_argument("--inference-items", type=int, default=200, help="TEST_MODE_INFERENCE_ITEMS override")
    parser.add_argument(
        "--train-augs",
        default="8,4",
        help=(
            "Comma-separated notebook-style NVARC train aug counts for grid sweep. "
            "Example: 4,8."
        ),
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        default="1",
        help=(
            "Comma-separated notebook-style gradient-accumulation step values for grid sweep. "
            "Example: 1,2."
        ),
    )
    parser.add_argument(
        "--learning-rates",
        default="5e-6,8e-6",
        help=(
            "Comma-separated learning-rate values for grid sweep. "
            "Example: 5e-6,8e-6,1e-5."
        ),
    )
    parser.add_argument("--eval-augs", type=int, default=2, help="Notebook-style NVARC eval aug count")
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=DEFAULT_JOINT_MAX_SEQ_LENGTH,
        help="NVARC max sequence length override. Defaults to the notebook-faithful 3072 context.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("test_reports"),
        help="Directory of prior JSON grid-search reports used for duplicate detection",
    )
    parser.add_argument(
        "--allow-repeats",
        action="store_true",
        help="Run even if an exact joint combination is already present in prior reports",
    )
    parser.add_argument(
        "--resume-report",
        action="append",
        default=[],
        help=(
            "Optional report artifact (JSON or HTML). Successful combinations found there are "
            "removed from this sweep so only unfinished combinations run."
        ),
    )
    return parser


def _norm_float(value: Any) -> str:
    return format(float(value), ".12g")


def _boolish(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _selection_name(value: Any, default: str = "score_kgmon") -> str:
    text = str(value or default).strip().lower()
    return text or default


def _profile_key(
    *,
    learning_rate: Any,
    lora_r: Any,
    lora_alpha: Any,
    gradient_accumulation_steps: Any,
    dfs_min_prob: Any,
    num_guesses: Any,
    selection_algorithm: Any,
    rerank_enabled: Any,
    train_augs: Any,
) -> tuple[str, int, str, int, str, int, str, bool, int]:
    return (
        _norm_float(learning_rate),
        int(lora_r),
        _norm_float(lora_alpha),
        int(gradient_accumulation_steps),
        _norm_float(dfs_min_prob),
        int(num_guesses),
        _selection_name(selection_algorithm),
        _boolish(rerank_enabled, True),
        int(train_augs),
    )


def _profile_key_from_profile(profile: dict[str, Any]) -> tuple[str, int, str, int, str, int, str, bool, int]:
    return _profile_key(
        learning_rate=profile["learning_rate"],
        lora_r=profile["lora_r"],
        lora_alpha=profile["lora_alpha"],
        gradient_accumulation_steps=profile["gradient_accumulation_steps"],
        dfs_min_prob=profile["dfs_min_prob"],
        num_guesses=profile["num_guesses"],
        selection_algorithm=profile["selection_algorithm"],
        rerank_enabled=profile["rerank_enabled"],
        train_augs=profile["train_augs"],
    )


def _normalized_report_params(report_path: Path, params: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(params)
    if report_path.name.startswith(INFERENCE_SWEEP_REPORT_PREFIX):
        normalized.setdefault("training.learning_rate", 5e-6)
        normalized.setdefault("training.lora.r", 64)
        normalized.setdefault("training.lora.alpha", 128.0)
    normalized.setdefault("training.gradient_accumulation_steps", 1)
    normalized.setdefault("training.nvarc_notebook_train_augs", 8)
    return normalized


def _combo_profile_key(combo: dict[str, Any]) -> tuple[str, int, str, int, str, int, str, bool, int] | None:
    params = combo.get("parameters_used", {}) if isinstance(combo, dict) else {}
    if not isinstance(params, dict):
        params = {}
    learning_rate = params.get("training.learning_rate")
    lora_r = params.get("training.lora.r")
    lora_alpha = params.get("training.lora.alpha")
    gradient_accumulation_steps = params.get("training.gradient_accumulation_steps")
    dfs_min_prob = params.get("inference.dfs_min_prob")
    num_guesses = params.get("inference.nvarc_notebook_num_guesses")
    selection_algorithm = params.get("inference.nvarc_notebook_selection_algorithm")
    rerank_enabled = params.get("inference.nvarc_notebook_rerank_enabled")
    train_augs = params.get("training.nvarc_notebook_train_augs")
    if (
        learning_rate is None
        or lora_r is None
        or lora_alpha is None
        or gradient_accumulation_steps is None
        or dfs_min_prob is None
        or num_guesses is None
        or selection_algorithm is None
        or rerank_enabled is None
        or train_augs is None
    ):
        return None
    return _profile_key(
        learning_rate=learning_rate,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        gradient_accumulation_steps=gradient_accumulation_steps,
        dfs_min_prob=dfs_min_prob,
        num_guesses=num_guesses,
        selection_algorithm=selection_algorithm,
        rerank_enabled=rerank_enabled,
        train_augs=train_augs,
    )


def _reports_dir(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _combo_looks_successful(combo: dict[str, Any]) -> bool:
    status = str(combo.get("status") or "").strip().lower()
    if status in {"success", "completed"}:
        return True
    if status in {"failed", "failure", "error"}:
        return False
    if combo.get("error"):
        return False
    score = combo.get("score")
    return isinstance(score, dict) and any(
        score.get(key) is not None for key in ("top1_score", "top2_score", "top_max_score")
    ) or isinstance(combo.get("parameters_used"), dict)


def _extract_complete_combo_objects_from_json_text(text: str) -> list[dict[str, Any]]:
    marker = '"combinations"'
    start = text.find(marker)
    if start < 0:
        return []
    array_start = text.find("[", start)
    if array_start < 0:
        return []

    combos: list[dict[str, Any]] = []
    in_string = False
    escape = False
    depth = 0
    object_start: int | None = None
    for index in range(array_start + 1, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            if depth == 0:
                object_start = index
            depth += 1
            continue
        if char == "}":
            if depth <= 0:
                continue
            depth -= 1
            if depth == 0 and object_start is not None:
                chunk = text[object_start : index + 1]
                try:
                    combo = json.loads(chunk)
                except Exception:
                    combo = None
                if isinstance(combo, dict):
                    combos.append(combo)
                object_start = None
            continue
        if char == "]" and depth == 0:
            break
    return combos


def _iter_report_combo_records_from_json(report_path: Path, *, success_only: bool):
    try:
        text = report_path.read_text()
    except Exception:
        return
    try:
        data = json.loads(text)
        combos = data.get("combinations", []) if isinstance(data, dict) else []
    except json.JSONDecodeError:
        combos = _extract_complete_combo_objects_from_json_text(text)
    except Exception:
        return

    if not isinstance(combos, list):
        return
    for combo in combos:
        if not isinstance(combo, dict):
            continue
        if success_only and not _combo_looks_successful(combo):
            continue
        yield combo


def _normalize_report_param_key(key: str) -> str:
    key = str(key).strip()
    if key == "lora.r":
        return "training.lora.r"
    if key == "lora.alpha":
        return "training.lora.alpha"
    return key


def _iter_success_combo_params_from_html(report_path: Path):
    try:
        text = report_path.read_text()
    except Exception:
        return
    for row_match in SUCCESS_ROW_RE.finditer(text):
        params: dict[str, Any] = {}
        for raw_key, raw_value in PARAM_ITEM_RE.findall(row_match.group(1)):
            params[_normalize_report_param_key(unescape(raw_key))] = unescape(raw_value)
        if params:
            yield params


def _iter_artifact_combo_params(report_path: Path, *, success_only: bool):
    suffix = report_path.suffix.lower()
    if suffix == ".html":
        yield from _iter_success_combo_params_from_html(report_path)
        return
    if suffix != ".json":
        return
    for combo in _iter_report_combo_records_from_json(report_path, success_only=success_only):
        params = combo.get("parameters_used")
        if isinstance(params, dict):
            yield params


def _iter_report_combo_params(reports_dir: Path):
    if not reports_dir.is_dir():
        return
    for path in sorted(reports_dir.glob("*.json")):
        for params in _iter_artifact_combo_params(path, success_only=True):
            yield path, _normalized_report_params(path, params)


def _resolve_report_artifact_paths(raw_paths: list[str]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        for item in str(raw or "").split(","):
            text = item.strip()
            if not text:
                continue
            path = Path(text)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            siblings = [path]
            if path.suffix.lower() == ".json":
                siblings.append(path.with_suffix(".html"))
            elif path.suffix.lower() == ".html":
                siblings.append(path.with_suffix(".json"))
            for candidate in siblings:
                if not candidate.exists():
                    continue
                candidate = candidate.resolve()
                if candidate in seen:
                    continue
                seen.add(candidate)
                resolved.append(candidate)
    return resolved


def _default_train_augs_from_args() -> int:
    if isinstance(DEFAULT_TRAIN_AUGS, list) and DEFAULT_TRAIN_AUGS:
        return int(DEFAULT_TRAIN_AUGS[0])
    return 8


def _default_gradient_accumulation_steps_from_args() -> int:
    if isinstance(DEFAULT_GRADIENT_ACCUMULATION_STEPS, list) and DEFAULT_GRADIENT_ACCUMULATION_STEPS:
        return int(DEFAULT_GRADIENT_ACCUMULATION_STEPS[0])
    return 1


def find_completed_profiles_in_artifacts(
    report_paths: list[Path],
) -> dict[tuple[str, int, str, int, str, int, str, bool, int], list[str]]:
    completed: dict[tuple[str, int, str, int, str, int, str, bool, int], list[str]] = defaultdict(list)
    for report_path in report_paths:
        for params in _iter_artifact_combo_params(report_path, success_only=True):
            normalized = _normalized_report_params(report_path, params)
            learning_rate = normalized.get("training.learning_rate")
            lora_r = normalized.get("training.lora.r")
            lora_alpha = normalized.get("training.lora.alpha")
            gradient_accumulation_steps = normalized.get(
                "training.gradient_accumulation_steps", _default_gradient_accumulation_steps_from_args()
            )
            dfs_min_prob = normalized.get("inference.dfs_min_prob")
            num_guesses = normalized.get("inference.nvarc_notebook_num_guesses")
            selection_algorithm = normalized.get("inference.nvarc_notebook_selection_algorithm")
            rerank_enabled = normalized.get("inference.nvarc_notebook_rerank_enabled")
            train_augs = normalized.get("training.nvarc_notebook_train_augs", _default_train_augs_from_args())
            if (
                learning_rate is None
                or lora_r is None
                or lora_alpha is None
                or gradient_accumulation_steps is None
                or dfs_min_prob is None
                or num_guesses is None
                or selection_algorithm is None
                or rerank_enabled is None
                or train_augs is None
            ):
                continue
            key = _profile_key(
                learning_rate=learning_rate,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                gradient_accumulation_steps=gradient_accumulation_steps,
                dfs_min_prob=dfs_min_prob,
                num_guesses=num_guesses,
                selection_algorithm=selection_algorithm,
                rerank_enabled=rerank_enabled,
                train_augs=train_augs,
            )
            completed[key].append(report_path.name)
    return dict(completed)


def find_duplicate_profiles(
    profiles: list[dict[str, Any]],
    reports_dir: Path,
) -> dict[tuple[str, int, str, int, str, int, str, bool, int], list[str]]:
    planned = {_profile_key_from_profile(profile) for profile in profiles}
    if not planned:
        return {}

    duplicates: dict[tuple[str, int, str, int, str, int, str, bool, int], list[str]] = defaultdict(list)
    for report_path, params in _iter_report_combo_params(reports_dir):
        learning_rate = params.get("training.learning_rate")
        lora_r = params.get("training.lora.r")
        lora_alpha = params.get("training.lora.alpha")
        gradient_accumulation_steps = params.get(
            "training.gradient_accumulation_steps", _default_gradient_accumulation_steps_from_args()
        )
        dfs_min_prob = params.get("inference.dfs_min_prob")
        num_guesses = params.get("inference.nvarc_notebook_num_guesses")
        selection_algorithm = params.get("inference.nvarc_notebook_selection_algorithm")
        rerank_enabled = params.get("inference.nvarc_notebook_rerank_enabled")
        train_augs = params.get("training.nvarc_notebook_train_augs")
        if (
            learning_rate is None
            or lora_r is None
            or lora_alpha is None
            or gradient_accumulation_steps is None
            or dfs_min_prob is None
            or num_guesses is None
            or selection_algorithm is None
            or rerank_enabled is None
            or train_augs is None
        ):
            continue
        key = _profile_key(
            learning_rate=learning_rate,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            gradient_accumulation_steps=gradient_accumulation_steps,
            dfs_min_prob=dfs_min_prob,
            num_guesses=num_guesses,
            selection_algorithm=selection_algorithm,
            rerank_enabled=rerank_enabled,
            train_augs=train_augs,
        )
        if key not in planned:
            continue
        duplicates[key].append(report_path.name)
    return dict(duplicates)


ARGS, UNKNOWN = _build_parser().parse_known_args()
try:
    DEFAULT_LEARNING_RATES = _parse_float_list(ARGS.learning_rates)
    DEFAULT_TRAIN_AUGS = _parse_int_list(ARGS.train_augs)
    DEFAULT_GRADIENT_ACCUMULATION_STEPS = _parse_int_list(ARGS.gradient_accumulation_steps)
except ValueError as exc:
    raise SystemExit(str(exc))
SELECTED_TASK_IDS, TASK_ID_SOURCE, TASK_DATA_PATH = resolve_test_mode_task_ids(ARGS.task_ids)

os.environ["MODEL_CONFIG_MODULES"] = "nvarc_qwen3_4b"
os.environ["TEST_MODE"] = "true"
os.environ["TEST_MODE_TASK_IDS"] = ",".join(SELECTED_TASK_IDS)
os.environ["TEST_MODE_NUM_TASKS"] = str(len(SELECTED_TASK_IDS) if TASK_ID_SOURCE != "sampled" else ARGS.num_tasks)
os.environ["TEST_MODE_SAMPLE_SEED"] = str(ARGS.sample_seed)
os.environ["TEST_MODE_TTT_ITEMS"] = str(ARGS.ttt_items)
os.environ["TEST_MODE_INFERENCE_ITEMS"] = str(ARGS.inference_items)

from src.modules import config as CFG
from src import main_implicit_grid_search as runner
from src.modules.config.grid_search import GRID_ZIP_KEY


def _value_or_list(values: list[Any]) -> Any:
    return values[0] if len(values) == 1 else values


def _select_profiles(
    args: argparse.Namespace,
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, int, str, int, str, int, str, bool, int], list[str]],
    list[Path],
    dict[tuple[str, int, str, int, str, int, str, bool, int], list[str]],
]:
    learning_rates = _parse_float_list(args.learning_rates)
    train_augs = _parse_int_list(args.train_augs)
    gradient_accumulation_steps = _parse_int_list(args.gradient_accumulation_steps)
    profiles = _build_joint_profiles(
        learning_rates=learning_rates, train_augs=train_augs, gradient_accumulation_steps=gradient_accumulation_steps
    )
    resume_artifacts = _resolve_report_artifact_paths(args.resume_report)
    if args.resume_report and not resume_artifacts:
        raise SystemExit(
            "Resume report path(s) did not resolve to any existing JSON/HTML artifacts. "
            "Check --resume-report."
        )
    completed = find_completed_profiles_in_artifacts(resume_artifacts)
    if completed:
        profiles = [profile for profile in profiles if _profile_key_from_profile(profile) not in completed]

    reports_dir = _reports_dir(args.reports_dir)
    duplicates = find_duplicate_profiles(profiles, reports_dir)
    if duplicates and not args.allow_repeats:
        profiles = [profile for profile in profiles if _profile_key_from_profile(profile) not in duplicates]

    if args.max_combinations is not None:
        profiles = profiles[: args.max_combinations]
    return profiles, completed, resume_artifacts, duplicates


def setup_grid(args: argparse.Namespace, profiles: list[dict[str, Any]] | None = None) -> None:
    if profiles is None:
        learning_rates = _parse_float_list(args.learning_rates)
        train_augs = _parse_int_list(args.train_augs)
        gradient_accumulation_steps = _parse_int_list(args.gradient_accumulation_steps)
        profiles = _build_joint_profiles(
            learning_rates=learning_rates, train_augs=train_augs, gradient_accumulation_steps=gradient_accumulation_steps
        )
        if args.max_combinations is not None:
            profiles = profiles[: args.max_combinations]
    if not profiles:
        return

    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up joint train+inference grid for model: {model_path}")
        general = settings.get("general", {})
        training = settings.get("training", {})
        inference = settings.get("inference", {})
        if not isinstance(general, dict):
            general = {}
        if not isinstance(training, dict):
            training = {}
        if not isinstance(inference, dict):
            inference = {}

        lora = training.get("lora", {})
        if not isinstance(lora, dict):
            lora = {}

        max_generation_length = int(
            inference.get("max_generation_length")
            or general.get("max_generation_length")
            or general.get("max_target_length")
            or 931
        )
        max_seq_length = max(int(args.max_seq_length), max_generation_length + 1)
        max_input_length = max(256, max_seq_length - max_generation_length)

        general["use_notebook_runner"] = True
        general["max_length"] = max_seq_length
        general["max_input_length"] = max_input_length
        general["enable_embed_lora"] = False

        training["task_group_size"] = 1
        training["self_ensemble_count"] = 1
        training["nvarc_use_notebook_aug_counts"] = True
        training["nvarc_notebook_train_augs"] = _value_or_list([profile["train_augs"] for profile in profiles])
        training["gradient_accumulation_steps"] = _value_or_list(
            [profile["gradient_accumulation_steps"] for profile in profiles]
        )
        training["learning_rate"] = _value_or_list([profile["learning_rate"] for profile in profiles])
        training["gradient_checkpointing"] = True
        training["use_bf16"] = False
        training["use_fp16"] = False
        training["optimizer"] = "adamw_torch"
        training["max_length"] = max_seq_length

        lora["enabled"] = True
        lora["r"] = _value_or_list([profile["lora_r"] for profile in profiles])
        lora["alpha"] = _value_or_list([profile["lora_alpha"] for profile in profiles])
        training["lora"] = lora

        inference["nvarc_use_notebook_aug_counts"] = True
        inference["nvarc_notebook_eval_augs"] = int(args.eval_augs)
        inference["dfs_min_prob"] = _value_or_list([profile["dfs_min_prob"] for profile in profiles])
        inference["nvarc_notebook_num_guesses"] = _value_or_list([profile["num_guesses"] for profile in profiles])
        inference["nvarc_notebook_selection_algorithm"] = _value_or_list(
            [profile["selection_algorithm"] for profile in profiles]
        )
        inference["nvarc_notebook_rerank_enabled"] = _value_or_list(
            [profile["rerank_enabled"] for profile in profiles]
        )
        inference["disable_unsloth_import"] = False
        inference["max_length"] = max_seq_length

        settings[GRID_ZIP_KEY] = [
            [
                "training.learning_rate",
                "training.lora.r",
                "training.lora.alpha",
                "training.gradient_accumulation_steps",
                "inference.dfs_min_prob",
                "inference.nvarc_notebook_num_guesses",
                "inference.nvarc_notebook_selection_algorithm",
                "inference.nvarc_notebook_rerank_enabled",
                "training.nvarc_notebook_train_augs",
            ]
        ]

        settings["general"] = general
        settings["training"] = training
        settings["inference"] = inference
        CFG.MODEL_SETTINGS[model_path] = settings


def _combo_label(combo: dict[str, Any]) -> str:
    params = combo.get("parameters_used", {}) if isinstance(combo, dict) else {}
    if not isinstance(params, dict):
        return "joint_profile"
    learning_rate = params.get("training.learning_rate")
    lora_r = params.get("training.lora.r")
    lora_alpha = params.get("training.lora.alpha")
    gradient_accumulation_steps = params.get("training.gradient_accumulation_steps")
    dfs_min_prob = params.get("inference.dfs_min_prob")
    num_guesses = params.get("inference.nvarc_notebook_num_guesses")
    selection_algorithm = params.get("inference.nvarc_notebook_selection_algorithm")
    rerank_enabled = params.get("inference.nvarc_notebook_rerank_enabled")
    train_augs = params.get("training.nvarc_notebook_train_augs")
    if (
        learning_rate is None
        or lora_r is None
        or lora_alpha is None
        or gradient_accumulation_steps is None
        or dfs_min_prob is None
        or num_guesses is None
        or selection_algorithm is None
        or rerank_enabled is None
        or train_augs is None
    ):
        return "joint_profile"
    return (
        f"lr{_norm_float(learning_rate)}_r{int(lora_r)}_a{_norm_float(lora_alpha)}_"
        f"grad{int(gradient_accumulation_steps)}_"
        f"p{_norm_float(dfs_min_prob)}_g{int(num_guesses)}_"
        f"{_selection_name(selection_algorithm)}_rerank{int(_boolish(rerank_enabled, True))}_"
        f"augs{int(train_augs)}"
    )


def _build_joint_profiles(
    *,
    learning_rates: list[float],
    train_augs: list[int],
    gradient_accumulation_steps: list[int],
) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for base in JOINT_BASE_PROFILES:
        for lr in learning_rates:
            for ttt_augs in train_augs:
                for grad_steps in gradient_accumulation_steps:
                    profile = dict(base)
                    profile["learning_rate"] = lr
                    profile["train_augs"] = int(ttt_augs)
                    profile["gradient_accumulation_steps"] = int(grad_steps)
                    profile["name"] = (
                        f"{base['name']}_lr{_norm_float(lr)}_aug{ttt_augs}_grad{grad_steps}"
                    )
                    profiles.append(profile)
    return profiles


def main() -> None:
    args = ARGS
    profiles, completed, resume_artifacts, duplicates = _select_profiles(args)

    print("NVARC Qwen Single-Task Joint Train+Inference Sweep")
    print("=" * 76)
    if TASK_ID_SOURCE == "explicit":
        print(f"Task IDs: explicit ({len(SELECTED_TASK_IDS)} task keys)")
    else:
        print(
            "Task IDs: ARC 1.5 hard cluster "
            f"({len(SELECTED_TASK_IDS)} expanded task keys from "
            f"{len(_parse_task_id_list(DEFAULT_HARD_TASK_IDS))} base challenge IDs)"
        )
    print(f"Resolved data path: {TASK_DATA_PATH}")
    if len(SELECTED_TASK_IDS) <= 40:
        print(f"Resolved task keys: {','.join(SELECTED_TASK_IDS)}")
    print(
        "Test-mode overrides: "
        f"num_tasks={args.num_tasks}, sample_seed={args.sample_seed}, "
        f"ttt_items={args.ttt_items}, inference_items={args.inference_items}, "
        f"train_augs={args.train_augs}, grad_accum_steps={args.gradient_accumulation_steps}, eval_augs={args.eval_augs}, "
        f"max_seq_length={args.max_seq_length}"
    )
    if completed:
        print(
            "Resume mode: "
            f"skipping {len(completed)} completed combination(s) recovered from "
            f"{', '.join(path.name for path in resume_artifacts)}"
        )
        for key, source_files in sorted(completed.items()):
            lr, lora_r, lora_alpha, grad_steps, dfs_min_prob, num_guesses, selection_algorithm, rerank_enabled, train_augs = key
            print(
                f"  completed lr={lr}, r={lora_r}, alpha={lora_alpha}, dfs_min_prob={dfs_min_prob}, "
                f"num_guesses={num_guesses}, grad_acc={grad_steps}, selection={selection_algorithm}, "
                f"rerank={int(rerank_enabled)}, train_augs={train_augs}, "
                f"from {', '.join(sorted(set(source_files)))}"
            )
    if duplicates:
        message = "Found" if args.allow_repeats else "Skipping"
        print(f"{message} {len(duplicates)} already-covered joint baseline combination(s) in {_reports_dir(args.reports_dir)}:")
        for key, file_names in sorted(duplicates.items()):
            lr, lora_r, lora_alpha, grad_steps, dfs_min_prob, num_guesses, selection_algorithm, rerank_enabled, train_augs = key
            print(
                f"  lr={lr}, r={lora_r}, alpha={lora_alpha}, dfs_min_prob={dfs_min_prob}, "
                f"num_guesses={num_guesses}, grad_acc={grad_steps}, selection={selection_algorithm}, rerank={int(rerank_enabled)}, "
                f"train_augs={train_augs}, "
                f"already appears in: {', '.join(sorted(set(file_names)))}"
            )
    print("Profiles to run:")
    for profile in profiles:
        print(
            f"  {profile['name']}: lr={profile['learning_rate']:.0e}, r={profile['lora_r']}, "
            f"alpha={int(profile['lora_alpha'])}, dfs_min_prob={profile['dfs_min_prob']:.2f}, "
            f"num_guesses={profile['num_guesses']}, selection={profile['selection_algorithm']}, "
            f"rerank={int(profile['rerank_enabled'])}, grad_acc={profile['gradient_accumulation_steps']}, "
            f"train_augs={profile['train_augs']}"
        )
    if not profiles:
        print("\nNo remaining joint combinations to run.")
        return

    setup_grid(args, profiles)

    from src.modules.config import expand_model_configurations

    combos = expand_model_configurations(CFG.MODEL_SETTINGS)
    if args.max_combinations is not None:
        combos = combos[: args.max_combinations]

    print(f"Detected {len(combos)} combinations.")
    for combo in combos:
        label = _combo_label(combo)
        print(f"  Combination {combo['combination_id']} ({label}): {combo['parameters_used']}")

    if args.dry_run:
        print("\nDry run complete. No runs executed.")
        return

    print("\nStarting joint train+inference sweep...")
    sys.argv = [sys.argv[0]] + UNKNOWN
    sys.argv.extend(
        [
            "--report-prefix",
            args.report_prefix,
            "--title",
            args.title,
            "--repeat",
            str(args.repeat),
            "--run-title",
            args.run_title,
        ]
    )
    if args.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(args.max_combinations)])
    runner.main()


if __name__ == "__main__":
    main()
