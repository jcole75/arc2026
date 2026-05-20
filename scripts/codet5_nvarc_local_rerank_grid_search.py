#!/usr/bin/env python3
"""Grid search for legacy-prompt CODET5 NVARC rerank ablation."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read_env_fallback(env_name: str, default: int) -> int:
    """Resolve an integer env value from process env, then from project .env."""
    raw = os.environ.get(env_name)
    if raw is not None:
        try:
            return int(raw)
        except Exception:
            pass

    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return default
    try:
        for raw_line in env_file.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() != env_name:
                continue
            cleaned = value.split("#", 1)[0].strip().strip().strip('"').strip("'")
            try:
                return int(cleaned)
            except Exception:
                return default
    except Exception:
        return default
    return default


def _parse_model_modules(raw: str) -> list[str]:
    values = [item.strip() for item in str(raw).split(",") if item.strip()]
    if not values:
        return ["codet5_small", "codet5_large"]

    normalized: list[str] = []
    for item in values:
        if item in {"small", "codet5_small", "codet5-small"}:
            normalized.append("codet5_small")
        elif item in {"large", "codet5_large", "codet5-large"}:
            normalized.append("codet5_large")
        else:
            normalized.append(item)

    if not normalized:
        raise ValueError("No valid model config modules were provided.")

    seen: set[str] = set()
    deduped: list[str] = []
    for item in normalized:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def _parse_csv_values(raw: str) -> list[str]:
    values = [item.strip() for item in str(raw).split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one non-empty value.")
    return values


def _parse_generation_modes(raw: str) -> list[str]:
    aliases = {
        "normal": "standard",
        "standard": "standard",
        "beam": "standard",
        "dfs": "nvarc_notebook_dfs",
        "nvarc_dfs": "nvarc_notebook_dfs",
        "nvarc_notebook_dfs": "nvarc_notebook_dfs",
    }
    normalized: list[str] = []
    for token in _parse_csv_values(raw):
        mapped = aliases.get(token.lower())
        if mapped is None:
            raise ValueError(
                "Unsupported generation mode '{token}'. "
                "Supported aliases: normal, standard, beam, dfs, nvarc_dfs, nvarc_notebook_dfs."
            )
        if mapped not in normalized:
            normalized.append(mapped)
    return normalized


def _parse_selection_algorithms(raw: str) -> list[str]:
    allowed = {"score_kgmon", "score_full_probmul_3", "score_beam_only_probmul_3"}
    normalized: list[str] = []
    for token in _parse_csv_values(raw):
        value = token.strip().lower()
        if value not in allowed:
            raise ValueError(
                "Unsupported selection algorithm "
                f"'{token}'. Supported: score_kgmon, score_full_probmul_3, score_beam_only_probmul_3."
            )
        if value not in normalized:
            normalized.append(value)
    return normalized


def _parse_bool_list(raw: str) -> list[bool]:
    aliases = {
        "1": True,
        "true": True,
        "yes": True,
        "on": True,
        "enabled": True,
        "rerank": True,
        "0": False,
        "false": False,
        "no": False,
        "off": False,
        "disabled": False,
        "baseline": False,
    }
    values: list[bool] = []
    for token in _parse_csv_values(raw):
        key = token.strip().lower()
        if key not in aliases:
            raise ValueError(
                f"Unsupported rerank-enabled value '{token}'. "
                "Supported aliases include false,true, baseline, rerank."
            )
        value = aliases[key]
        if value not in values:
            values.append(value)
    return values


def _parse_rerank_score_modes(raw: str) -> list[str]:
    if raw is None or not str(raw).strip():
        return []
    aliases = {
        "full": "full",
        "score": "full",
        "rescore": "full",
        "generation": "generation",
        "generated": "generation",
        "beam": "generation",
        "fast": "generation",
        "none": "none",
        "off": "none",
        "disabled": "none",
    }
    values: list[str] = []
    for token in _parse_csv_values(raw):
        mapped = aliases.get(token.strip().lower())
        if mapped is None:
            raise ValueError(
                f"Unsupported rerank score mode '{token}'. "
                "Supported: full, generation, none."
            )
        if mapped not in values:
            values.append(mapped)
    return values


def _model_label(module_name: str) -> str:
    return str(module_name).rsplit(".", 1)[-1]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Legacy CODET5 nvarc rerank ablation (with/without KGmon)")
    parser.add_argument("--dry-run", action="store_true", help="List combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat each combination")
    parser.add_argument(
        "--models",
        default="codet5_small,codet5_large",
        help="Comma-separated model config modules. Aliases: small, large.",
    )
    parser.add_argument(
        "--selection-algorithms",
        default="score_kgmon",
        help="Comma-separated NVARC rerank selection algorithms to sweep.",
    )
    parser.add_argument(
        "--generation-modes",
        default="nvarc_notebook_dfs",
        help=(
            "Comma-separated generation modes to sweep. "
            "Supported aliases: normal, standard, beam, dfs, nvarc_dfs, nvarc_notebook_dfs."
        ),
    )
    parser.add_argument("--num-guesses", type=int, default=2, help="nvarc_notebook_num_guesses")
    parser.add_argument("--rerank-candidates", type=int, default=4, help="nvarc_notebook_rerank_candidates")
    parser.add_argument(
        "--emit-candidates",
        type=int,
        default=None,
        help="nvarc_notebook_rerank_emit_candidates; 0 emits all ranked candidates.",
    )
    parser.add_argument(
        "--rerank-enabled-values",
        default="false,true",
        help="Comma-separated rerank enabled states to run. Aliases: false,true, baseline, rerank.",
    )
    parser.add_argument(
        "--rerank-score-modes",
        default="",
        help="Optional comma-separated nvarc_notebook_rerank_score_mode values: full,generation,none.",
    )
    parser.add_argument("--dfs-min-prob", type=float, default=0.20, help="dfs_min_prob used by nvarc_notebook_dfs")
    parser.add_argument(
        "--report-prefix",
        default="codet5_local_rerank_grid_search_report",
        help="Base filename for emitted reports",
    )
    parser.add_argument(
        "--title",
        default="CodeT5 Legacy Prompt: NVARC Rerank Ablation",
        help="Report title for the implicit grid summary",
    )
    parser.add_argument(
        "--run-title",
        default="CodeT5 {model} {combo_id}",
        help="Runner run-title template (supports {combo_id}, {run_index}, {repeat_index}, etc.)",
    )
    parser.add_argument(
        "--resume-report",
        default=None,
        help="Implicit-grid report JSON path to replay rows from.",
    )
    parser.add_argument(
        "--resume-last",
        type=int,
        default=None,
        help="Replay only the last N rows from --resume-report.",
    )
    parser.add_argument(
        "--resume-run-ids",
        default=None,
        help="Comma-separated source run_id values to replay from --resume-report.",
    )
    parser.add_argument(
        "--resume-status",
        default=None,
        help="Comma-separated statuses to include when replaying rows (e.g. failed).",
    )
    parser.add_argument(
        "--resume-base-combination-ids",
        default=None,
        help="Comma-separated base_combination_id values from source report to replay.",
    )
    parser.add_argument(
        "--resume-parameter-filters",
        default=None,
        help="Comma-separated key=value filters for rows in --resume-report (e.g. ensembling.use_distinct_ensemble_items=False).",
    )
    parser.add_argument(
        "--resume-indices",
        default=None,
        help=(
            "Comma-separated zero-based row indices from the source report to replay. "
            "Useful for repeating specific rows."
        ),
    )
    parser.add_argument("--test-mode", action="store_true", help="Enable TEST_MODE for a light run")
    parser.add_argument("--num-tasks", type=int, default=20, help="TEST_MODE_NUM_TASKS override")
    parser.add_argument("--sample-seed", type=int, default=42, help="TEST_MODE_SAMPLE_SEED override")
    parser.add_argument(
        "--ttt-items",
        type=int,
        default=None,
        help=f"TEST_MODE_TTT_ITEMS override [default from env: {_read_env_fallback('TEST_MODE_TTT_ITEMS', 200)}]",
    )
    parser.add_argument(
        "--inference-items",
        type=int,
        default=None,
        help=(
            "TEST_MODE_INFERENCE_ITEMS override "
            f"[default from env: {_read_env_fallback('TEST_MODE_INFERENCE_ITEMS', 200)}]"
        ),
    )
    parser.add_argument("--task-ids", default="", help="Optional comma-separated test task ids")
    return parser


ARGS, UNKNOWN = _build_parser().parse_known_args()


def _apply_test_mode_flags() -> None:
    if ARGS.test_mode:
        os.environ["TEST_MODE"] = "true"
        os.environ["TEST_MODE_NUM_TASKS"] = str(ARGS.num_tasks)
        os.environ["TEST_MODE_SAMPLE_SEED"] = str(ARGS.sample_seed)
        if ARGS.ttt_items is not None:
            os.environ["TEST_MODE_TTT_ITEMS"] = str(ARGS.ttt_items)
        if ARGS.inference_items is not None:
            os.environ["TEST_MODE_INFERENCE_ITEMS"] = str(ARGS.inference_items)
        if ARGS.task_ids.strip():
            os.environ["TEST_MODE_TASK_IDS"] = ARGS.task_ids.strip()
        else:
            os.environ.pop("TEST_MODE_TASK_IDS", None)
    else:
        for key in [
            "TEST_MODE",
            "TEST_MODE_NUM_TASKS",
            "TEST_MODE_SAMPLE_SEED",
            "TEST_MODE_TTT_ITEMS",
            "TEST_MODE_INFERENCE_ITEMS",
            "TEST_MODE_TASK_IDS",
        ]:
            os.environ.pop(key, None)


def _apply_legacy_env() -> None:
    os.environ["CODET5_GENERATION_MODE"] = "nvarc_notebook_dfs"
    os.environ["CODET5_PROMPT_FORMAT"] = "legacy"
    os.environ.pop("NVARC_USE_NOTEBOOK_RUNNER", None)


def _build_grid(cfg) -> None:
    for model_path, settings in cfg.MODEL_SETTINGS.items():
        general = settings.get("general", {})
        training = settings.get("training", {})
        inference = settings.get("inference", {})

        general["prompt_format"] = "legacy"
        general["use_notebook_runner"] = False
        training["nvarc_use_notebook_aug_counts"] = False

        generation_modes = _parse_generation_modes(ARGS.generation_modes)
        selection_algorithms = _parse_selection_algorithms(ARGS.selection_algorithms)
        rerank_enabled_values = _parse_bool_list(ARGS.rerank_enabled_values)
        rerank_score_modes = _parse_rerank_score_modes(ARGS.rerank_score_modes)

        inference["generation_mode"] = generation_modes[0] if len(generation_modes) == 1 else generation_modes
        inference["dfs_min_prob"] = float(ARGS.dfs_min_prob)
        inference["nvarc_notebook_rerank_enabled"] = rerank_enabled_values
        inference["nvarc_notebook_num_guesses"] = max(1, int(ARGS.num_guesses))
        inference["nvarc_notebook_rerank_candidates"] = max(1, int(ARGS.rerank_candidates))
        if ARGS.emit_candidates is not None:
            inference["nvarc_notebook_rerank_emit_candidates"] = max(0, int(ARGS.emit_candidates))
        inference["nvarc_notebook_selection_algorithm"] = (
            selection_algorithms[0] if len(selection_algorithms) == 1 else selection_algorithms
        )
        if rerank_score_modes:
            inference["nvarc_notebook_rerank_score_mode"] = (
                rerank_score_modes[0] if len(rerank_score_modes) == 1 else rerank_score_modes
            )

        settings["general"] = general
        settings["training"] = training
        settings["inference"] = inference
        cfg.MODEL_SETTINGS[model_path] = settings


def _combo_label(parameters_used: dict[str, object]) -> str:
    default_modes = _parse_generation_modes(ARGS.generation_modes)
    generation_mode = parameters_used.get(
        "inference.generation_mode",
        default_modes[0] if len(default_modes) == 1 else ",".join(default_modes),
    )
    if generation_mode in {"standard", "beam"}:
        mode = "normal"
    elif generation_mode in {"dfs", "nvarc_notebook_dfs"}:
        mode = "dfs"
    else:
        mode = str(generation_mode)

    algorithm = str(
        parameters_used.get(
            "inference.nvarc_notebook_selection_algorithm",
            _parse_selection_algorithms(ARGS.selection_algorithms)[0],
        )
    )
    if algorithm.startswith("score_kgmon"):
        short_algo = "kgmon"
    elif "full_probmul" in algorithm:
        short_algo = "probmul"
    elif "beam_only_probmul" in algorithm:
        short_algo = "beam_probmul"
    else:
        short_algo = algorithm

    if bool(parameters_used.get("inference.nvarc_notebook_rerank_enabled", False)):
        default_score_modes = _parse_rerank_score_modes(ARGS.rerank_score_modes)
        score_mode = parameters_used.get(
            "inference.nvarc_notebook_rerank_score_mode",
            default_score_modes[0] if len(default_score_modes) == 1 else None,
        )
        score_suffix = f"_{score_mode}" if score_mode else ""
        return f"{mode}|{short_algo}{score_suffix}_rerank"
    return "without_kgmon_rerank"


def _run_single_model(model_module: str) -> None:
    os.environ["MODEL_CONFIG_MODULES"] = model_module
    # Explicit per-model sweep runs should not inherit stale MODEL_PATHS from a prior iteration.
    os.environ.pop("MODEL_PATHS", None)
    os.environ["MODEL_CONFIG_MODULES"] = model_module
    _apply_legacy_env()
    _apply_test_mode_flags()

    import src.modules.config.models as cfg_models
    from src.modules import config as cfg
    from src import main_implicit_grid_search as runner

    cfg_models = importlib.reload(cfg_models)
    cfg = importlib.reload(cfg)
    runner = importlib.reload(runner)
    _build_grid(cfg)

    if not cfg.MODEL_PATHS:
        raise RuntimeError(
            f"No model paths resolved for model config module {model_module}. "
            "Set MODEL_CONFIG_MODULES explicitly and verify model config imports correctly."
        )

    # Ensure subsequent modules (including run logger parsing) see the same model path.
    os.environ["MODEL_PATHS"] = ",".join(str(path) for path in cfg.MODEL_PATHS)
    model_label = _model_label(model_module)
    model_path_label = os.path.basename(cfg.MODEL_PATHS[0])
    if model_label.replace("_", "").replace("-", "") != model_path_label.replace("_", "").replace("-", ""):
        # Keep legacy label when explicit alias requested, but include actual path to reduce ambiguity.
        model_label = f"{model_label}:{model_path_label}"
    print(
        f"\n🚀 CodeT5 Legacy Rerank Grid Search ({model_label})"
        f"\n→ Active MODEL_PATHS={cfg.MODEL_PATHS}"
    )

    print("=" * 72)

    combos = cfg.expand_model_configurations(cfg.MODEL_SETTINGS)
    if ARGS.max_combinations is not None:
        combos = combos[: ARGS.max_combinations]

    print(f"📊 Detected {len(combos)} combinations.")
    for combo in combos:
        print(f"  Combination {combo['combination_id']} ({_combo_label(combo['parameters_used'])}): {combo['parameters_used']}")

    if ARGS.dry_run:
        print("\n✅ Dry run complete. No runs executed.")
        return

    model_label = _model_label(model_module)
    run_model_label = _model_label(model_module)
    sys.argv = [sys.argv[0]] + UNKNOWN
    sys.argv.extend(
        [
            "--report-prefix",
            f"{ARGS.report_prefix}_{model_label}",
            "--title",
            ARGS.title,
            "--repeat",
            str(ARGS.repeat),
            "--run-title",
            ARGS.run_title.replace("{model}", run_model_label),
        ]
    )
    if ARGS.resume_report is not None:
        sys.argv.extend(["--resume-report", ARGS.resume_report])
    if ARGS.resume_last is not None:
        sys.argv.extend(["--resume-last", str(ARGS.resume_last)])
    if ARGS.resume_run_ids is not None:
        sys.argv.extend(["--resume-run-ids", ARGS.resume_run_ids])
    if ARGS.resume_status is not None:
        sys.argv.extend(["--resume-status", ARGS.resume_status])
    if ARGS.resume_base_combination_ids is not None:
        sys.argv.extend(["--resume-base-combination-ids", ARGS.resume_base_combination_ids])
    if ARGS.resume_parameter_filters is not None:
        sys.argv.extend(["--resume-parameter-filters", ARGS.resume_parameter_filters])
    if ARGS.resume_indices is not None:
        sys.argv.extend(["--resume-indices", ARGS.resume_indices])
    if ARGS.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(ARGS.max_combinations)])

    runner.main()


def main() -> None:
    model_modules = _parse_model_modules(ARGS.models)
    print("Model modules:")
    for model_module in model_modules:
        print(f"  - {model_module}")

    for model_module in model_modules:
        _run_single_model(model_module)


if __name__ == "__main__":
    main()
