from __future__ import annotations

import os
from pathlib import Path


def _get_env_value(name: str) -> str | None:
    """Return environment value from os.environ or .env (via env._ENV) if present."""
    # Deferred import to avoid cycles
    try:
        from .env import _ENV as env_values  # type: ignore
    except Exception:
        env_values = {}
    value = os.environ.get(name, None)
    if value is None:
        value = env_values.get(name)
    if isinstance(value, str):
        value = value.strip()
    return value or None


def _get_kaggle_dataset_owner() -> str:
    return (_get_env_value("ARC_KAGGLE_DATASET_OWNER") or _get_env_value("KAGGLE_USERNAME") or "jcole75").strip()


def _is_trueish(value: str | None) -> bool:
    return bool(value and value.strip().lower() in {"true", "1", "yes", "t", "y", "on"})


def _is_falseish(value: str | None) -> bool:
    return bool(value and value.strip().lower() in {"false", "0", "no", "f", "n", "off"})


def is_kaggle_test_mode_enabled() -> bool:
    """True for editor/smoke runs; False for full competition submissions."""
    rerun = os.environ.get("KAGGLE_IS_COMPETITION_RERUN")
    if rerun is not None and str(rerun).strip():
        if _is_trueish(str(rerun)):
            return False
        if _is_falseish(str(rerun)):
            return True

    explicit = os.environ.get("TEST_MODE")
    if explicit is not None and str(explicit).strip():
        text = str(explicit).strip().lower()
        if _is_trueish(text):
            return True
        if _is_falseish(text):
            return False

    # Kaggle visible/editor runs do not set KAGGLE_IS_COMPETITION_RERUN. Keep
    # those on the public evaluation split unless the hidden rerun flag is true.
    return True


def is_kaggle_competition_rerun() -> bool:
    return _is_trueish(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))


def _kaggle_candidates_for_dataset(slug: str, relative_path: str) -> list[str]:
    owner = _get_kaggle_dataset_owner()
    return [
        f"/kaggle/input/{slug}/{relative_path}",
        f"/kaggle/input/datasets/{owner}/{slug}/{relative_path}",
    ]


def _kaggle_candidates_for_competition(slug: str, relative_path: str) -> list[str]:
    return [
        f"/kaggle/input/{slug}/{relative_path}",
        f"/kaggle/input/competitions/{slug}/{relative_path}",
    ]


ARC_CHALLENGE_FILENAMES = (
    "arc-agi_evaluation_challenges.json",
    "challenges.json",
    "arc-agi_test_challenges.json",
    "arc-agi_training_challenges.json",
)


def resolve_kaggle_input_path(path: str) -> str:
    if not path.startswith("/kaggle/input/") or os.path.exists(path):
        return path
    rel = path.removeprefix("/kaggle/input/")
    if "/" not in rel:
        return path
    if rel.startswith("datasets/"):
        dataset_rel = rel.removeprefix("datasets/")
        parts = dataset_rel.split("/", 2)
        if len(parts) >= 2:
            _owner, slug = parts[:2]
            suffix = parts[2] if len(parts) > 2 else ""
            candidates = [
                f"/kaggle/input/{slug}/{suffix}".rstrip("/"),
                path,
            ]
            for candidate in candidates:
                if os.path.exists(candidate):
                    return candidate
            return candidates[0]
    slug, suffix = rel.split("/", 1)
    candidates = [
        f"/kaggle/input/competitions/{slug}/{suffix}",
        f"/kaggle/input/datasets/{_get_kaggle_dataset_owner()}/{slug}/{suffix}",
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return path


def resolve_arc_challenges_path(path: str) -> str:
    """Resolve a file or mounted dataset directory to an ARC challenges JSON."""
    resolved = resolve_kaggle_input_path(str(path).strip())
    if not resolved:
        return resolved
    if resolved.endswith(".json"):
        return resolved

    base = Path(resolved)
    candidates = [base / filename for filename in ARC_CHALLENGE_FILENAMES]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    # Kaggle paths may not exist during local export/tests. Return the expected
    # mounted challenge file rather than the bare directory so downstream
    # solution-path derivation still works once the dataset is attached.
    return str(candidates[0])


def get_data_path() -> str:
    """Resolve the ARC data path with sensible overrides.

    Priority:
    1) `ARC_DATA_PATH` env var (or `DATA_PATH`) if set and non-empty
    2) Known Kaggle competition/dataset defaults, preferring ARC Prize 2026
    3) Local repo data file if present
    4) Fallback to bundled test data: `<project_root>/src/tests/test_data.json`
    """
    # 1) Explicit env overrides
    for key in ("ARC_DATA_PATH", "DATA_PATH"):
        env_path = _get_env_value(key)
        if env_path:
            return resolve_arc_challenges_path(env_path)

    # 2) Kaggle paths (only if they exist; harmless on local)
    kaggle_candidates = []
    if is_kaggle_competition_rerun():
        kaggle_candidates.extend(_kaggle_candidates_for_competition("arc-prize-2026-arc-agi-2", "arc-agi_test_challenges.json"))
        kaggle_candidates.extend(_kaggle_candidates_for_competition("arc-prize-2025", "arc-agi_test_challenges.json"))
    else:
        kaggle_candidates.extend(_kaggle_candidates_for_competition("arc-prize-2026-arc-agi-2", "arc-agi_evaluation_challenges.json"))
        kaggle_candidates.extend(_kaggle_candidates_for_competition("arc-prize-2025", "arc-agi_evaluation_challenges.json"))

    kaggle_candidates.extend(
        [
            *_kaggle_candidates_for_competition("arc-prize-2026-arc-agi-2", "arc-agi_test_challenges.json"),
            *_kaggle_candidates_for_competition("arc-prize-2026-arc-agi-2", "arc-agi_evaluation_challenges.json"),
            *_kaggle_candidates_for_competition("arc-prize-2026-arc-agi-2", "arc-agi_training_challenges.json"),
            *_kaggle_candidates_for_competition("arc-prize-2025", "arc-agi_test_challenges.json"),
            *_kaggle_candidates_for_competition("arc-prize-2025", "arc-agi_evaluation_challenges.json"),
            *_kaggle_candidates_for_competition("arc-prize-2025", "arc-agi_training_challenges.json"),
            *_kaggle_candidates_for_dataset("arc-1-5-json", "challenges.json"),
        ]
    )
    for kaggle_default in kaggle_candidates:
        if os.path.exists(kaggle_default):
            return kaggle_default

    # 3) Local files shipped with repo
    local_candidates = [
        "./data/arc-agi-1-5_challenges.json",
        "./data/arc-agi-2_training_challenges.json",
        "./data/arc-agi-2_evaluation_challenges.json",
        "./data/arc-agi-1_training_challenges.json",
        "./data/arc-agi-1_evaluation_challenges.json",
    ]
    for local_repo_path in local_candidates:
        if os.path.exists(local_repo_path):
            return local_repo_path

    # 4) Final fallback: bundled sample tasks for smoke tests
    project_root = Path(__file__).resolve().parents[3]
    return str(project_root / "data" / "sample_tasks.json")


DATA_PATH = get_data_path()
RELOAD_PATH = _get_env_value("RELOAD_PATH") or "./model_fine_tuned"
SUBMISSION_PATH = "submission.json"
TRAIN_DATA_DISK_PATH = "train_dataset_prepared"
