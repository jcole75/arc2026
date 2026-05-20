#!/usr/bin/env python3
"""Build the local NVARC mutated-plus-MindsAI dataset."""

from __future__ import annotations

import argparse
import concurrent.futures
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import importlib
import json
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TextIO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_nvarc_task_pretraining import build_pretraining_jsonl  # noqa: E402


DEFAULT_WORK_ROOT = Path("/media/jcole75/8T/1aaa-2026-arc-data/work/generated_task_datasets")
DEFAULT_BASE_TASKS = DEFAULT_WORK_ROOT / "nvarc_evalmix_100k_v1" / "tasks.jsonl"
DEFAULT_SYMBOLIC_TASKS = DEFAULT_WORK_ROOT / "nvarc_evalmix_offspring_100k_v1" / "symbolic" / "tasks.jsonl"
DEFAULT_CODE_TASKS = DEFAULT_WORK_ROOT / "nvarc_evalmix_offspring_100k_v1" / "code" / "tasks.jsonl"
DEFAULT_REARC_EVAL_DIR = Path(
    "/home/jcole75/arc_our_submissions_and_related_experiments_cleaned/michod/re_arc_eval"
)
DEFAULT_ARC15_DIR = Path(
    "/home/jcole75/arc_our_submissions_and_related_experiments_cleaned/michod/arc_one_point_five"
)
DEFAULT_MICHOD_ROOT = Path("/home/jcole75/arc_our_submissions_and_related_experiments_cleaned/michod")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "nvarc_mutated_plus_mindsai"

PAIR_COUNT_WEIGHTS = {2: 28333, 3: 51667, 4: 14167, 5: 5000, 6: 833}
DIFFICULTY_BANDS = (
    (0.0, 0.35),
    (0.15, 0.65),
    (0.35, 0.85),
    (0.65, 1.0),
    (0.0, 1.0),
)

ExampleGenerator = Callable[..., dict[str, Any]]
_WORKER_STATE: dict[str, Any] = {}


def _json_default(value: Any) -> Any:
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)


def _open_text(path: Path, mode: str) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def _line_count(path: Path) -> int:
    with _open_text(path, "rt") as handle:
        return sum(1 for line in handle if line.strip())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _grid_to_lists(grid: Any) -> list[list[int]] | None:
    if not isinstance(grid, (list, tuple)) or not grid:
        return None
    out: list[list[int]] = []
    width: int | None = None
    for row in grid:
        if not isinstance(row, (list, tuple)) or not row:
            return None
        converted: list[int] = []
        for cell in row:
            if not isinstance(cell, int) or cell < 0 or cell > 9:
                return None
            converted.append(int(cell))
        if width is None:
            width = len(converted)
        elif len(converted) != width:
            return None
        out.append(converted)
    if width is None or len(out) > 30 or width > 30:
        return None
    return out


def _normalize_example(example: Any) -> dict[str, list[list[int]]] | None:
    if not isinstance(example, dict):
        return None
    input_grid = _grid_to_lists(example.get("input"))
    output_grid = _grid_to_lists(example.get("output"))
    if input_grid is None or output_grid is None:
        return None
    return {"input": input_grid, "output": output_grid}


def _pair_count_plan(target_tasks: int) -> list[int]:
    if target_tasks <= 0:
        return []
    total_weight = sum(PAIR_COUNT_WEIGHTS.values())
    raw_counts = {
        count: target_tasks * weight / total_weight for count, weight in PAIR_COUNT_WEIGHTS.items()
    }
    counts = {count: int(value) for count, value in raw_counts.items()}
    remaining = target_tasks - sum(counts.values())
    remainders = sorted(
        ((raw_counts[count] - counts[count], count) for count in counts),
        reverse=True,
    )
    for _, count in remainders[:remaining]:
        counts[count] += 1
    plan: list[int] = []
    for count in sorted(counts):
        plan.extend([count] * counts[count])
    return plan


@contextmanager
def _temporary_import_state(paths: Iterable[Path], clear_prefixes: Iterable[str]) -> Iterator[None]:
    old_path = list(sys.path)
    clear_names = tuple(clear_prefixes)
    for name in list(sys.modules):
        if name in clear_names or any(name.startswith(prefix + ".") for prefix in clear_names):
            del sys.modules[name]
    sys.path[:0] = [str(path) for path in paths]
    try:
        yield
    finally:
        for name in list(sys.modules):
            if name in clear_names or any(name.startswith(prefix + ".") for prefix in clear_names):
                del sys.modules[name]
        sys.path[:] = old_path


def _load_rearc_eval_generators(generator_dir: Path, michod_root: Path) -> dict[str, ExampleGenerator]:
    dsl_dir = michod_root / "dsl"
    with _temporary_import_state(
        [dsl_dir, generator_dir],
        ["dsl", "arc_constants", "arc_types", "generators_eval", "verifiers_eval"],
    ):
        module = importlib.import_module("generators_eval")
        generators: dict[str, ExampleGenerator] = {}
        for name, value in vars(module).items():
            if name.startswith("generate_") and callable(value):
                generators[name.removeprefix("generate_")] = value
        if not generators:
            raise RuntimeError(f"No generate_* functions found in {generator_dir}")
        return dict(sorted(generators.items()))


def _load_arc15_generators(generator_dir: Path, michod_root: Path) -> dict[str, ExampleGenerator]:
    with _temporary_import_state(
        [generator_dir, michod_root],
        ["dsl", "arc_constants", "arc_types", "pablo_arc"],
    ):
        module = importlib.import_module("pablo_arc")
        task_pairs = getattr(module, "task_pairs", None)
        if not isinstance(task_pairs, dict) or not task_pairs:
            raise RuntimeError(f"No task_pairs dictionary found in {generator_dir / 'pablo_arc.py'}")
        generators = {
            _slugify(str(name)): fn
            for name, fn in task_pairs.items()
            if callable(fn)
        }
        if not generators:
            raise RuntimeError(f"No callable ARC-1.5 task_pairs found in {generator_dir}")
        return dict(sorted(generators.items()))


def _slugify(value: str) -> str:
    cleaned = []
    last_dash = False
    for char in value.strip().lower():
        if char.isalnum():
            cleaned.append(char)
            last_dash = False
        elif not last_dash:
            cleaned.append("-")
            last_dash = True
    return "".join(cleaned).strip("-") or "unnamed"


def _call_generator(
    *,
    generator: ExampleGenerator,
    source_kind: str,
    difficulty: tuple[float, float],
) -> dict[str, list[list[int]]] | None:
    try:
        if source_kind == "rearc_eval":
            example = generator(*difficulty)
        else:
            example = generator()
    except Exception:
        return None
    return _normalize_example(example)


@contextmanager
def _task_timeout(seconds: float) -> Iterator[None]:
    if seconds <= 0:
        yield
        return

    def _raise_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"generator task exceeded {seconds:.1f}s")

    old_handler = signal.signal(signal.SIGALRM, _raise_timeout)
    old_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        if old_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])
        signal.signal(signal.SIGALRM, old_handler)


def _generate_task_examples(
    *,
    generator: ExampleGenerator,
    source_kind: str,
    train_count: int,
    rng: random.Random,
    max_attempts: int,
) -> tuple[list[dict[str, list[list[int]]]], dict[str, int], tuple[float, float] | None]:
    needed = train_count + 1
    examples: list[dict[str, list[list[int]]]] = []
    stats = Counter()
    difficulty: tuple[float, float] | None = None
    if source_kind == "rearc_eval":
        difficulty = rng.choice(DIFFICULTY_BANDS)

    for _ in range(max_attempts):
        stats["attempts"] += 1
        example = _call_generator(
            generator=generator,
            source_kind=source_kind,
            difficulty=difficulty or (0.0, 1.0),
        )
        if example is None:
            stats["invalid_examples"] += 1
            continue
        examples.append(example)
        if len(examples) >= needed:
            break
    return examples, dict(stats), difficulty


def _make_generated_task(
    *,
    id_prefix: str,
    task_index: int,
    source_kind: str,
    generator_name: str,
    train_count: int,
    examples: list[dict[str, list[list[int]]]],
    seed: int,
    attempts: int,
    difficulty: tuple[float, float] | None,
    fallback_offset: int,
) -> dict[str, Any]:
    return {
        "id": f"{id_prefix}-{task_index:09d}",
        "train": examples[:train_count],
        "test": [examples[train_count]],
        "metadata": {
            "kind": "raw_augmented_generator_task",
            "source_kind": source_kind,
            "generator_name": generator_name,
            "task_index": task_index,
            "train_pair_count": train_count,
            "test_pair_count": 1,
            "generation": {
                "seed": seed,
                "attempts": attempts,
                "difficulty_band": difficulty,
                "fallback_offset": fallback_offset,
                "raw_augmented": True,
                "extra_posthoc_augmentation": False,
            },
        },
    }


def _init_generation_worker(
    source_kind: str,
    generator_dir: str,
    michod_root: str,
    id_prefix: str,
    seed: int,
    max_attempts_per_task: int,
    task_timeout_seconds: float,
) -> None:
    if source_kind == "rearc_eval":
        generators = _load_rearc_eval_generators(Path(generator_dir), Path(michod_root))
    else:
        generators = _load_arc15_generators(Path(generator_dir), Path(michod_root))
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "source_kind": source_kind,
            "generator_items": list(generators.items()),
            "id_prefix": id_prefix,
            "seed": seed,
            "max_attempts_per_task": max_attempts_per_task,
            "task_timeout_seconds": task_timeout_seconds,
        }
    )


def _seed_task_rng(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed % (2**32 - 1))
    except Exception:
        pass


def _generate_task_worker(job: tuple[int, int]) -> dict[str, Any]:
    task_index, train_count = job
    source_kind = str(_WORKER_STATE["source_kind"])
    generator_items = list(_WORKER_STATE["generator_items"])
    id_prefix = str(_WORKER_STATE["id_prefix"])
    base_seed = int(_WORKER_STATE["seed"])
    max_attempts_per_task = int(_WORKER_STATE["max_attempts_per_task"])
    task_timeout_seconds = float(_WORKER_STATE["task_timeout_seconds"])

    failures = Counter()
    total_attempts = 0
    start_index = task_index % len(generator_items)
    for fallback_offset in range(len(generator_items)):
        generator_name, generator = generator_items[(start_index + fallback_offset) % len(generator_items)]
        task_seed = base_seed + task_index * 1009 + fallback_offset * 100003
        rng = random.Random(task_seed)
        _seed_task_rng(task_seed)
        try:
            with _task_timeout(task_timeout_seconds):
                examples, stats, difficulty = _generate_task_examples(
                    generator=generator,
                    source_kind=source_kind,
                    train_count=train_count,
                    rng=rng,
                    max_attempts=max_attempts_per_task,
                )
        except Exception as exc:
            failures[f"task_generation_exception:{generator_name}:{type(exc).__name__}"] += 1
            continue

        total_attempts += stats.get("attempts", 0)
        failures.update({k: v for k, v in stats.items() if k != "attempts"})
        if len(examples) < train_count + 1:
            failures[f"task_generation_failed:{generator_name}"] += 1
            continue

        task = _make_generated_task(
            id_prefix=id_prefix,
            task_index=task_index,
            source_kind=source_kind,
            generator_name=generator_name,
            train_count=train_count,
            examples=examples,
            seed=task_seed,
            attempts=stats.get("attempts", 0),
            difficulty=difficulty,
            fallback_offset=fallback_offset,
        )
        return {
            "line": json.dumps(task, ensure_ascii=True, default=_json_default) + "\n",
            "generator_name": generator_name,
            "train_count": train_count,
            "difficulty": difficulty,
            "attempts": total_attempts,
            "fallback_offset": fallback_offset,
            "failures": dict(failures),
        }

    raise RuntimeError(f"No generator succeeded for {source_kind} task index {task_index}")


def _generate_raw_augmented_tasks_parallel(
    *,
    output_path: Path,
    source_kind: str,
    generator_dir: Path,
    michod_root: Path,
    target_tasks: int,
    id_prefix: str,
    seed: int,
    max_attempts_per_task: int,
    num_workers: int,
    task_timeout_seconds: float,
    progress_interval: int,
) -> dict[str, Any]:
    if target_tasks <= 0:
        output_path.write_text("", encoding="utf-8")
        return {
            "source_kind": source_kind,
            "output_path": str(output_path),
            "target_tasks": target_tasks,
            "written_tasks": 0,
            "elapsed_seconds": 0.0,
            "tasks_per_second": 0.0,
            "generator_count": 0,
            "generator_usage_min": 0,
            "generator_usage_max": 0,
            "train_pair_counts": {},
            "test_pair_counts": {},
            "difficulty_counts": {},
            "total_generation_attempts": 0,
            "failures": {},
            "sha256": _sha256_file(output_path),
        }

    rng = random.Random(seed)
    pair_plan = _pair_count_plan(target_tasks)
    rng.shuffle(pair_plan)
    jobs = list(enumerate(pair_plan))

    failures = Counter()
    generator_counts = Counter()
    train_pair_counts = Counter()
    test_pair_counts = Counter()
    difficulty_counts = Counter()
    fallback_counts = Counter()
    total_attempts = 0
    rows_written = 0
    generator_count = 0
    temp_path = output_path.with_name(output_path.name + ".tmp")
    if temp_path.exists():
        temp_path.unlink()

    started = time.time()
    max_pending = max(num_workers * 4, num_workers)
    with temp_path.open("w", encoding="utf-8") as handle, concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_generation_worker,
        initargs=(
            source_kind,
            str(generator_dir),
            str(michod_root),
            id_prefix,
            seed,
            max_attempts_per_task,
            task_timeout_seconds,
        ),
    ) as executor:
        pending: set[concurrent.futures.Future[dict[str, Any]]] = set()
        job_iter = iter(jobs)

        def _submit_until_full() -> None:
            while len(pending) < max_pending:
                try:
                    job = next(job_iter)
                except StopIteration:
                    return
                pending.add(executor.submit(_generate_task_worker, job))

        _submit_until_full()
        while pending:
            done, pending = concurrent.futures.wait(
                pending,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                result = future.result()
                handle.write(str(result["line"]))
                rows_written += 1
                generator_counts[str(result["generator_name"])] += 1
                train_pair_counts[str(result["train_count"])] += 1
                test_pair_counts["1"] += 1
                total_attempts += int(result["attempts"])
                failures.update(result.get("failures") or {})
                fallback_counts[str(result["fallback_offset"])] += 1
                difficulty = result.get("difficulty")
                if difficulty is not None:
                    difficulty_counts[f"{difficulty[0]:.2f}-{difficulty[1]:.2f}"] += 1

                if rows_written % progress_interval == 0 or rows_written == target_tasks:
                    elapsed = time.time() - started
                    rate = rows_written / elapsed if elapsed > 0 else 0.0
                    print(
                        f"[{source_kind}] wrote {rows_written}/{target_tasks} tasks "
                        f"({rate:.1f}/s, workers={num_workers})",
                        flush=True,
                    )
            _submit_until_full()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.replace(output_path)
    generator_count = len(generator_counts)
    elapsed = time.time() - started
    return {
        "source_kind": source_kind,
        "output_path": str(output_path),
        "target_tasks": target_tasks,
        "written_tasks": rows_written,
        "elapsed_seconds": round(elapsed, 3),
        "tasks_per_second": round(rows_written / max(elapsed, 1e-9), 3),
        "generator_count": generator_count,
        "generator_usage_min": min(generator_counts.values()) if generator_counts else 0,
        "generator_usage_max": max(generator_counts.values()) if generator_counts else 0,
        "train_pair_counts": dict(sorted(train_pair_counts.items())),
        "test_pair_counts": dict(sorted(test_pair_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "fallback_counts": dict(sorted(fallback_counts.items(), key=lambda kv: int(kv[0]))),
        "total_generation_attempts": total_attempts,
        "failures": dict(sorted(failures.items())),
        "sha256": _sha256_file(output_path),
    }


def generate_raw_augmented_tasks(
    *,
    output_path: Path,
    source_kind: str,
    generators: dict[str, ExampleGenerator],
    target_tasks: int,
    id_prefix: str,
    seed: int,
    max_attempts_per_task: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed % (2**32 - 1))
    except Exception:
        pass

    generator_items = list(generators.items())
    pair_plan = _pair_count_plan(target_tasks)
    rng.shuffle(pair_plan)
    failures = Counter()
    generator_counts = Counter()
    train_pair_counts = Counter()
    test_pair_counts = Counter()
    difficulty_counts = Counter()
    total_attempts = 0
    rows_written = 0
    temp_path = output_path.with_name(output_path.name + ".tmp")
    if temp_path.exists():
        temp_path.unlink()

    started = time.time()
    with temp_path.open("w", encoding="utf-8") as handle:
        while rows_written < target_tasks:
            train_count = pair_plan[rows_written]
            gen_index = rows_written % len(generator_items)
            generator_name, generator = generator_items[gen_index]
            examples, stats, difficulty = _generate_task_examples(
                generator=generator,
                source_kind=source_kind,
                train_count=train_count,
                rng=rng,
                max_attempts=max_attempts_per_task,
            )
            total_attempts += stats.get("attempts", 0)
            failures.update({k: v for k, v in stats.items() if k != "attempts"})
            if len(examples) < train_count + 1:
                failures[f"task_generation_failed:{generator_name}"] += 1
                # Move this generator to the back on a failure burst, but keep deterministic ordering.
                generator_items.append(generator_items.pop(gen_index))
                continue

            task = _make_generated_task(
                id_prefix=id_prefix,
                task_index=rows_written,
                source_kind=source_kind,
                generator_name=generator_name,
                train_count=train_count,
                examples=examples,
                seed=seed,
                attempts=stats.get("attempts", 0),
                difficulty=difficulty,
                fallback_offset=0,
            )
            handle.write(json.dumps(task, ensure_ascii=True, default=_json_default) + "\n")
            rows_written += 1
            generator_counts[generator_name] += 1
            train_pair_counts[str(train_count)] += 1
            test_pair_counts["1"] += 1
            if difficulty is not None:
                difficulty_counts[f"{difficulty[0]:.2f}-{difficulty[1]:.2f}"] += 1
            if rows_written % 10000 == 0:
                elapsed = time.time() - started
                rate = rows_written / elapsed if elapsed > 0 else 0.0
                print(f"[{source_kind}] wrote {rows_written}/{target_tasks} tasks ({rate:.1f}/s)", flush=True)

    temp_path.replace(output_path)
    return {
        "source_kind": source_kind,
        "output_path": str(output_path),
        "target_tasks": target_tasks,
        "written_tasks": rows_written,
        "elapsed_seconds": round(time.time() - started, 3),
        "tasks_per_second": round(rows_written / max(time.time() - started, 1e-9), 3),
        "generator_count": len(generators),
        "generator_usage_min": min(generator_counts.values()) if generator_counts else 0,
        "generator_usage_max": max(generator_counts.values()) if generator_counts else 0,
        "train_pair_counts": dict(sorted(train_pair_counts.items())),
        "test_pair_counts": dict(sorted(test_pair_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "total_generation_attempts": total_attempts,
        "failures": dict(sorted(failures.items())),
        "sha256": _sha256_file(output_path),
    }


def _copy_jsonl_lines(
    *,
    source_path: Path,
    dest: TextIO,
    source_label: str,
) -> dict[str, Any]:
    rows = 0
    train_pair_counts = Counter()
    test_pair_counts = Counter()
    with _open_text(source_path, "rt") as source:
        for line in source:
            if not line.strip():
                continue
            task = json.loads(line)
            rows += 1
            train_pair_counts[str(len(task.get("train") or []))] += 1
            test_pair_counts[str(len(task.get("test") or []))] += 1
            dest.write(json.dumps(task, ensure_ascii=True) + "\n")
    return {
        "source_label": source_label,
        "path": str(source_path),
        "rows": rows,
        "sha256": _sha256_file(source_path),
        "train_pair_counts": dict(sorted(train_pair_counts.items())),
        "test_pair_counts": dict(sorted(test_pair_counts.items())),
    }


def _copy_jsonl_lines_to_buckets(
    *,
    source_path: Path,
    bucket_handles: list[TextIO],
    rng: random.Random,
    source_label: str,
) -> dict[str, Any]:
    rows = 0
    train_pair_counts = Counter()
    test_pair_counts = Counter()
    with _open_text(source_path, "rt") as source:
        for line in source:
            if not line.strip():
                continue
            task = json.loads(line)
            rows += 1
            train_pair_counts[str(len(task.get("train") or []))] += 1
            test_pair_counts[str(len(task.get("test") or []))] += 1
            bucket_handles[rng.randrange(len(bucket_handles))].write(
                json.dumps(task, ensure_ascii=True) + "\n"
            )
    return {
        "source_label": source_label,
        "path": str(source_path),
        "rows": rows,
        "sha256": _sha256_file(source_path),
        "train_pair_counts": dict(sorted(train_pair_counts.items())),
        "test_pair_counts": dict(sorted(test_pair_counts.items())),
    }


def _write_shuffled_buckets(
    *,
    bucket_paths: list[Path],
    output_path: Path,
    rng: random.Random,
) -> None:
    temp_path = output_path.with_name(output_path.name + ".tmp")
    if temp_path.exists():
        temp_path.unlink()
    bucket_order = list(range(len(bucket_paths)))
    rng.shuffle(bucket_order)
    with temp_path.open("w", encoding="utf-8") as dest:
        for bucket_index in bucket_order:
            bucket_path = bucket_paths[bucket_index]
            if not bucket_path.exists() or bucket_path.stat().st_size == 0:
                continue
            with bucket_path.open("r", encoding="utf-8") as source:
                lines = [line for line in source if line.strip()]
            rng.shuffle(lines)
            dest.writelines(lines)
    temp_path.replace(output_path)


def merge_task_sources(
    *,
    sources: list[tuple[str, Path]],
    output_path: Path,
    shuffle_seed: int | None,
    shuffle_buckets: int,
) -> dict[str, Any]:
    temp_path = output_path.with_name(output_path.name + ".tmp")
    if temp_path.exists():
        temp_path.unlink()
    started = time.time()
    source_summaries: list[dict[str, Any]] = []
    total_rows = 0
    train_pair_counts = Counter()
    test_pair_counts = Counter()
    if shuffle_seed is None:
        with temp_path.open("w", encoding="utf-8") as dest:
            for label, source_path in sources:
                summary = _copy_jsonl_lines(source_path=source_path, dest=dest, source_label=label)
                source_summaries.append(summary)
                total_rows += int(summary["rows"])
                train_pair_counts.update(summary["train_pair_counts"])
                test_pair_counts.update(summary["test_pair_counts"])
                print(f"[merge] {label}: {summary['rows']} rows", flush=True)
        temp_path.replace(output_path)
    else:
        shuffle_dir = output_path.parent / f".{output_path.name}.shuffle_buckets"
        if shuffle_dir.exists():
            shutil.rmtree(shuffle_dir)
        shuffle_dir.mkdir(parents=True, exist_ok=True)
        bucket_count = max(1, shuffle_buckets)
        bucket_paths = [shuffle_dir / f"bucket-{index:04d}.jsonl" for index in range(bucket_count)]
        rng = random.Random(shuffle_seed)
        try:
            bucket_handles = [path.open("w", encoding="utf-8") for path in bucket_paths]
            try:
                for label, source_path in sources:
                    summary = _copy_jsonl_lines_to_buckets(
                        source_path=source_path,
                        bucket_handles=bucket_handles,
                        rng=rng,
                        source_label=label,
                    )
                    source_summaries.append(summary)
                    total_rows += int(summary["rows"])
                    train_pair_counts.update(summary["train_pair_counts"])
                    test_pair_counts.update(summary["test_pair_counts"])
                    print(f"[merge] {label}: {summary['rows']} rows", flush=True)
            finally:
                for handle in bucket_handles:
                    handle.close()
            _write_shuffled_buckets(bucket_paths=bucket_paths, output_path=output_path, rng=rng)
        finally:
            shutil.rmtree(shuffle_dir, ignore_errors=True)

    return {
        "output_path": str(output_path),
        "written_tasks": total_rows,
        "elapsed_seconds": round(time.time() - started, 3),
        "sources": source_summaries,
        "shuffle_seed": shuffle_seed,
        "shuffle_buckets": shuffle_buckets if shuffle_seed is not None else 0,
        "train_pair_counts": dict(sorted(train_pair_counts.items(), key=lambda kv: int(kv[0]))),
        "test_pair_counts": dict(sorted(test_pair_counts.items(), key=lambda kv: int(kv[0]))),
        "sha256": _sha256_file(output_path),
    }


def write_pair_count_histogram(*, path: Path, train_pair_counts: dict[str, int], test_pair_counts: dict[str, int]) -> None:
    keys = sorted({int(k) for k in train_pair_counts} | {int(k) for k in test_pair_counts})
    with path.open("w", encoding="utf-8") as handle:
        handle.write("pair_count,train_tasks,test_tasks\n")
        for key in keys:
            handle.write(f"{key},{train_pair_counts.get(str(key), 0)},{test_pair_counts.get(str(key), 0)}\n")


def _write_readme(output_dir: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# NVARC Mutated Plus MindsAI",
        "",
        "Local merged NVARC-style ARC task dataset generated by `scripts/build_nvarc_mutated_plus_mindsai.py`.",
        "",
        "Contents:",
        "- `tasks.jsonl`: merged raw ARC task records, deterministically shuffled by default.",
        "- `pretraining_nvarc_chat.jsonl.gz`: prompt/completion rows derived from `tasks.jsonl`.",
        "- `raw_augmented/rearc_eval_tasks.jsonl`: stochastic generator tasks from michod `re_arc_eval`.",
        "- `raw_augmented/arc15_tasks.jsonl`: stochastic generator tasks from ARC-1.5 `task_pairs`.",
        "- `manifest.json`: counts, sources, checksums, and augmentation decisions.",
        "",
        "Augmentation decision:",
        manifest["augmentation_decision"],
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir).expanduser().resolve()
    raw_dir = output_dir / "raw_augmented"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    rearc_eval_generators = _load_rearc_eval_generators(args.rearc_eval_dir, args.michod_root)
    arc15_generators = _load_arc15_generators(args.arc15_dir, args.michod_root)
    print(f"Loaded {len(rearc_eval_generators)} reARC-eval generators")
    print(f"Loaded {len(arc15_generators)} ARC-1.5 task_pair generators")

    rearc_eval_tasks = raw_dir / "rearc_eval_tasks.jsonl"
    arc15_tasks = raw_dir / "arc15_tasks.jsonl"
    if args.num_workers > 1:
        generated = {
            "rearc_eval": _generate_raw_augmented_tasks_parallel(
                output_path=rearc_eval_tasks,
                source_kind="rearc_eval",
                generator_dir=args.rearc_eval_dir,
                michod_root=args.michod_root,
                target_tasks=args.rearc_eval_tasks,
                id_prefix="nvarc-full-v2-rearc-eval",
                seed=args.seed + 101,
                max_attempts_per_task=args.max_attempts_per_task,
                num_workers=args.num_workers,
                task_timeout_seconds=args.task_timeout_seconds,
                progress_interval=args.progress_interval,
            ),
            "arc15": _generate_raw_augmented_tasks_parallel(
                output_path=arc15_tasks,
                source_kind="arc15_task_pairs",
                generator_dir=args.arc15_dir,
                michod_root=args.michod_root,
                target_tasks=args.arc15_tasks,
                id_prefix="nvarc-full-v2-arc15",
                seed=args.seed + 202,
                max_attempts_per_task=args.max_attempts_per_task,
                num_workers=args.num_workers,
                task_timeout_seconds=args.task_timeout_seconds,
                progress_interval=args.progress_interval,
            ),
        }
    else:
        generated = {
            "rearc_eval": generate_raw_augmented_tasks(
                output_path=rearc_eval_tasks,
                source_kind="rearc_eval",
                generators=rearc_eval_generators,
                target_tasks=args.rearc_eval_tasks,
                id_prefix="nvarc-full-v2-rearc-eval",
                seed=args.seed + 101,
                max_attempts_per_task=args.max_attempts_per_task,
            ),
            "arc15": generate_raw_augmented_tasks(
                output_path=arc15_tasks,
                source_kind="arc15_task_pairs",
                generators=arc15_generators,
                target_tasks=args.arc15_tasks,
                id_prefix="nvarc-full-v2-arc15",
                seed=args.seed + 202,
                max_attempts_per_task=args.max_attempts_per_task,
            ),
        }

    source_paths: list[tuple[str, Path]] = []
    if not args.skip_base:
        source_paths.append(("nvarc_evalmix_100k_v1", args.base_tasks))
    source_paths.extend(
        [
            ("rearc_eval_raw_augmented", rearc_eval_tasks),
            ("arc15_raw_augmented", arc15_tasks),
        ]
    )
    if not args.skip_offspring:
        source_paths.extend(
            [
                ("nvarc_evalmix_offspring_symbolic_100k_v1", args.symbolic_tasks),
                ("nvarc_evalmix_offspring_code_100k_v1", args.code_tasks),
            ]
        )

    merged_tasks_path = output_dir / "tasks.jsonl"
    merged = merge_task_sources(
        sources=source_paths,
        output_path=merged_tasks_path,
        shuffle_seed=None if args.no_shuffle_merge else args.seed + 303,
        shuffle_buckets=args.shuffle_buckets,
    )
    write_pair_count_histogram(
        path=output_dir / "pair_count_histogram.csv",
        train_pair_counts=merged["train_pair_counts"],
        test_pair_counts=merged["test_pair_counts"],
    )

    pretraining_path = output_dir / "pretraining_nvarc_chat.jsonl.gz"
    if args.skip_pretraining:
        pretraining = {"skipped": True, "rows_written": 0}
    else:
        pretraining = build_pretraining_jsonl(
            input_path=merged_tasks_path,
            output_path=pretraining_path,
            prompt_format="nvarc_chat",
            limit=None,
        )

    manifest = {
        "name": "nvarc_mutated_plus_mindsai",
        "created_at_unix": int(time.time()),
        "outputs": {
            "output_dir": str(output_dir),
            "tasks_jsonl": str(merged_tasks_path),
            "pretraining_nvarc_chat": str(pretraining_path),
            "pair_count_histogram": str(output_dir / "pair_count_histogram.csv"),
            "raw_augmented_dir": str(raw_dir),
        },
        "settings": {
            "seed": args.seed,
            "rearc_eval_tasks": args.rearc_eval_tasks,
            "arc15_tasks": args.arc15_tasks,
            "max_attempts_per_task": args.max_attempts_per_task,
            "num_workers": args.num_workers,
            "task_timeout_seconds": args.task_timeout_seconds,
            "progress_interval": args.progress_interval,
            "shuffle_merge": not args.no_shuffle_merge,
            "shuffle_buckets": args.shuffle_buckets,
            "skip_base": args.skip_base,
            "skip_offspring": args.skip_offspring,
            "skip_pretraining": args.skip_pretraining,
        },
        "augmentation_decision": (
            "The reARC-eval and ARC-1.5 sources are expanded by their stochastic generators into raw "
            "augmented ARC tasks. Existing symbolic/code offspring are included as-is; they are already "
            "augmentation/breeding products, so additional post-hoc augmentation was skipped to avoid "
            "inflating near-duplicates."
        ),
        "generated_sources": generated,
        "merge": merged,
        "pretraining": pretraining,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    _write_readme(output_dir, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--base-tasks", type=Path, default=DEFAULT_BASE_TASKS)
    parser.add_argument("--symbolic-tasks", type=Path, default=DEFAULT_SYMBOLIC_TASKS)
    parser.add_argument("--code-tasks", type=Path, default=DEFAULT_CODE_TASKS)
    parser.add_argument("--rearc-eval-dir", type=Path, default=DEFAULT_REARC_EVAL_DIR)
    parser.add_argument("--arc15-dir", type=Path, default=DEFAULT_ARC15_DIR)
    parser.add_argument("--michod-root", type=Path, default=DEFAULT_MICHOD_ROOT)
    parser.add_argument("--rearc-eval-tasks", type=int, default=100000)
    parser.add_argument("--arc15-tasks", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument("--max-attempts-per-task", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=max(1, min(15, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--task-timeout-seconds", type=float, default=20.0)
    parser.add_argument("--progress-interval", type=int, default=5000)
    parser.add_argument("--shuffle-buckets", type=int, default=256)
    parser.add_argument("--no-shuffle-merge", action="store_true")
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--skip-offspring", action="store_true")
    parser.add_argument("--skip-pretraining", action="store_true")
    args = parser.parse_args()
    args.num_workers = max(1, args.num_workers)
    args.progress_interval = max(1, args.progress_interval)
    args.task_timeout_seconds = max(0.0, args.task_timeout_seconds)
    args.shuffle_buckets = max(1, args.shuffle_buckets)
    return args


def main() -> None:
    args = parse_args()
    manifest = build_dataset(args)
    print(json.dumps({
        "output_dir": manifest["outputs"]["output_dir"],
        "tasks": manifest["merge"]["written_tasks"],
        "pretraining_rows": manifest["pretraining"]["rows_written"],
    }, indent=2))


if __name__ == "__main__":
    main()
