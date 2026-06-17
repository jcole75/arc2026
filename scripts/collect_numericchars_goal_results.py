#!/usr/bin/env python3
"""Summarize numericchars Qwen/Gemma/LFM experiment artifacts."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path


RUNS_ROOT = Path(os.environ.get("NUMERICCHARS_RUNS_ROOT", "/media/jcole75/8T/arc2026-runs"))
PRETRAIN_ROOT = Path(os.environ.get("NUMERICCHARS_PRETRAIN_ROOT", "/media/jcole75/8T/arc2026-models/pretrained"))

MODELS = {
    "qwen": "qwen35_9b_numericchars",
    "gemma": "gemma4_12b_numericchars",
    "lfm": "lfm25_8b_a1b_numericchars",
    "lfm2": "lfm2_8b_a1b_numericchars",
}

ERROR_RE = re.compile(
    r"ERROR|Error|Traceback|Exception|CUDA out of memory|failed|Failed|NaN|nan|"
    r"empty|stopping training|No such file|Killed|No space left"
)


def fmt_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def latest_dir(root: Path, pattern: str) -> Path | None:
    candidates = [p for p in root.glob(pattern) if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def latest_dir_any(root: Path, patterns: tuple[str, ...]) -> Path | None:
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(p for p in root.glob(pattern) if p.is_dir())
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def latest_jsonl_metric(run_root: Path) -> dict | None:
    logs_dir = run_root / "logs" / "training_logs"
    rows: list[dict] = []
    if not logs_dir.exists():
        return None
    for path in sorted(logs_dir.glob("training_steps_*.jsonl")):
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows[-1] if rows else None


def tail(path: Path, n: int = 30) -> list[str]:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    return lines[-n:]


def find_artifacts(root: Path, names: tuple[str, ...]) -> list[Path]:
    if not root.exists():
        return []
    found: list[Path] = []
    for name in names:
        found.extend(root.rglob(name))
    return sorted(found, key=lambda p: p.stat().st_mtime)


def error_hits(path: Path, limit: int = 20) -> list[str]:
    if not path.exists():
        return []
    hits: list[str] = []
    for idx, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
        if re.search(r"\b(Failed|Errors|Empty): 0\b", line) or "non-empty" in line:
            continue
        if ERROR_RE.search(line):
            hits.append(f"{path}:{idx}: {line[:500]}")
            if len(hits) >= limit:
                break
    return hits


def latest_score_block(path: Path, max_lines: int = 42) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(errors="replace").splitlines()
    starts = [idx for idx, line in enumerate(lines) if "SCORING RESULTS" in line]
    if not starts:
        return []
    start = starts[-1]
    end = min(len(lines), start + max_lines)
    block: list[str] = []
    for line in lines[start:end]:
        if block and line.startswith("✅ COMPLETED:"):
            break
        block.append(line)
    return block


def tmux_sessions() -> str:
    try:
        proc = subprocess.run(
            ["tmux", "ls"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError as exc:
        return f"tmux unavailable: {exc}"
    return proc.stdout.strip() or "(none)"


def disk_summary() -> str:
    proc = subprocess.run(
        ["df", "-h", "/", "/media/jcole75/8T"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return proc.stdout.strip()


def summarize_model(label: str, slug: str) -> list[str]:
    lines = [f"## {label} ({slug})"]
    run_root = latest_dir_any(
        RUNS_ROOT,
        (
            f"{slug}_clean_full_*",
            f"{slug}_qwenmatch_*",
            f"{slug}_oomfix_*",
            f"{slug}_pretrain1k_*",
            f"{slug}_ttt*_airv*",
            f"{slug}_fixedttt_*",
            f"{slug}_eos_ttt_*",
        ),
    )
    pretrain = latest_dir_any(
        PRETRAIN_ROOT,
        (
            f"{slug}_oomfix_*_pretrained",
            f"{slug}_pretrain1k_*_pretrained",
        ),
    )

    if run_root is None:
        lines.append("run_root: MISSING")
        return lines

    lines.append(f"run_root: {run_root}")
    lines.append(f"run_mtime: {fmt_mtime(run_root)}")
    if pretrain is not None:
        lines.append(f"pretrain_dir: {pretrain}")

    metric = latest_jsonl_metric(run_root)
    if metric:
        keys = [
            "global_step",
            "loss",
            "accuracy_pct",
            "learning_rate",
            "train_examples_seen",
            "train_tokens_per_second",
            "epoch",
        ]
        metric_bits = [f"{k}={metric.get(k)}" for k in keys if k in metric]
        lines.append("latest_train_metric: " + ", ".join(metric_bits))
    else:
        lines.append("latest_train_metric: MISSING")

    artifacts = find_artifacts(run_root, ("score.log", "submission.json", "pretraining_metrics.json"))
    if artifacts:
        lines.append("artifacts:")
        for path in artifacts[-12:]:
            lines.append(f"  {fmt_mtime(path)} {path.stat().st_size} {path}")
            if path.name == "score.log":
                score_tail = tail(path, 12)
                if score_tail:
                    lines.append("  score_tail:")
                    lines.extend(f"    {line}" for line in score_tail)
    else:
        lines.append("artifacts: none yet")

    score_block = latest_score_block(run_root / "run.log")
    if score_block:
        lines.append("latest_score_block:")
        lines.extend(f"  {line}" for line in score_block)

    adapter_paths: list[Path] = []
    if pretrain is not None:
        adapter_paths = find_artifacts(pretrain, ("adapter_model.safetensors",))
    if adapter_paths:
        lines.append("latest_adapter: " + str(adapter_paths[-1]))

    hits = error_hits(run_root / "run.log")
    if hits:
        lines.append("error_hits:")
        lines.extend(f"  {hit}" for hit in hits)
    else:
        lines.append("error_hits: none")
    return lines


def main() -> int:
    print(f"# Numericchars Goal Summary {datetime.now().isoformat(timespec='seconds')}")
    print()
    print("## tmux")
    print(tmux_sessions())
    print()
    print("## disk")
    print(disk_summary())
    print()
    for label, slug in MODELS.items():
        print("\n".join(summarize_model(label, slug)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
