#!/usr/bin/env python3
"""Create and query the repo's training-change SQLite ledger."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "docs" / "training_changes.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS training_changes (
    change_id TEXT PRIMARY KEY, effective_at TEXT NOT NULL, model TEXT NOT NULL,
    run_id TEXT NOT NULL, scope TEXT NOT NULL, parameter TEXT NOT NULL,
    old_value TEXT, new_value TEXT NOT NULL, reason TEXT NOT NULL, evidence TEXT NOT NULL,
    effective_step INTEGER, effective_chunk INTEGER
);
CREATE INDEX IF NOT EXISTS idx_training_changes_model ON training_changes(model);
CREATE INDEX IF NOT EXISTS idx_training_changes_parameter ON training_changes(parameter);
CREATE INDEX IF NOT EXISTS idx_training_changes_effective_at ON training_changes(effective_at);
"""
ROWS = [
    ("t5gemma2-lr-2e5", "2026-06-23", "T5Gemma2 1B/1B", "longmix-r16", "pretraining", "learning_rate", "5e-5", "2e-5", "Reduce the early long-mix learning rate.", "docs/RESULTS_2026_WRITEUP.md", 112500, 9),
    ("t5gemma2-support-pack", "2026-06-24", "T5Gemma2 1B/1B", "longmix-r16", "pretraining", "support_pack_policy", "legacy/default", "anchor_then_left_trunc + cohort batching", "Keep an anchor pair while fitting support examples.", "docs/RESULTS_2026_WRITEUP.md", 225000, 18),
    ("t5gemma2-lr-5e5-restore", "2026-06-29", "T5Gemma2 1B/1B", "longmix-r16", "pretraining", "learning_rate", "2e-5", "5e-5", "Restore the original long-mix learning rate.", "docs/RESULTS_2026_WRITEUP.md", 637500, 51),
    ("t5gemma2-swp-start", "2026-07-01", "T5Gemma2 1B/1B", "longmix-r16", "pretraining", "swp", "disabled", "start-only; scale=0.1", "Add a one-time adapter perturbation at the start of each chunk.", "docs/RESULTS_2026_WRITEUP.md", 787500, 63),
    ("t5gemma2-swp-disabled", "2026-07-05", "T5Gemma2 1B/1B", "longmix-r16", "pretraining", "swp", "start-only through chunk70", "disabled from chunk71 onward", "Remove SWP from the controlled continuation.", "docs/RESULTS_2026_WRITEUP.md", 887500, 71),
    ("t5gemma2-snake-10pct", "2026-07-05", "T5Gemma2 1B/1B", "longmix-r16", "pretraining", "snake_fraction", "0", "0.10", "Add snake encoding to a controlled fraction of examples.", "docs/RESULTS_2026_WRITEUP.md", 887500, 71),
    ("t5gemma2-lr-8e6", "2026-07-08", "T5Gemma2 1B/1B", "longmix-r16", "pretraining", "learning_rate", "5e-5", "8e-6", "Reduce continued-training step size.", "docs/RESULTS_2026_WRITEUP.md", 1125000, 90),
    ("t5gemma2-r64-resize", "2026-07-14", "T5Gemma2 1B/1B", "r64-from-chunk129", "adapter", "lora_rank", "16", "64", "Increase adapter capacity while preserving the parent delta.", "scripts/resize_lora_adapter.py; resize_metadata.json", 1625000, 130),
    ("t5gemma2-r64-alpha", "2026-07-14", "T5Gemma2 1B/1B", "r64-from-chunk129", "adapter", "lora_alpha", "32", "128", "Keep alpha/r at 2.0.", "scripts/resize_lora_adapter.py; resize_metadata.json", 1625000, 130),
    ("t5gemma2-r64-optimizer-reset", "2026-07-14", "T5Gemma2 1B/1B", "r64-from-chunk129", "optimizer", "optimizer_state", "R16 moments", "fresh state", "Expanded adapter dimensions invalidate old moments.", "remote GH200 chunk130 worker command", 1625000, 130),
    ("t5gemma2-r64-continuation", "2026-07-14", "T5Gemma2 1B/1B", "t5gemma2_1b_longmix_r64_continue_20260714", "pretraining", "continuation_boundary", "R16 through chunk129 / step1612500", "R64 from chunk130 through 15M examples", "Avoid replaying completed data.", "remote GH200 chunk_0130/pretrain/experiment_manifest.txt", 1625000, 130),
    ("t5gemma2-r64-settings", "2026-07-14", "T5Gemma2 1B/1B", "t5gemma2_1b_longmix_r64_continue_20260714", "pretraining", "training_settings", "R16 baseline", "batch8; lr8e-6; wd0.01; linear; warmup0.03; BF16; SWP off; snake0.10", "Hold other variables fixed for the rank comparison.", "remote GH200 worker command; chunk_0130/pretrain/experiment_manifest.txt", 1625000, 130),
]

def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(training_changes)")}
    if "effective_step" not in columns:
        conn.execute("ALTER TABLE training_changes ADD COLUMN effective_step INTEGER")
    if "effective_chunk" not in columns:
        conn.execute("ALTER TABLE training_changes ADD COLUMN effective_chunk INTEGER")
    conn.executemany(
        """
        INSERT INTO training_changes (
            change_id, effective_at, model, run_id, scope, parameter,
            old_value, new_value, reason, evidence, effective_step, effective_chunk
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(change_id) DO UPDATE SET
            effective_at=excluded.effective_at, model=excluded.model,
            run_id=excluded.run_id, scope=excluded.scope,
            parameter=excluded.parameter, old_value=excluded.old_value,
            new_value=excluded.new_value, reason=excluded.reason,
            evidence=excluded.evidence, effective_step=excluded.effective_step,
            effective_chunk=excluded.effective_chunk
        """,
        ROWS,
    )
    conn.commit()
    return conn

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "list"), nargs="?", default="list")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model")
    parser.add_argument("--parameter")
    args = parser.parse_args()
    conn = connect(args.db)
    if args.command == "init":
        print(f"initialized {args.db} ({len(ROWS)} seeded changes)")
        return
    query = "SELECT effective_at, model, scope, parameter, old_value, new_value, reason FROM training_changes WHERE 1=1"
    values: list[str] = []
    if args.model:
        query += " AND model LIKE ?"; values.append(f"%{args.model}%")
    if args.parameter:
        query += " AND parameter LIKE ?"; values.append(f"%{args.parameter}%")
    for row in conn.execute(query + " ORDER BY effective_at, change_id", values):
        print(" | ".join(row))

if __name__ == "__main__":
    main()
