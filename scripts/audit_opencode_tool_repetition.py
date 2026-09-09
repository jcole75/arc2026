"""Count repeated tool observations without exporting tool inputs or outputs.

Identical acknowledgments from different edits are not repeated reads. Report
same-input/output repeats separately, and retain byte counts so empty output
or short success acknowledgments cannot dominate the interpretation.
"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3


def audit(root: Path, task_ids: list[str]) -> dict:
    totals = Counter()
    by_tool = defaultdict(Counter)
    groups = []
    for task_id in task_ids:
        if len(task_id) != 8 or any(c not in "0123456789abcdef" for c in task_id):
            raise ValueError("explicit hexadecimal task IDs required")
        database = root / f"scratch_{task_id}/.local/share/opencode/opencode.db"
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            connection.execute("PRAGMA query_only=ON")
            outputs = Counter()
            pairs = Counter()
            for (raw,) in connection.execute("SELECT data FROM part ORDER BY time_created, id"):
                part = json.loads(raw)
                if part.get("type") != "tool":
                    continue
                tool = part.get("tool", "unknown")
                state = part.get("state") or {}
                output = state.get("output") or ""
                if not isinstance(output, str):
                    output = json.dumps(output, sort_keys=True)
                encoded = output.encode()
                digest = hashlib.sha256(encoded).hexdigest()
                input_digest = hashlib.sha256(json.dumps(
                    state.get("input"), sort_keys=True, separators=(",", ":")
                ).encode()).hexdigest()
                key = (tool, digest, len(encoded))
                outputs[key] += 1
                pairs[(*key, input_digest)] += 1
                totals["tool_calls"] += 1
                totals["output_bytes"] += len(encoded)
            for (tool, digest, size), count in outputs.items():
                if count < 2:
                    continue
                metric = by_tool[tool]
                metric["repeats_beyond_first"] += count - 1
                metric["repeated_output_bytes"] += (count - 1) * size
                metric["empty_repeats"] += (count - 1) if size == 0 else 0
                groups.append(dict(task_id=task_id, tool=tool, output_sha256=digest,
                                   output_bytes=size, count=count))
            for (tool, _digest, size, _input), count in pairs.items():
                if count > 1:
                    by_tool[tool]["same_input_output_repeats"] += count - 1
                    by_tool[tool]["same_input_output_repeated_bytes"] += (count - 1) * size
    return dict(
        schema="opencode-tool-repetition-v1", root=str(root), task_ids=task_ids,
        sqlite_mode="ro", query_only=True, text_exported=False,
        totals=dict(totals), by_tool={k: dict(v) for k, v in sorted(by_tool.items())},
        duplicate_groups=sorted(groups, key=lambda x: (x["count"] - 1) * x["output_bytes"], reverse=True),
        interpretation=("Repeated observations are not necessarily unnecessary; "
                        "identical edit acknowledgments do not prove repeated work."),
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task-ids", nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.task_ids), indent=2))
