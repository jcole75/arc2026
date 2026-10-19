#!/usr/bin/env python3
"""Add per-batch receipts to the frozen NVARC inference loop.

The historical NVARC runner treats an empty result from ``turbo_dfs`` as a
normal return and therefore leaves no trace distinguishing a completed batch
with zero candidates from a skipped or failed batch.  This module deliberately
does not change decoding, scoring, thresholds, or retry policy.  It only
provides an idempotent source transformation that wraps the frozen inference
batch body with an atomic receipt writer.
"""
from __future__ import annotations

import ast
from pathlib import Path


RECEIPT_SCHEMA = "nvarc-inference-batch-receipt-v1"


_RECEIPT_HELPERS = r'''


class _NvarcInferenceBatchReceipt:
    """Atomic lifecycle receipt for one frozen NVARC inference batch."""

    # This is the unchanged hard cap in the frozen turbo_dfs loop. Tests may
    # override this class attribute in a fresh helper namespace to exercise
    # the lifecycle without waiting 540 seconds; production keeps this cap.
    DFS_HARD_TIMEOUT_SECONDS = 540.0

    def __init__(self, rank, group_keys, group_label, batch_index, subkeys, decoded_by_subkey):
        self.rank = int(rank)
        self.group_keys = [str(value) for value in group_keys]
        self.group_label = str(group_label)
        self.batch_index = int(batch_index)
        self.subkeys = [str(value) for value in subkeys]
        self.decoded_by_subkey = decoded_by_subkey
        self.started_unix = time.time()
        self.inference_started = False
        self.inference_started_unix = None
        self.max_score = None
        self.deadline_unix = None
        self.deadline_reached = False
        self.inference_finished_unix = None
        self.hard_timeout_seconds = float(self.DFS_HARD_TIMEOUT_SECONDS)
        self.dfs_hard_cap_possible = False
        self.raw_beam_counts = {key: 0 for key in self.subkeys}
        self.path = self._path()
        self._before_counts = {
            key: len(decoded_by_subkey.get(key, ())) for key in self.subkeys
        }

    @staticmethod
    def _safe_component(value):
        import re
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "empty"

    def _output_dir(self):
        configured = getattr(CFG, "INFERENCE_HEALTH_DIR", None)
        configured = configured or os.environ.get(
            "NVARC_INFERENCE_HEALTH_DIR", "/kaggle/working/nvarc_inference_health"
        )
        return os.path.abspath(os.fspath(configured))

    def _path(self):
        filename = (
            f"rank{self.rank}__group{self._safe_component('-'.join(self.group_keys))}"
            f"__batch{self.batch_index}.json"
        )
        return os.path.join(self._output_dir(), filename)

    def mark_result(self, dfs_result, deadline=None):
        """Record raw DFS beams before formatter/grid validation can drop them."""
        self.inference_finished_unix = time.time()
        if deadline is not None:
            self.deadline_unix = float(deadline)
        for subkey_id, scored_beams in dfs_result:
            try:
                subkey = self.subkeys[int(subkey_id)]
            except (IndexError, TypeError, ValueError):
                continue
            try:
                self.raw_beam_counts[subkey] = len(scored_beams)
            except TypeError:
                self.raw_beam_counts[subkey] = 0
        self.deadline_reached = bool(
            self.deadline_unix is not None and self.inference_finished_unix >= self.deadline_unix
        )
        # The call interval includes prefill, unlike turbo_dfs's own clock.
        # This diagnostic cannot establish that search hit its internal cap.
        self.dfs_hard_cap_possible = bool(
            self.inference_started_unix is not None
            and self.inference_finished_unix - self.inference_started_unix >= self.hard_timeout_seconds
        )

    def _query_results(self):
        rows = []
        for subkey in self.subkeys:
            entries = list(self.decoded_by_subkey.get(subkey, ()))
            entries = entries[self._before_counts.get(subkey, 0):]
            valid_grid_count = 0
            for entry in entries:
                grid = entry.get("solution") if isinstance(entry, dict) else None
                try:
                    shape = tuple(getattr(grid, "shape", ()))
                    if not shape and isinstance(grid, (list, tuple)):
                        shape = (len(grid), len(grid[0])) if grid else ()
                    valid = (
                        len(shape) == 2
                        and all(0 < int(side) <= 30 for side in shape)
                    )
                except (TypeError, ValueError):
                    valid = False
                if valid:
                    valid_grid_count += 1
            rows.append({
                "subkey": subkey,
                "base_key": subkey.split(".", 1)[0],
                "beam_count": int(self.raw_beam_counts.get(subkey, 0)),
                "decoded_candidate_count": len(entries),
                "valid_grid_count": valid_grid_count,
                "empty_reason": (
                    None if valid_grid_count or not self.inference_started
                    else "no_complete_sequence_returned" if not self.raw_beam_counts.get(subkey, 0)
                    else "no_valid_grid"
                ),
            })
        return rows

    def _write(self, status, *, finished_unix=None, error=None):
        finished = time.time() if finished_unix is None else float(finished_unix)
        query_results = self._query_results()
        payload = {
            "format_version": 1,
            "schema": "nvarc-inference-batch-receipt-v1",
            "status": str(status),
            "rank": self.rank,
            "group_keys": self.group_keys,
            "group_label": self.group_label,
            "batch_index": self.batch_index,
            "subkeys": self.subkeys,
            "base_query_ids": list(dict.fromkeys(
                row["base_key"] for row in query_results
            )),
            "planned_count": len(self.subkeys),
            # A completed query may have zero candidates after the DFS cutoff.
            # Candidate coverage is reported separately and never substitutes
            # for execution completion.
            "completed_count": len(query_results) if status == "completed" else 0,
            "with_candidates_count": sum(
                1 for row in query_results if row["valid_grid_count"] > 0
            ),
            "started_unix": self.started_unix,
            "finished_unix": finished,
            "elapsed_seconds": max(0.0, finished - self.started_unix),
            "inference_started": bool(self.inference_started),
            "inference_finished_unix": self.inference_finished_unix,
            "inference_started_unix": self.inference_started_unix,
            "max_score": self.max_score,
            "deadline_unix": self.deadline_unix,
            "deadline_reached": bool(self.deadline_reached),
            "hard_timeout_seconds": self.hard_timeout_seconds,
            "dfs_hard_cap_possible": bool(self.dfs_hard_cap_possible),
            "partial": str(status) == "timed_out",
            "timeout_reason": (
                "group_deadline" if self.deadline_reached
                else None
            ),
            "query_results": query_results,
            "error": error,
        }
        output_dir = os.path.dirname(self.path)
        os.makedirs(output_dir, exist_ok=True)
        temporary = f"{self.path}.tmp.{os.getpid()}"
        with open(temporary, "w", encoding="utf-8") as handle:
            import json
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(temporary, self.path)

    def mark_inference_started(self, max_score, deadline=None):
        self.inference_started = True
        self.inference_started_unix = time.time()
        self.max_score = float(max_score)
        if deadline is not None:
            self.deadline_unix = float(deadline)

    def __enter__(self):
        self._write("started")
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        if exc_type is not None:
            error = f"{exc_type.__name__}: {exc_value}"
            self._write("error", error=error)
            return False
        status = (
            "timed_out" if self.inference_started and self.deadline_reached
            else "completed" if self.inference_started else "skipped"
        )
        self._write(status)
        return False


def _nvarc_inference_batch_receipt(rank, group_keys, group_label, batch_index, subkeys, decoded_by_subkey):
    return _NvarcInferenceBatchReceipt(
        rank=rank,
        group_keys=group_keys,
        group_label=group_label,
        batch_index=batch_index,
        subkeys=subkeys,
        decoded_by_subkey=decoded_by_subkey,
    )
'''


def _process_group_and_batch(source: str) -> tuple[ast.FunctionDef, ast.For]:
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "process_group"]
    if len(functions) != 1:
        raise ValueError("expected exactly one top-level process_group function")
    process_group = functions[0]
    loops = []
    for node in ast.walk(process_group):
        if not isinstance(node, ast.For):
            continue
        iterator = node.iter
        if not (isinstance(iterator, ast.Call)
                and isinstance(iterator.func, ast.Name)
                and iterator.func.id == "enumerate"
                and len(iterator.args) == 1
                and isinstance(iterator.args[0], ast.Name)
                and iterator.args[0].id == "batches"):
            continue
        target = node.target
        if not (isinstance(target, ast.Tuple) and len(target.elts) == 2
                and all(isinstance(elt, ast.Name) for elt in target.elts)
                and target.elts[0].id == "batch_index"
                and target.elts[1].id == "subkeys"):
            continue
        loops.append(node)
    if len(loops) != 1:
        raise ValueError("expected exactly one process_group inference batch loop")
    return process_group, loops[0]


def patch_arc_solver_source(source: str) -> str:
    """Wrap the frozen ``process_group`` inference loop with atomic receipts.

    The transformation is source-only and idempotent.  It finds the loop by
    AST shape rather than relying on a notebook cell or line number, inserts a
    context manager around the existing loop body, and marks the point just
    before the unchanged ``inference_turbo_dfs`` call.  All model calls,
    thresholds, candidate conversion, rescoring, and flush behavior remain
    byte-for-byte unchanged inside that wrapper.
    """
    if not isinstance(source, str):
        raise TypeError("arc_solver source must be text")
    if "_NvarcInferenceBatchReceipt" in source:
        compile(source, "arc_solver.py", "exec")
        return source
    process_group, loop = _process_group_and_batch(source)
    lines = source.splitlines(keepends=True)
    loop_index = loop.lineno - 1
    body_start = min(statement.lineno for statement in loop.body) - 1
    body_end = loop.end_lineno
    body_lines = range(body_start, body_end)
    dfs_indices = [
        index for index in body_lines
        if lines[index].lstrip().startswith("dfs_result = inference_turbo_dfs(")
    ]
    if len(dfs_indices) != 1:
        raise ValueError("expected exactly one inference_turbo_dfs call in batch body")
    dfs_index = dfs_indices[0]
    process_names = {
        node.id for node in ast.walk(process_group) if isinstance(node, ast.Name)
    }
    # The immutable runner computes a per-group deadline.  Keep the test
    # fixture's function-signature deadline compatible without copying or
    # rewriting the surrounding runner.
    deadline_name = (
        "group_end_time" if "group_end_time" in process_names else "end_time"
    )
    loop_indent = lines[loop_index][:len(lines[loop_index]) - len(lines[loop_index].lstrip())]
    body_indent = lines[body_start][:len(lines[body_start]) - len(lines[body_start].lstrip())]
    if not body_indent.startswith(loop_indent) or len(body_indent) <= len(loop_indent):
        raise ValueError("could not determine process_group batch body indentation")
    with_line = (
        f"{body_indent}with _nvarc_inference_batch_receipt("
        "rank, group_keys, group_label, batch_index, subkeys, decoded_by_subkey"
        ") as _nvarc_batch_receipt:\n"
    )
    mark_line = (
        f"{body_indent}    _nvarc_batch_receipt.mark_inference_started("
        f"max_score, {deadline_name})\n"
    )

    transformed = []
    for index, line in enumerate(lines):
        if index == process_group.lineno - 1:
            transformed.extend(_RECEIPT_HELPERS.lstrip("\n").splitlines(keepends=True))
            if transformed and not transformed[-1].endswith("\n"):
                transformed[-1] += "\n"
        if index == loop_index + 1:
            transformed.append(with_line)
        if body_start <= index < body_end:
            if index == dfs_index:
                transformed.append(mark_line)
            transformed.append("    " + line)
            if index == dfs_index:
                transformed.append(
                    "    " + body_indent
                    + f"_nvarc_batch_receipt.mark_result(dfs_result, deadline={deadline_name})\n"
                )
        else:
            transformed.append(line)
    result = "".join(transformed)
    compile(result, "arc_solver.py", "exec")
    return result


def patch_frozen_arc_solver_file(source_path: str | Path, output_path: str | Path) -> str:
    """Patch one frozen source file and return the SHA-256 of the output."""
    import hashlib
    source = Path(source_path).read_text(encoding="utf-8")
    patched = patch_arc_solver_source(source)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(patched, encoding="utf-8")
    return hashlib.sha256(patched.encode("utf-8")).hexdigest()


# Stable callback name for notebook builders.  Keep the descriptive name above
# for callers that use this module directly, while the short alias makes the
# graft contract explicit and avoids copying the current runner wholesale.
patch_solver = patch_arc_solver_source


__all__ = [
    "RECEIPT_SCHEMA",
    "patch_arc_solver_source",
    "patch_frozen_arc_solver_file",
    "patch_solver",
]
