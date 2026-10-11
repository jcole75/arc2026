#!/usr/bin/env python3
"""Read direct-notebook receipts without labels, GPUs, or network access.

Accept an extracted output bundle or its run directory. Terminal records prove
returned requests, not all launches: interrupted in-flight requests are unlogged.
vLLM timestamps without a zone are interpreted as UTC (override with --log-zone).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

CENTRAL = ZoneInfo("America/Chicago")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r"(?<!\d)(?:(\d{4})-)?(\d{2})-(\d{2})[ T](\d{2}:\d{2}:\d{2})(?:[.,](\d+))?")
RATE = re.compile(r"Avg generation throughput:\s*([\d.]+)\s*(?:tokens|tok)/s", re.I)
PREEMPT_COUNTER = re.compile(
    r"(?:total_num_cumulative_preemptions?\s*[=:]|total (?:number of |num )?preemptions?\s*[:=])\s*(\d+)", re.I
)


def valid_grid(grid):
    return (isinstance(grid, list) and bool(grid) and grid != [[0]]
            and all(isinstance(row, list) and len(row) == len(grid[0]) and bool(row)
                    and all(type(x) is int and 0 <= x <= 9 for x in row) for row in grid))


def safe_files(root):
    """Prune protected names and symlinks before descending; only index paths."""
    if any(part.startswith("arc3-") for part in root.parts):
        raise ValueError(f"protected path: {root}")
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith("arc3-")
                         and not (Path(directory) / d).is_symlink())
        for name in sorted(files):
            p = Path(directory) / name
            if not name.startswith("arc3-") and not p.is_symlink():
                yield p


def read_records(path, warnings):
    rows = []
    if path is None:
        warnings.append("records.jsonl missing: launch/return coverage unknown")
        return None
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected object")
            rows.append(row)
        except (ValueError, json.JSONDecodeError) as exc:
            warnings.append(f"{path.name}:{number}: ignored malformed record ({exc})")
    return rows


def log_windows(log, start=None, finish=None, window_seconds=600, log_zone="UTC", year=2026):
    """Integrate logged decode rates over their preceding logger intervals.

    Counters, rather than warning-line counts, recover sampled preemption totals.
    Counter jumps are assigned to their observation window; resets start a new
    segment. No rate is extrapolated over missing samples or after the last one.
    """
    zone = ZoneInfo(log_zone)
    events, samples, previous, counters = [], [], {}, {}
    cadence = defaultdict(list)
    anchor = datetime.fromtimestamp(start, timezone.utc) if start is not None else None
    for line in log.splitlines():
        line = ANSI.sub("", line)
        stamp = STAMP.search(line)
        if not stamp:
            continue
        explicit_year, month, day, clock, fraction = stamp.groups()
        years = [int(explicit_year)] if explicit_year else ([anchor.year - 1, anchor.year, anchor.year + 1] if anchor else [year])
        choices = []
        for y in years:
            try:
                choices.append(datetime.fromisoformat(f"{y}-{month}-{day}T{clock}").replace(tzinfo=zone).timestamp()
                               + float("0." + (fraction or "0")))
            except ValueError:
                pass
        if not choices:
            continue
        ts = min(choices, key=lambda t: abs(t - anchor.timestamp())) if anchor else choices[0]
        anchor = datetime.fromtimestamp(ts, timezone.utc)
        engine_match = re.search(r"Engine\s+(\w+)", line)
        engine = engine_match.group(1) if engine_match else "000"
        rate = RATE.search(line)
        if rate:
            if engine in previous and 0 < ts - previous[engine] <= 60:
                cadence[engine].append(ts - previous[engine])
            running = re.search(r"Running:\s*(\d+)", line)
            kv = re.search(r"(?:GPU )?KV cache usage:\s*([\d.]+)%", line)
            samples.append((ts, engine, float(rate.group(1)), int(running.group(1)) if running else None,
                            float(kv.group(1)) if kv else None))
            previous[engine] = ts
        count = PREEMPT_COUNTER.search(line)
        if count:
            value = int(count.group(1))
            before = counters.get(engine, 0)
            events.append((ts, value - before if value >= before else value))
            counters[engine] = value
        elif re.search(r"(?:is|was|being) preempted|Preempting (?:request|sequence)", line, re.I):
            events.append((ts, 1))
    if start is None:
        start = min((s[0] for s in samples), default=min((e[0] for e in events), default=0)) - 10
    if finish is None:
        finish = max((s[0] for s in samples), default=max((e[0] for e in events), default=start))
    if finish < start:
        raise ValueError("log interval ends before it starts")
    widths = {e: sorted(v)[len(v) // 2] for e, v in cadence.items()}
    bins = []
    for index in range(math.ceil((finish - start) / window_seconds)):
        lo, hi = start + index * window_seconds, min(finish, start + (index + 1) * window_seconds)
        tokens = observed = running_sum = running_time = 0.0
        kv_values = []
        seen = set()
        for ts, engine, rate, running, kv in samples:
            if (ts, engine) in seen:
                continue
            seen.add((ts, engine))
            overlap = max(0, min(hi, ts) - max(lo, ts - widths.get(engine, 10)))
            tokens += rate * overlap
            observed += overlap
            if running is not None:
                running_sum += running * overlap
                running_time += overlap
            if overlap and kv is not None:
                kv_values.append(kv)
        bins.append({"start_minutes": (lo - start) / 60, "end_minutes": (hi - start) / 60,
                     "logged_tokens": round(tokens, 2), "sample_seconds": observed,
                     "tok_s": round(tokens / (hi - lo), 2) if observed else None,
                     "running_mean": round(running_sum / running_time, 2) if running_time else None,
                     "kv_max_percent": max(kv_values, default=None),
                     "preemptions": sum(n for ts, n in events if lo <= ts < hi or (ts == finish == hi))})
    return {"windows": bins, "preemptions": sum(b["preemptions"] for b in bins),
            "samples": len(samples), "log_zone": log_zone,
            "generation_tok_s": round(sum(b["logged_tokens"] for b in bins) / (finish - start), 2)
            if bins and any(b["sample_seconds"] for b in bins) else None}


def slot_sources(published, direct, slots, second_guess=False):
    """Count matching candidate origins; equal grids retain explicit ambiguity."""
    counts, details = Counter(), []
    baseline = slots.get("slots", slots)
    for task, rows in published.items():
        for index, row in enumerate(rows):
            nv = (baseline.get(task) or [])
            nv = nv[index] if index < len(nv) else {}
            dr = direct.get(task) or []
            dr = dr[index] if index < len(dr) else {}
            for attempt in ("attempt_1", "attempt_2"):
                grid = row.get(attempt)
                matches = []
                if valid_grid(grid):
                    for a in ("attempt_1", "attempt_2"):
                        if grid == dr.get(a):
                            matches.append("27B_sg" if a == "attempt_2" and second_guess else f"27B_a{a[-1]}")
                        candidate = nv.get(a)
                        if isinstance(candidate, dict) and candidate.get("keep") and grid == candidate.get("grid"):
                            matches.append(f"NVARC_a{a[-1]}")
                source = "+".join(sorted(matches)) if matches else ("unknown" if valid_grid(grid) else "empty")
                counts[source] += 1
                details.append({"task": task, "test_index": index, "slot": attempt, "source": source})
    return {"counts": dict(sorted(counts.items())), "slots": details}


def analyze_bundle(root, window_seconds=600, log_zone="UTC", year=2026):
    root = Path(root).resolve()
    files = list(safe_files(root))
    runs = sorted({p.parent for p in files if p.name in {"DIRECT_FINISHED.json", "FINAL_RECEIPT.json"}})
    if not runs:
        return [{"bundle": str(root), "run_id": root.name, "warnings": ["no direct/final receipt found"], "available": False}]
    results = []
    for run in runs:
        warnings, sources = [], {}

        def read(name, required=False, direct=False):
            candidates = ([run / "direct" / name] if direct else [run / name])
            parent = run
            while parent != root and root in parent.parents:
                parent = parent.parent
                candidates.append(parent / name)
            if run == root and not direct:
                # A caller may pass the run directory while NVARC receipts live one level up.
                candidates.append(root.parent / name)
            p = next((p for p in candidates if p.is_file() and not p.is_symlink()), None)
            if p is None:
                if required:
                    warnings.append(f"{name} missing")
                return None
            sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
            if name == "records.jsonl":
                return read_records(p, warnings)
            try:
                return json.loads(p.read_text())
            except (ValueError, json.JSONDecodeError) as exc:
                warnings.append(f"{name} malformed: {exc}")
                return None

        final = read("FINAL_RECEIPT.json", True) or {}
        phase = read("DIRECT_FINISHED.json", True) or final.get("phases", {}).get("competition", {})
        canonical = read("canonical_nvarc_primary_receipt.json") or {}
        process = read("nvarc_primary_process_receipt.json") or {}
        nvarc_seconds = canonical.get("primary_elapsed_seconds")
        nvarc_source = "canonical_nvarc_primary_receipt.json:primary_elapsed_seconds"
        if nvarc_seconds is None:
            if process.get("finished_unix") is not None and process.get("started_unix") is not None:
                nvarc_seconds = process["finished_unix"] - process["started_unix"]
                nvarc_source = "nvarc_primary_process_receipt.json:finished-started (process only)"
            else:
                nvarc_source = None
                warnings.append("NVARC timing missing; FINAL training_phase_seconds is not NVARC wall time")
        records = read("records.jsonl", True, direct=True)
        rows = records or []
        terminal = [r for r in rows if not r.get("skipped")]
        first = [r for r in terminal if not r.get("second_guess")]
        sg = [r for r in terminal if r.get("second_guess")]
        output_key = lambda r: (r.get("task", r.get("task_id")), str(r.get("test_index")))
        cap_hits = Counter("second_guess" if r.get("second_guess") else "first_or_independent"
                           for r in terminal if r.get("finish", r.get("finish_reason")) == "length")
        if records is not None and phase.get("requests") not in (None, len(rows)):
            warnings.append(f"receipt requests={phase['requests']} differs from record rows={len(rows)}")
        if records is not None and phase.get("capped") not in (None, sum(cap_hits.values())):
            warnings.append("receipt cap count differs from terminal records")
        if phase.get("timed_out") or phase.get("returncode") not in (None, 0):
            warnings.append("direct phase interrupted/failed: terminal counts are lower bounds")
        slots = read("nvarc_slot_report.json", True)
        published = read("submission.json", True)
        direct = read("submission.json", True, direct=True)
        fill = slot_sources(published, direct, slots, bool(sg) or "--second-guess" in phase.get("argv", [])) if all(x is not None for x in [slots, published, direct]) else None
        checkpoint_sha = final.get("submission_checkpoint", {}).get("sha256")
        if checkpoint_sha and published is not None:
            if sources.get(str(run / "submission.json")) != checkpoint_sha:
                warnings.append("run submission bytes differ from FINAL checkpoint hash; verify published copy")
        start, finish = phase.get("started_unix"), phase.get("finished_unix")
        log_path = run / "vllm_server.log"
        logging = None
        if log_path.is_file():
            sources[str(log_path)] = hashlib.sha256(log_path.read_bytes()).hexdigest()
            logging = log_windows(log_path.read_text(errors="replace"), start, finish, window_seconds, log_zone, year)
        else:
            warnings.append("vllm_server.log missing: preemptions and decode throughput unknown")
        if logging and logging["generation_tok_s"] is None:
            warnings.append("no throughput samples in direct phase")
        results.append({"available": True, "bundle": str(root), "run_id": final.get("run_id", run.name),
                        "mode": final.get("competition", {}).get("mode", "unknown"),
                        "started_central": datetime.fromtimestamp(start, CENTRAL).isoformat() if start else None,
                        "nvarc_seconds": nvarc_seconds, "nvarc_seconds_source": nvarc_source,
                        "direct_seconds": finish - start if start is not None and finish is not None else None,
                        "target_outputs": phase.get("target_count"),
                        "outputs_reached": len({output_key(r) for r in first}) if records is not None else None,
                        "outputs_answered": len({output_key(r) for r in first if r.get("parsed")}) if records is not None else None,
                        "followups_asked": len(sg) if records is not None else None,
                        "coverage_definition": "distinct terminal primary outputs; unlogged in-flight launches excluded",
                        "cap_hits": dict(cap_hits) if records is not None else None,
                        "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in rows) if records is not None else None,
                        "slot_sources": fill, "nvarc_slot_summary": (slots or {}).get("summary"),
                        "filled_slots": phase.get("filled_slots"), "replaced_slots": phase.get("replaced_slots"),
                        "server_log": logging, "warnings": warnings, "source_sha256": sources})
    return results


def markdown(results):
    lines = ["| bundle | NVARC s | reached / targets | answered | SG asked | caps | preemptions | log tok/s | slot sources |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    number = lambda n: "unknown" if n is None else f"{n:.2f}" if isinstance(n, float) else str(n)
    for r in results:
        log = r.get("server_log") or {}
        counts = (r.get("slot_sources") or {}).get("counts", {})
        caps = r.get("cap_hits")
        lines.append("| " + " | ".join([Path(r["bundle"]).parent.name if Path(r["bundle"]).name == "out" else Path(r["bundle"]).name,
            number(r.get("nvarc_seconds")), f"{number(r.get('outputs_reached'))} / {number(r.get('target_outputs'))}",
            number(r.get("outputs_answered")), number(r.get("followups_asked")), number(sum(caps.values()) if caps is not None else None),
            number(log.get("preemptions")), number(log.get("generation_tok_s")), ", ".join(f"{k}={v}" for k, v in counts.items()) or "unknown"]) + " |")
    for r in results:
        lines.append(f"\n{r['run_id']}: {r.get('mode', 'unknown')}\n")
        log = r.get("server_log") or {}
        for w in log.get("windows", []):
            lines.append(f"- {w['start_minutes']:.2f}–{w['end_minutes']:.2f} min: {number(w['tok_s'])} tok/s, "
                         f"preemptions {w['preemptions']}, sample seconds {w['sample_seconds']:.2f}, "
                         f"mean running {number(w['running_mean'])}, max KV {number(w['kv_max_percent'])}%")
        lines.extend(f"- Warning: {w}" for w in r["warnings"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--format", choices=["json", "markdown"], default="markdown")
    parser.add_argument("--window-seconds", type=int, default=600)
    parser.add_argument("--log-zone", default="UTC")
    parser.add_argument("--year", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.window_seconds <= 0:
        parser.error("window seconds must be positive")
    results = [r for bundle in args.bundles for r in analyze_bundle(bundle, args.window_seconds, args.log_zone, args.year)]
    print(json.dumps(results, indent=2) if args.format == "json" else markdown(results))


if __name__ == "__main__":
    main()
