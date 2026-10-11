#!/usr/bin/env python3
"""Offline scheduling and two-slot coverage projections from saved token records.

New CLI: order_policy_sim.py coverage --challenges C --solutions S --records R
  --followup-records SG1 SG2 --tok-s 12=308 16=370 18=395 32=200
  --proxy-task-count 80 --hidden-tasks 240

The smaller-task proxy is an assumption, not a hidden-data sample. Task
bootstraps preserve within-task output/turn correlation. Schedules and caps
never consult solutions; saved answers are scored only after scheduling ends.
The old positional P SOL CH invocation remains available for order-policy replay.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


def valid_grid(grid):
    return (isinstance(grid, list) and bool(grid) and grid != [[0]]
            and all(isinstance(row, list) and bool(row) and len(row) == len(grid[0])
                    and all(type(x) is int and 0 <= x <= 9 for x in row) for row in grid))


def jsonl(path):
    path = Path(path)
    if any(part.startswith("arc3-") for part in path.parts):
        raise ValueError(f"protected path: {path}")
    if path.is_dir():
        path = path / "records.jsonl"
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("record must be an object")
                rows.append(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def index_records(rows, attempt=None):
    indexed = {}
    for row in rows:
        if attempt is not None and (row.get("attempt", 1) != attempt or row.get("second_guess")):
            continue
        task = row.get("task", row.get("task_id"))
        index = row.get("test_index")
        if not isinstance(task, str) or type(index) is not int:
            raise ValueError("distribution requires task and scalar integer test_index per output")
        key = task, index
        if key in indexed:
            raise ValueError(f"duplicate output record: {key}; supply one first-attempt replicate")
        indexed[key] = row
    return indexed


@dataclass(frozen=True)
class OutputSample:
    first_tokens: int
    first_grid: object = None
    first_finish: str = "stop"
    second_tokens: int | None = None
    second_grid: object = None
    imputed: bool = False
    second_finish: str = "stop"

    def __post_init__(self):
        for field in ("first_grid", "second_grid"):
            if not valid_grid(getattr(self, field)):
                object.__setattr__(self, field, None)


def load_samples(challenges, records, followup_records=None, answers=None, missing_policy="cap", first_cap=102400):
    """Keep token cost and answer paired; never infer accuracy from token length."""
    primary = index_records(jsonl(records), attempt=1)
    followups = index_records(jsonl(followup_records)) if followup_records else {}
    submission = json.loads(Path(answers).read_text()) if answers else {}
    rec_dir = Path(records) if Path(records).is_dir() else Path(records).parent
    samples, diagnostics = {}, defaultdict(int)
    for task, challenge in challenges.items():
        values = []
        for index in range(len(challenge["test"])):
            key = task, index
            r, sg = primary.get(key, {}), followups.get(key, {})
            tokens = (r.get("usage") or {}).get("completion_tokens")
            imputed = tokens is None
            if imputed:
                if missing_policy == "error":
                    raise ValueError(f"missing token usage: {key}")
                tokens = first_cap
                diagnostics["imputed_outputs"] += 1
            if type(tokens) is not int or tokens < 0:
                raise ValueError(f"invalid completion_tokens: {key}")
            grid = r.get("grid")
            if task in submission and index < len(submission[task]):
                grid = submission[task][index].get("attempt_1")
            elif "first" in sg:
                grid = sg["first"]
            elif not imputed and "grid" not in r:
                trace = rec_dir / "traces" / f"{task}_{index}_a1.json.gz"
                if trace.exists():
                    from direct_arm import parse_grid  # pure parser; main is guarded
                    with gzip.open(trace, "rt") as fh:
                        grid = parse_grid(json.load(fh).get("content") or "")
                else:
                    raise ValueError(f"no saved first answer/trace for {key}; pass --answers or paired followup records")
            first_grid = grid if valid_grid(grid) and not imputed else None
            second_tokens = (sg.get("usage") or {}).get("completion_tokens")
            if sg and not sg.get("skipped") and second_tokens is None:
                diagnostics["followup_errors_without_usage"] += 1
                second_tokens = 16384  # conservative failed request cost; no answer
            if second_tokens is not None and (type(second_tokens) is not int or second_tokens < 0):
                raise ValueError(f"invalid followup completion_tokens: {key}")
            second_grid = sg.get("second", sg.get("grid"))
            values.append(OutputSample(tokens, first_grid, r.get("finish", r.get("finish_reason", "error")),
                                       second_tokens, second_grid if valid_grid(second_grid) else None, imputed,
                                       sg.get("finish", sg.get("finish_reason", "stop"))))
            diagnostics["outputs"] += 1
            diagnostics["observed_tokens"] += 0 if imputed else tokens
        samples[task] = values
    return samples, dict(diagnostics)


def choose_proxy(challenges, count):
    if not 1 <= count <= len(challenges):
        raise ValueError("proxy-task-count must be between 1 and the evaluation task count")
    return sorted(challenges, key=lambda task: (len(json.dumps(challenges[task])), task))[:count]


def simulate_schedule(task_ids, samples, sizes, streams, tok_s, seconds, first_cap=102400,
                      second_cap=16384, launch_reserve=1500, hard_reserve=60,
                      deadline_cap_tok_s=30, min_useful_tokens=49152):
    """One lane per task; first, SG, then next test input on that same lane.

    Aggregate sustained tok/s is a supplied calibration, not a speedup inferred
    from stream count. A lane runs at tok_s/streams, including the final drain.
    In-flight tokens consume budget but in-flight answers never enter the bank.
    """
    if streams <= 0 or tok_s <= 0 or seconds < 0:
        raise ValueError("streams and tok/s must be positive; seconds nonnegative")
    ordered = sorted(enumerate(task_ids), key=lambda item: (sizes[item[1]], item[1], item[0]))
    speed, hard_end = tok_s / streams, max(0, seconds - hard_reserve)
    launch_end = max(0, seconds - launch_reserve)
    events, active, bank, started = [], {}, defaultdict(list), set()
    terminal, asked, sg_returned, cap_hits = set(), 0, 0, 0
    used_tokens, completed_tasks, cursor, serial = 0.0, 0, 0, 0

    def launch(job, index, second, now):
        nonlocal serial, asked
        if now > launch_end or now >= hard_end:
            return False
        task = task_ids[job]
        sample = samples[task][index]
        cap = min(second_cap if second else first_cap, int(max(0, hard_end - now) * .95 * deadline_cap_tok_s))
        if cap < (2048 if second else min_useful_tokens):
            return False
        natural = sample.second_tokens if second else sample.first_tokens
        if natural is None:
            return False
        cost = min(cap, natural)
        grid = sample.second_grid if second else sample.first_grid
        grid = grid if natural <= cap else None
        key = job, index
        if second:
            asked += 1
        else:
            started.add(key)
        event = (now + cost / speed, serial, job, index, second, cost, grid,
                 not second and natural <= cap and sample.first_finish == "stop" and grid is not None,
                 natural > cap or (sample.second_finish if second else sample.first_finish) == "length")
        serial += 1
        active[job] = (now, cost)
        heapq.heappush(events, event)
        return True

    def next_task(now):
        nonlocal cursor
        while cursor < len(ordered):
            job, _ = ordered[cursor]
            cursor += 1
            if launch(job, 0, False, now):
                return True
        return False

    for _ in range(min(streams, len(ordered))):
        next_task(0)
    while events:
        end, _, job, index, second, cost, grid, sg_eligible, capped = heapq.heappop(events)
        if end > hard_end:
            break
        active.pop(job)
        used_tokens += cost
        key = job, index
        if not second:
            terminal.add(key)
        else:
            sg_returned += 1
        cap_hits += capped
        if grid is not None and grid not in bank[key]:
            bank[key].append(grid)
        if sg_eligible and launch(job, index, True, end):
            continue
        if index + 1 < len(samples[task_ids[job]]) and launch(job, index + 1, False, end):
            continue
        if index + 1 == len(samples[task_ids[job]]):
            completed_tasks += 1
        next_task(end)
    used_tokens += sum(min(cost, max(0, hard_end - when) * speed) for when, cost in active.values())
    return {"outputs_started": len(started), "outputs_reached": len(terminal),
            "outputs_answered": sum(bool(values) for values in bank.values()), "followups_asked": asked,
            "followups_returned": sg_returned, "cap_hits": cap_hits, "completion_tokens": used_tokens,
            "completed_tasks": completed_tasks, "bank": dict(bank)}


def score_bank(task_ids, bank, solutions, nvarc=None):
    """At most two distinct direct-first slots; no oracle union with displaced NVARC."""
    points, task_points = 0, []
    for job, task in enumerate(task_ids):
        solved = 0
        for index, truth in enumerate(solutions[task]):
            order = list(bank.get((job, index), []))
            if nvarc is not None:
                row = nvarc[task][index]
                for attempt in ("attempt_1", "attempt_2"):
                    grid = row.get(attempt)
                    if valid_grid(grid) and grid not in order:
                        order.append(grid)
            solved += truth in order[:2]
        points += solved
        task_points.append(solved / len(solutions[task]))
    total = sum(len(solutions[t]) for t in task_ids)
    return {"solved_outputs": points, "pass2_outputs": points / total,
            "pass2_task_macro": st.mean(task_points)}


def quantile(values, fraction):
    return sorted(values)[round((len(values) - 1) * fraction)]


def summarize(values):
    return {"mean": st.mean(values), "p05": quantile(values, .05), "p95": quantile(values, .95)}


def distribution_summary(samples, tasks, first_cap, second_cap):
    outputs = [s for task in tasks for s in samples[task]]
    tokens = [min(first_cap, s.first_tokens) for s in outputs]
    sg = [min(second_cap, s.second_tokens) for s in outputs if s.second_tokens is not None
          and s.first_tokens <= first_cap and s.first_finish == "stop" and valid_grid(s.first_grid)]
    return {"tasks": len(tasks), "outputs": len(outputs), "imputed_outputs": sum(s.imputed for s in outputs),
            "first_capped_tokens": sum(tokens), "first_mean": st.mean(tokens), "first_median": st.median(tokens),
            "first_p90": quantile(tokens, .9), "first_cap_hits": sum(s.first_tokens > first_cap or s.first_finish == "length" for s in outputs),
            "followups_eligible": len(sg), "followup_capped_tokens": sum(sg),
            "pipeline_mean_tokens_per_output": (sum(tokens) + sum(sg)) / len(outputs)}


def project(challenges, solutions, scenario_samples, rates, shares=(0, 1, 2, 5), proxy_count=80,
            hidden_tasks=240, replicates=500, seed=20261010, total_hours=12,
            startup_seconds=600, archive_reserve=120, first_cap=102400, second_cap=16384,
            launch_reserve=1500, hard_reserve=60, deadline_cap_tok_s=30,
            min_useful_tokens=49152, nvarc_by_share=None):
    if replicates <= 0 or hidden_tasks <= 0 or not scenario_samples:
        raise ValueError("positive replicates/hidden-tasks and at least one distribution required")
    if total_hours <= 0 or any(h < 0 or h >= total_hours for h in shares):
        raise ValueError("NVARC share must be nonnegative and less than total hours")
    if any(v < 0 for v in [startup_seconds, archive_reserve, launch_reserve, hard_reserve]) or min(first_cap, second_cap, deadline_cap_tok_s, min_useful_tokens) <= 0:
        raise ValueError("reserves must be nonnegative; caps and deadline rates positive")
    pool = choose_proxy(challenges, proxy_count)
    sizes = {t: len(json.dumps(challenges[t])) for t in challenges}
    if set(challenges) != set(solutions) or any(len(solutions[t]) != len(challenges[t]["test"]) for t in challenges):
        raise ValueError("challenge/solution task and output sets must match")
    rng = random.Random(seed)
    panels = [[rng.choice(pool) for _ in range(hidden_tasks)] for _ in range(replicates)]
    totals = [sum(len(challenges[t]["test"]) for t in panel) for panel in panels]
    rows = []
    for streams, tok_s in sorted(rates.items()):
        for share in shares:
            seconds = max(0, total_hours * 3600 - share * 3600 - startup_seconds - archive_reserve)
            metrics = defaultdict(list)
            for panel in panels:
                for samples in scenario_samples:
                    sim = simulate_schedule(panel, samples, sizes, streams, tok_s, seconds, first_cap, second_cap,
                                            launch_reserve, hard_reserve, deadline_cap_tok_s, min_useful_tokens)
                    for name, value in sim.items():
                        if name != "bank":
                            metrics[name].append(value)
                    for name, value in score_bank(panel, sim["bank"], solutions).items():
                        metrics["direct_" + name].append(value)
                    if nvarc_by_share and share in nvarc_by_share:
                        for name, value in score_bank(panel, sim["bank"], solutions, nvarc_by_share[share]).items():
                            metrics["merged_" + name].append(value)
            rows.append({"streams": streams, "tok_s": tok_s, "nvarc_hours": share,
                         "direct_seconds": seconds, "token_capacity": max(0, seconds - hard_reserve) * tok_s,
                         **{name: summarize(values) for name, values in metrics.items()}})
    return {"schema": "task-c3-coverage-v1", "proxy": "smallest evaluation tasks by serialized challenge characters; not hidden data",
            "proxy_task_count": proxy_count, "eval_task_count": len(challenges), "hidden_tasks_assumed": hidden_tasks,
            "proxy_task_ids": pool, "expected_total_outputs": summarize(totals),
            "distribution": [distribution_summary(s, pool, first_cap, second_cap) for s in scenario_samples],
            "replicates": replicates, "followup_scenarios": len(scenario_samples), "seed": seed,
            "settings": {"total_hours": total_hours, "startup_seconds": startup_seconds, "archive_reserve": archive_reserve,
                         "first_cap": first_cap, "second_cap": second_cap, "launch_reserve": launch_reserve,
                         "hard_reserve": hard_reserve, "deadline_cap_tok_s": deadline_cap_tok_s,
                         "min_useful_tokens": min_useful_tokens},
            "assumptions": ["tok/s is a supplied sustained aggregate calibration; final drain uses tok/s divided by streams",
                            "saved later chain turns stay fixed when an earlier turn is capped; no counterfactual chain generation",
                            "follow-up pass@2 uses a same-conversation second guess, not two independent draws",
                            "unreached and capped outputs are wrong for direct pass@2; task-macro weights each task equally",
                            "NVARC share changes available clock; merged pass@2 requires measured share-specific NVARC submissions",
                            "p05-p95 is task-mix resampling spread conditional on saved runs, not hidden-score confidence"],
            "rows": rows}


def coverage_markdown(result):
    lines = [f"Proxy: {result['proxy_task_count']}/{result['eval_task_count']} smallest evaluation tasks; "
             f"{result['hidden_tasks_assumed']} assumed hidden tasks, {result['expected_total_outputs']['mean']:.2f} expected outputs.",
             "", "| streams | tok/s | NVARC h | first returns (p05–p95) | first starts | answered | SG asked | direct pass@2 output | direct pass@2 task-macro |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["rows"]:
        c = r["outputs_reached"]
        lines.append(f"| {r['streams']} | {r['tok_s']:g} | {r['nvarc_hours']:g} | {c['mean']:.2f} ({c['p05']:.0f}–{c['p95']:.0f}) "
                     f"| {r['outputs_started']['mean']:.2f} | {r['outputs_answered']['mean']:.2f} | {r['followups_asked']['mean']:.2f} "
                     f"| {r['direct_pass2_outputs']['mean']:.2%} | {r['direct_pass2_task_macro']['mean']:.2%} |")
    merged = [r for r in result["rows"] if "merged_pass2_outputs" in r]
    if merged:
        lines.extend(["", "Measured NVARC submissions, merged with two distinct direct-first slots:", "",
                      "| streams | NVARC h | merged output pass@2 | merged task-macro pass@2 |",
                      "|---:|---:|---:|---:|"])
        for r in merged:
            lines.append(f"| {r['streams']} | {r['nvarc_hours']:g} | {r['merged_pass2_outputs']['mean']:.2%} "
                         f"| {r['merged_pass2_task_macro']['mean']:.2%} |")
    return "\n".join(lines)


def coverage_cli(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True, help="offline host scoring only")
    parser.add_argument("--records", "--token-distribution", dest="records", type=Path, required=True)
    parser.add_argument("--followup-records", type=Path, nargs="+")
    parser.add_argument("--answers", type=Path, help="optional first-attempt submission; otherwise paired SG first grids or traces")
    parser.add_argument("--tok-s", nargs="+", required=True, help="aggregate rates: 12=308 16=370 18=395 32=200; or one common rate")
    parser.add_argument("--streams", type=int, nargs="+", default=[12, 16, 18, 32])
    parser.add_argument("--nvarc-hours", type=float, nargs="+", default=[0, 1, 2, 5])
    parser.add_argument("--nvarc-submission", nargs="*", default=[], help="optional measured H=PATH per share for direct-first merged pass@2")
    parser.add_argument("--proxy-task-count", type=int, default=80)
    parser.add_argument("--hidden-tasks", type=int, default=240)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--total-hours", type=float, default=12)
    parser.add_argument("--startup-seconds", type=float, default=600)
    parser.add_argument("--archive-reserve", type=float, default=120)
    parser.add_argument("--first-cap", type=int, default=102400)
    parser.add_argument("--second-cap", type=int, default=16384)
    parser.add_argument("--launch-reserve", type=float, default=1500)
    parser.add_argument("--hard-reserve", type=float, default=60)
    parser.add_argument("--deadline-cap-tok-s", type=float, default=30)
    parser.add_argument("--min-useful-tokens", type=int, default=49152)
    parser.add_argument("--missing-policy", choices=["cap", "error"], default="cap")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)
    try:
        paths = [args.challenges, args.solutions, args.records, *(args.followup_records or []),
                 *([args.answers] if args.answers else []),
                 *(Path(mapping.split("=", 1)[1]) for mapping in args.nvarc_submission)]
        if any(part.startswith("arc3-") for path in paths for part in path.parts):
            raise ValueError("protected arc3- path")
        rates = ({n: float(args.tok_s[0]) for n in args.streams} if len(args.tok_s) == 1 and "=" not in args.tok_s[0]
                 else {int(n): float(rate) for n, rate in (s.split("=", 1) for s in args.tok_s)})
        if set(rates) != set(args.streams) or any(n <= 0 or not math.isfinite(rate) or rate <= 0 for n, rate in rates.items()):
            raise ValueError("supply a positive finite tok/s for each requested stream count")
        ch, sol = json.loads(args.challenges.read_text()), json.loads(args.solutions.read_text())
        nvarc, source_files = {}, [args.challenges, args.solutions, args.records]
        for mapping in args.nvarc_submission:
            hours, path = mapping.split("=", 1)
            submission = json.loads(Path(path).read_text())
            if any(t not in submission or len(submission[t]) != len(ch[t]["test"]) for t in ch):
                raise ValueError(f"NVARC submission does not cover challenge outputs: {path}")
            nvarc[float(hours)] = submission
            source_files.append(Path(path))
        scenarios, diagnostics = [], []
        for followup in args.followup_records or [None]:
            samples, diagnostic = load_samples(ch, args.records, followup, args.answers, args.missing_policy, args.first_cap)
            scenarios.append(samples)
            diagnostics.append(diagnostic)
            if followup:
                source_files.append(followup)
        if args.answers:
            source_files.append(args.answers)
        result = project(ch, sol, scenarios, rates, args.nvarc_hours, args.proxy_task_count, args.hidden_tasks,
                         args.replicates, args.seed, args.total_hours, args.startup_seconds, args.archive_reserve,
                         args.first_cap, args.second_cap, args.launch_reserve, args.hard_reserve,
                         args.deadline_cap_tok_s, args.min_useful_tokens, nvarc)
        result["load_diagnostics"] = diagnostics
        result["source_sha256"] = {str(p): hashlib.sha256((p / "records.jsonl" if p.is_dir() else p).read_bytes()).hexdigest() for p in source_files}
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2) if args.format == "json" else coverage_markdown(result))


# The existing positional order-policy replay is defined below.

def legacy(panel, solutions, challenges):
    P, SOL, CH = str(panel), str(solutions), str(challenges)
    sol = json.load(open(SOL)); ch = json.load(open(CH))
    nv = json.load(open(f"{P}/nvarc93k_sub.json"))
    kg = {(r["task_id"], int(r["test_index"])): r.get("top1_score") for r in json.load(open(f"{P}/nvarc_kgmon_admission.json"))["scores"]}
    runs = [(f"{P}/unc_sub.json", f"{P}/unc_rec.jsonl"), (f"{P}/dc/submission.json", f"{P}/dc/records.jsonl"),
            (f"{P}/ssm16/submission.json", f"{P}/ssm16/records.jsonl")]
    ok = lambda g: isinstance(g, list) and g and g != [[0]]
    outs = [(t, i) for t in sol for i in range(len(sol[t]))]
    size = {t: len(json.dumps(ch[t])) for t in sol}
    scen = []
    for sub_f, rec_f in runs:
        s = json.load(open(sub_f)); tok = {}
        for r in map(json.loads, open(rec_f)):
            tok[(r["task"], r["test_index"], r["attempt"])] = (r.get("usage") or {}).get("completion_tokens", 0)
        for a in (1, 2):
            scen.append({o: (s[o[0]][o[1]].get(f"attempt_{a}"), tok.get((o[0], o[1], a), 90000)) for o in outs})


    def nv_pair(o):
        r = nv[o[0]][o[1]]
        return [r.get("attempt_1"), r.get("attempt_2")]


    def solved(o, b, covered):
        n1, n2 = nv_pair(o); truth = sol[o[0]][o[1]]
        if covered and ok(b):
            final = [n1 if ok(n1) else b, b if ok(n1) and b != n1 else (n2 if ok(n1) else (n2 if ok(n2) else None))]
            if not ok(n1):
                final = [b, n2 if ok(n2) and n2 != b else None]
        else:
            final = [n1, n2]
        return truth in [g for g in final if ok(g)]


    empty = {o: not (ok(nv_pair(o)[0]) and ok(nv_pair(o)[1])) for o in outs}
    ks = sorted(v for v in kg.values() if v is not None)
    hi = ks[int(0.7 * len(ks))] if ks else 1e9


    def loo_rates(sc, task):  # leave-one-task-out P(27B correct) and mean tokens by size tertile
        others = [o for o in outs if o[0] != task]
        cut = sorted(size[o[0]] for o in others); t1, t2 = cut[len(cut) // 3], cut[2 * len(cut) // 3]
        band = lambda t: 0 if size[t] <= t1 else (1 if size[t] <= t2 else 2)
        acc = defaultdict(list); tk = defaultdict(list)
        for o in others:
            g, n = sc[o]; acc[band(o[0])].append(g == sol[o[0]][o[1]]); tk[band(o[0])].append(n)
        # Tiny fixtures can leave a size band empty; fall back to the other tasks.
        return lambda t: (st.mean(acc[band(t)] or [sc[o][0] == sol[o[0]][o[1]] for o in others]),
                          st.mean(tk[band(t)] or [sc[o][1] for o in others]))


    policies = {
        "current: NVARC holes first, then smallest task": lambda o, sc: (not empty[o], size[o[0]], o),
        "smallest task first": lambda o, sc: (size[o[0]], o),
        "defer NVARC-confident (top 30% KGMon) to last": lambda o, sc: (not empty[o], (kg.get(o) or -1e9) >= hi, size[o[0]], o),
    }


    def ev_key(o, sc):
        p, n = loo_rates(sc, o[0])(o[0])
        pn = 0.0 if empty[o] else (0.54 if (kg.get(o) or -1e9) >= hi else 0.15)  # prior: KGMon top vs rest bands
        return (-(p * (1 - pn)) / max(n, 1), o)


    policies["expected solves per token (leave-one-task-out)"] = ev_key
    for frac in (0.3, 0.42, 0.55):
        print(f"budget = {frac:.0%} of all first-attempt tokens")
        for name, key in policies.items():
            res = []
            for sc in scen:
                budget = frac * sum(n for _, n in sc.values()); used = 0; cov = set()
                for o in sorted(outs, key=lambda o: key(o, sc)):
                    if used + sc[o][1] > budget:
                        continue
                    used += sc[o][1]; cov.add(o)
                res.append(sum(solved(o, sc[o][0], o in cov) for o in outs))
            print(f"  {name:50s} {st.mean(res):5.2f} / {len(outs)}   (min {min(res)}, max {max(res)}, covered ~{len(cov)})")
    print("NVARC alone:", sum(solved(o, None, False) for o in outs), "/", len(outs))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "coverage":
        coverage_cli(argv[1:])
    elif len(argv) == 3 and not argv[0].startswith("-"):
        legacy(*argv)
    else:
        raise SystemExit("usage: order_policy_sim.py coverage --help OR P SOL CH")


if __name__ == "__main__":
    main()
