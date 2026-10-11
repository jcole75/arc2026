"""Build aggregate inputs with the existing C3 scheduler; stdlib, CPU only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

from scripts import order_policy_sim as sim


def safe_path(path: Path) -> Path:
    if any(p.startswith("arc3-") for p in path.parts + path.resolve().parts):
        raise ValueError("protected path")
    return path


def bank_metrics(panel, bank, solutions):
    """Host scoring after scheduling, with both output and equal-task weights."""
    total = sum(len(solutions[t]) for t in panel)
    result = defaultdict(float)
    for job, task in enumerate(panel):
        for index, truth in enumerate(solutions[task]):
            grids = bank.get((job, index), [])
            for weighting, weight in [("macro", 1 / (len(panel) * len(solutions[task]))),
                                      ("outputs", 1 / total)]:
                result[f"{weighting}_first"] += weight * bool(grids)
                result[f"{weighting}_second"] += weight * (len(grids) >= 2)
                result[f"{weighting}_first_correct"] += weight * (bool(grids) and grids[0] == truth)
                result[f"{weighting}_followup_gain"] += weight * (len(grids) >= 2 and grids[0] != truth and grids[1] == truth)
    return dict(result)


def build(challenges, solutions, scenarios, rates, shares, proxy_counts,
          hidden_tasks=240, replicates=500, seed=20261010):
    if set(challenges) != set(solutions) or any(len(solutions[t]) != len(challenges[t]["test"]) for t in challenges):
        raise ValueError("challenge/solution outputs must match")
    if not scenarios or hidden_tasks <= 0 or replicates <= 0:
        raise ValueError("positive panels/replicates and at least one replay required")
    if any(not 0 <= h < 11.8 for h in shares):
        raise ValueError("share must leave direct time in the 12-hour clock")
    if any(n <= 0 or rate <= 0 for n, rate in rates):
        raise ValueError("positive streams and throughput required")
    sizes = {t: len(json.dumps(v)) for t, v in challenges.items()}
    first_only = {t: [replace(o, second_tokens=None, second_grid=None) for o in values]
                  for t, values in scenarios[0].items()}
    # Both replays must share the same primary cost/answer/finish distribution.
    for scenario in scenarios[1:]:
        stripped = {t: [replace(o, second_tokens=None, second_grid=None, second_finish="stop") for o in values]
                    for t, values in scenario.items()}
        reference = {t: [replace(o, second_finish="stop") for o in values] for t, values in first_only.items()}
        if stripped != reference:
            raise ValueError("follow-up replays do not share one primary replicate")
    rows = []
    for proxy in proxy_counts:
        pool = sim.choose_proxy(challenges, proxy)
        rng = random.Random(seed)
        panels = [[rng.choice(pool) for _ in range(hidden_tasks)] for _ in range(replicates)]
        for streams, rate in rates:
            for hours in shares:
                for pipeline, replays in [("no_sg", [first_only]), ("sg", scenarios)]:
                    metrics = defaultdict(list)
                    for panel in panels:
                        for replay in replays:
                            schedule = sim.simulate_schedule(panel, replay, sizes, streams, rate,
                                                             43200 - hours * 3600 - 720)
                            total = sum(len(solutions[t]) for t in panel)
                            metrics["total_outputs"].append(total)
                            for name in ("outputs_reached", "outputs_answered", "followups_asked", "completion_tokens"):
                                metrics[name].append(schedule[name])
                            for name, value in bank_metrics(panel, schedule["bank"], solutions).items():
                                metrics[name].append(value)
                    rows.append({"proxy_count": proxy, "streams": streams, "tok_s": rate,
                                 "hours": hours, "pipeline": pipeline,
                                 **{k: sim.summarize(v) for k, v in metrics.items()}})
    return {"schema": "task-c6-curves-v1", "seed": seed, "replicates": replicates,
            "hidden_tasks_assumed": hidden_tasks, "sg_replays": len(scenarios),
            "clock": {"hours": 12, "startup_seconds": 600, "archive_seconds": 120,
                      "launch_reserve": 1500, "hard_reserve": 60,
                      "first_cap": 102400, "sg_cap": 16384},
            "warning": "Public cost/task proxy; returned valid answers, not inferred hidden receipts. Quantiles are conditional task-mix spread.",
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--followups", type=Path, nargs="+", required=True)
    parser.add_argument("--rates", nargs="+", default=["12=308", "16=370", "18=395", "32=264", "32=328"])
    parser.add_argument("--shares", type=float, nargs="+", default=[0, 1, 2.3, 5])
    parser.add_argument("--proxies", type=int, nargs="+", default=[60, 80, 120])
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = [args.challenges, args.solutions, args.records, *args.followups]
        for path in [*inputs, args.out]:
            safe_path(path)
        ch, sol = json.loads(args.challenges.read_text()), json.loads(args.solutions.read_text())
        scenarios, diagnostics = [], []
        for followup in args.followups:
            samples, diagnostic = sim.load_samples(ch, args.records, followup)
            scenarios.append(samples)
            diagnostics.append(diagnostic)
        rates = [(int(n), float(v)) for n, v in (item.split("=") for item in args.rates)]
        result = build(ch, sol, scenarios, rates, args.shares, args.proxies, replicates=args.replicates)
        result["load_diagnostics"] = diagnostics
        result["source_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [*inputs, Path(sim.__file__), Path(__file__)]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(result['rows'])} aggregate curves to {args.out}")


if __name__ == "__main__":
    main()
