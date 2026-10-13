#!/usr/bin/env python3
"""Token-only smallest-first coverage replay; never reads answers/solutions.

Duplicate eval120's task mix twice, keep within-task output order, and account
for unfinished in-flight work. Terminal coverage includes cap-outs and is not
answer availability or accuracy. Later chain costs are frozen when caps change.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from order_policy_sim import OutputSample, simulate_schedule


def replay(challenges, costs, rates, seconds=40680):
    indexed = {(r["task"], r["test_index"]): r for r in costs["rows"] if r.get("attempt", 1) == 1}
    expected = {(t, i) for t, c in challenges.items() for i in range(len(c["test"]))}
    if set(indexed) != expected:
        raise ValueError("reference cost membership does not match the frozen panel")
    results = []
    for cap in (102400, 81920):
        samples, sizes = {}, {}
        missing = 0
        total = 0
        for task, challenge in challenges.items():
            outputs = []
            for index in range(len(challenge["test"])):
                row = indexed[task, index]
                natural = row["completion_tokens"]
                if natural is None:
                    natural = cap
                    missing += 1
                if type(natural) is not int or natural < 0:
                    raise ValueError("invalid completion-token count")
                total += min(natural, cap)
                outputs.append(OutputSample(natural, first_finish=row.get("finish") or "error"))
            for copy in (0, 1):
                identity = f"{task}:{copy}"
                samples[identity] = outputs
                sizes[identity] = len(json.dumps(challenge))
        for rate in rates:
            result = simulate_schedule(list(samples), samples, sizes, int(rate["streams"]),
                        float(rate["tok_s"]), seconds, first_cap=cap, launch_reserve=0,
                        hard_reserve=0, deadline_cap_tok_s=1000000, min_useful_tokens=0)
            result.pop("bank")
            # No answers are present; omit the meaningless answer counters.
            for key in ("outputs_answered", "followups_asked", "followups_returned"):
                result.pop(key)
            results.append({**rate, "cap": cap, "imputed_original_outputs": missing,
                "hidden_proxy_tasks": len(samples), "hidden_proxy_outputs": 2 * len(expected),
                "full_pass_capped_tokens": 2 * total,
                "token_budget_threshold_tok_s": 2 * total / seconds,
                "terminal_coverage": result["outputs_reached"] / (2 * len(expected)),
                "schedule": result})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--challenges", type=Path, required=True)
    p.add_argument("--costs", type=Path, required=True)
    p.add_argument("--rates", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    costs = json.loads(args.costs.read_text())
    if costs["sha256"] != "0ffcf79a1461d061d83cd2d8b35711d3481e3249246eb75ca1ebd5013fd18d19":
        raise ValueError("not the frozen arm-(e) reference")
    results = replay(json.loads(args.challenges.read_text()), costs, json.loads(args.rates.read_text()))
    result = {"at_ct": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "reference": {"source": costs["source"], "record_sha256": costs["sha256"]},
        "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.challenges, args.costs, args.rates)},
        "method": {"available_generation_seconds": 40680, "copies": 2, "task_order": "smallest serialized challenge first",
            "followups": False, "solutions_read": False, "extra_clock_reserves": 0,
            "missing_usage": "impute the cap", "unfinished_inflight_tokens": "spent; no terminal credit",
            "limits": "fixed task mix and later-turn costs; constant sustained tok/s; cap-outs are terminal, not valid answers or solves"},
        "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for row in results:
        print(row["name"], row["cap"], row["schedule"]["outputs_reached"], row["terminal_coverage"])


if __name__ == "__main__":
    main()
