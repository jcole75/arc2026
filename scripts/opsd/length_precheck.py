"""Frozen C1c first-24-output format screen, using only completion lengths."""
import statistics


def check_lengths(records, reference, count=24):
    completed = [r for r in records if not r.get("error")
                 and type((r.get("usage") or {}).get("completion_tokens")) is int]
    if len(completed) < count:
        return None
    completed = completed[:count]
    ref = {(r["task"], r["test_index"]): r["usage"]["completion_tokens"] for r in reference
           if not r.get("error") and type((r.get("usage") or {}).get("completion_tokens")) is int}
    paired = [ref[(r["task"], r["test_index"])] for r in completed if (r["task"], r["test_index"]) in ref]
    if not paired:
        raise ValueError("No arm (e) completion lengths for the format screen")
    median = statistics.median(r["usage"]["completion_tokens"] for r in completed)
    baseline = statistics.median(paired)
    return {"outputs": count, "candidate_median_completion_tokens": median,
            "arm_e_paired_median_completion_tokens": baseline, "paired_reference_outputs": len(paired),
            "arm_e_all_median_completion_tokens": statistics.median(ref.values()),
            "minimum_completion_tokens": 8000, "maximum_multiplier": 3,
            "passed": 8000 <= median <= 3 * baseline,
            "reason": "too_short" if median < 8000 else "too_long" if median > 3 * baseline else "passed",
            "outputs_checked": [[r["task"], r["test_index"]] for r in completed]}
