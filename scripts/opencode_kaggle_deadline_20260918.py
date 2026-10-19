"""Global generation deadline; query execution/publication gets a separate reserve."""
from __future__ import annotations
import math


def stage_remaining_seconds(args, requested: float, now: float) -> float:
    """Never turn an exhausted deadline into a fresh one-second model request."""
    requested = float(requested)
    stop = float(getattr(args, "stop_at_unix", float("inf")))
    if math.isnan(requested) or math.isnan(stop):
        raise ValueError("NaN generation deadline")
    return max(0.0, min(requested, stop - now))


def scheduler_stop_unix(args, started: float) -> float:
    absolute = float(getattr(args, "global_stop_unix", float("inf")))
    if math.isnan(absolute) or absolute <= 0:
        raise ValueError("global-stop-unix must be a positive timestamp")
    relative = (started + args.deadline_seconds - max(0, args.final_buffer_seconds)
                if args.deadline_seconds > 0 else float("inf"))
    return min(absolute, relative)


def publication_deadline(started, maximum, reserve, now, budget):
    """Leave 120 seconds before the outer kill boundary for durable finalization."""
    stop = min(started + maximum - reserve, now + budget) - 120.0
    if not math.isfinite(stop) or stop <= now:
        raise RuntimeError("insufficient remaining time for solver plus publication")
    return stop
