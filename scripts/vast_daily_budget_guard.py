#!/usr/bin/env python3
"""Fail closed before a Vast rental would exceed the ARC daily budget."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo


API_ROOT = "https://console.vast.ai/api"


def load_env(path: Path) -> None:
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def request_json(url: str, token: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def local_day_bounds(now: datetime, zone: ZoneInfo) -> tuple[int, int, str]:
    local_now = now.astimezone(zone)
    start_local = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    end_local = start_local + timedelta(days=1)
    return (
        int(start_local.astimezone(timezone.utc).timestamp()),
        int(end_local.astimezone(timezone.utc).timestamp()) - 1,
        start_local.date().isoformat(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--daily-limit", type=float, default=5.0)
    parser.add_argument(
        "--reserve-dollars",
        type=float,
        default=0.0,
        help="Maximum additional spend the proposed rental may consume.",
    )
    parser.add_argument("--timezone", default="America/Chicago")
    parser.add_argument("--require-no-active", action="store_true")
    args = parser.parse_args()

    if args.daily_limit <= 0 or args.reserve_dollars < 0:
        raise SystemExit("daily limit must be positive and reserve must be non-negative")
    load_env(args.env_file)
    token = os.environ.get("VAST_API_KEY", "").strip()
    if not token:
        raise SystemExit("VAST_API_KEY is missing")

    zone = ZoneInfo(args.timezone)
    day_start, day_end, local_day = local_day_bounds(datetime.now(timezone.utc), zone)
    filters = json.dumps(
        {"day": {"gte": day_start, "lte": day_end}, "type": {"in": ["instance"]}},
        separators=(",", ":"),
    )
    charges_url = f"{API_ROOT}/v0/charges?" + urllib.parse.urlencode(
        {"select_filters": filters, "limit": 500, "latest_first": "true"}
    )
    charges = request_json(charges_url, token)
    rows = charges.get("results") or []
    charged = round(sum(float(row.get("amount") or 0.0) for row in rows), 6)

    user = request_json(f"{API_ROOT}/v0/users/current/", token)
    credit = float(user.get("credit") or 0.0)
    instances = request_json(f"{API_ROOT}/v1/instances/", token).get("instances") or []
    active = [
        {
            "id": row.get("id"),
            "label": row.get("label"),
            "actual_status": row.get("actual_status"),
            "dph_total": row.get("dph_total"),
        }
        for row in instances
        if row.get("actual_status") not in {None, "stopped", "exited", "offline"}
    ]
    projected = round(charged + args.reserve_dollars, 6)
    allowed = (
        projected <= args.daily_limit
        and args.reserve_dollars <= credit
        and (not args.require_no_active or not active)
    )
    print(
        json.dumps(
            {
                "allowed": allowed,
                "local_day": local_day,
                "timezone": args.timezone,
                "charged_dollars": charged,
                "reserve_dollars": args.reserve_dollars,
                "projected_dollars": projected,
                "daily_limit_dollars": args.daily_limit,
                "remaining_daily_budget_dollars": round(
                    max(0.0, args.daily_limit - charged), 6
                ),
                "account_credit_dollars": round(credit, 6),
                "active_instances": active,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if allowed else 3


if __name__ == "__main__":
    raise SystemExit(main())
