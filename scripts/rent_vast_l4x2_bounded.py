#!/usr/bin/env python3
"""Rent one verified L4 Vast offer under exact daily/account limits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import urllib.request
from zoneinfo import ZoneInfo

from vast_daily_budget_guard import load_env, local_day_bounds, request_json


API_ROOT = "https://console.vast.ai/api"


def post_json(url: str, token: str, payload: dict, *, method: str = "POST") -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--num-gpus", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--daily-limit", type=float, default=5.0)
    parser.add_argument("--reserve-dollars", type=float, default=2.1)
    parser.add_argument("--max-dph", type=float, default=0.70)
    parser.add_argument("--min-reliability", type=float, default=0.98)
    parser.add_argument("--min-inet-down", type=float, default=500.0)
    parser.add_argument(
        "--exclude-offer-id",
        action="append",
        type=int,
        default=[],
        help="Offer id to exclude; repeat for provider hosts with prior infrastructure failures.",
    )
    parser.add_argument("--disk", type=float, default=150.0)
    parser.add_argument("--timezone", default="America/Chicago")
    parser.add_argument(
        "--image",
        default="pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel",
    )
    args = parser.parse_args()
    if args.receipt.exists():
        raise SystemExit(f"refusing duplicate rental; receipt exists: {args.receipt}")
    if args.reserve_dollars <= 0 or args.reserve_dollars > args.daily_limit:
        raise SystemExit("invalid reserve/daily limits")

    load_env(args.env_file)
    import os

    token = os.environ.get("VAST_API_KEY", "").strip()
    if not token:
        raise SystemExit("VAST_API_KEY is missing")

    zone = ZoneInfo(args.timezone)
    day_start, day_end, local_day = local_day_bounds(datetime.now(timezone.utc), zone)
    filters = json.dumps(
        {"day": {"gte": day_start, "lte": day_end}, "type": {"in": ["instance"]}},
        separators=(",", ":"),
    )
    from urllib.parse import urlencode

    charges = request_json(
        f"{API_ROOT}/v0/charges?"
        + urlencode({"select_filters": filters, "limit": 500, "latest_first": "true"}),
        token,
    ).get("results") or []
    charged = sum(float(row.get("amount") or 0.0) for row in charges)
    user = request_json(f"{API_ROOT}/v0/users/current/", token)
    credit = float(user.get("credit") or 0.0)
    instances = request_json(f"{API_ROOT}/v1/instances/", token).get("instances") or []
    active = [
        row
        for row in instances
        if row.get("actual_status") not in {None, "stopped", "exited", "offline"}
    ]
    if active:
        raise SystemExit("refusing rental while another Vast instance is active")
    if charged + args.reserve_dollars > args.daily_limit:
        raise SystemExit(
            f"daily guard failed: charged={charged:.6f} reserve={args.reserve_dollars:.6f}"
        )
    if credit < args.reserve_dollars:
        raise SystemExit(
            f"account guard failed: credit={credit:.6f} reserve={args.reserve_dollars:.6f}"
        )

    offers_payload = {
        "gpu_name": {"in": ["L4"]},
        "num_gpus": {"eq": args.num_gpus},
        "gpu_ram": {"gte": 23000},
        "reliability": {"gte": args.min_reliability},
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "inet_down": {"gte": args.min_inet_down},
        "disk_space": {"gte": args.disk},
        "type": "ondemand",
        "limit": 50,
        "order": [["dph_total", "asc"]],
    }
    offers = post_json(f"{API_ROOT}/v0/bundles/", token, offers_payload).get("offers") or []
    excluded_offer_ids = set(args.exclude_offer_id)
    eligible = sorted(
        (
            row
            for row in offers
            if float(row.get("dph_total") or 1e9) <= args.max_dph
            and int(row.get("id") or 0) not in excluded_offer_ids
        ),
        key=lambda row: (float(row.get("dph_total") or 1e9), -float(row.get("reliability") or 0)),
    )
    if not eligible:
        raise SystemExit(
            f"no verified {args.num_gpus}-L4 offer satisfies the frozen price/network filters"
        )
    offer = eligible[0]
    result = post_json(
        f"{API_ROOT}/v0/asks/{int(offer['id'])}/",
        token,
        {
            "image": args.image,
            "disk": args.disk,
            "label": args.label,
            "runtype": "ssh_direct",
        },
        method="PUT",
    )
    instance_id = int(result.get("new_contract") or 0)
    if not result.get("success") or instance_id <= 0:
        raise SystemExit(f"Vast create failed: {result}")
    receipt = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "local_day": local_day,
        "instance_id": instance_id,
        "label": args.label,
        "offer_id": int(offer["id"]),
        "gpu_name": offer.get("gpu_name"),
        "num_gpus": int(offer.get("num_gpus") or 0),
        "dph_total": float(offer.get("dph_total") or 0.0),
        "reliability": float(offer.get("reliability") or 0.0),
        "inet_down": float(offer.get("inet_down") or 0.0),
        "geolocation": offer.get("geolocation"),
        "disk_gb": args.disk,
        "image": args.image,
        "daily_charged_before": charged,
        "account_credit_before": credit,
        "reserve_dollars": args.reserve_dollars,
    }
    _atomic_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
