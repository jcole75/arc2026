#!/usr/bin/env python3
"""Fail closed before a Vast rental would exceed the ARC daily budget."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo


API_ROOT = "https://console.vast.ai/api"
_RATE_RE = re.compile(
    r"(?P<hours>[0-9]+(?:\.[0-9]+)?)\s+hours?\s+at\s+\$(?P<rate>[0-9]+(?:\.[0-9]+)?)\s*/hour"
)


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


def _utc_iso(timestamp: float) -> str:
    """Return a stable UTC representation for a provider timestamp."""

    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def _charge_intervals(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract one interval per top-level provider charge record.

    Vast repeats the same bucket timestamps on each nested line item.  Using
    the top-level record avoids counting those repeated timestamps as separate
    buckets while still falling back to an item when a provider response lacks
    top-level timestamps.
    """

    intervals: list[dict[str, Any]] = []
    for row in rows:
        start = row.get("start")
        end = row.get("end")
        if start is None or end is None:
            for item in row.get("items") or []:
                if item.get("start") is not None and item.get("end") is not None:
                    start, end = item["start"], item["end"]
                    break
        try:
            start_f = float(start)
            end_f = float(end)
        except (TypeError, ValueError):
            continue
        intervals.append(
            {
                "start_utc": _utc_iso(start_f),
                "end_utc": _utc_iso(end_f),
                "start_timestamp": start_f,
                "end_timestamp": end_f,
            }
        )
    return intervals


def provider_charge_temporal_scope(
    rows: list[dict[str, Any]],
    requested_start: int,
    requested_end: int,
    *,
    local_day: str,
    timezone_name: str,
) -> dict[str, Any]:
    """Describe whether returned charge records support an exact local-day claim.

    The API accepts a local-day-derived filter, but charge records can be
    bucketed by provider UTC time.  This helper keeps that distinction visible
    to callers instead of presenting the returned amount as an exact local-day
    invoice.
    """

    intervals = _charge_intervals(rows)
    if not intervals:
        timestamps_fit = None
        scope = "provider_bucket_timestamps_unavailable"
    else:
        outside = any(
            interval["start_timestamp"] < requested_start
            or interval["end_timestamp"] > requested_end
            for interval in intervals
        )
        timestamps_fit = not outside
        scope = (
            "provider_bucket_outside_requested_local_day"
            if outside
            else "provider_records_within_requested_local_day"
        )
    return {
        "requested_local_day": local_day,
        "requested_timezone": timezone_name,
        "requested_window_utc": {
            "start": _utc_iso(requested_start),
            "end": _utc_iso(requested_end),
        },
        "provider_buckets_utc": [
            {
                "start": interval["start_utc"],
                "end": interval["end_utc"],
            }
            for interval in intervals
        ],
        "scope": scope,
        # The charge endpoint does not expose completeness, so fitting all
        # returned timestamps inside the window cannot prove an exact local
        # day total.  Keep this field false for both inside and outside cases.
        "timestamps_fit_requested_window": timestamps_fit,
        "exact_local_day": False,
        "exact_local_day_status": "unproven_from_charge_records",
        "label": "provider_charge_records_not_exact_local_day",
    }


def _item_hourly_rate(item: dict[str, Any]) -> float | None:
    """Read a disk hourly rate from a provider's human-readable item line."""

    match = _RATE_RE.search(str(item.get("description") or ""))
    if not match:
        return None
    try:
        return float(match.group("rate"))
    except (TypeError, ValueError):
        return None


def _instance_storage_hourly_rate(instance: dict[str, Any]) -> float | None:
    """Read the provider-reported current storage component for one instance."""

    try:
        direct = float(instance.get("storage_total_cost") or 0.0)
    except (TypeError, ValueError):
        direct = 0.0
    if direct > 0:
        return direct
    try:
        total = float(instance.get("dph_total") or 0.0)
        base = float(instance.get("dph_base") or 0.0)
    except (TypeError, ValueError):
        return None
    difference = total - base
    return difference if difference > 0 else None


def _instance_from_payload(payload: dict[str, Any], wanted_id: int) -> dict[str, Any] | None:
    """Find the requested instance in the possible v0 response shapes."""

    candidates: list[dict[str, Any]] = []
    if isinstance(payload.get("instance"), dict):
        candidates.append(payload["instance"])
    if isinstance(payload.get("instances"), list):
        candidates.extend(row for row in payload["instances"] if isinstance(row, dict))
    if isinstance(payload.get("instances"), dict):
        # GET /v0/instances/{id}/ currently wraps the exact object in an
        # ``instances`` mapping, despite the plural key.
        candidates.append(payload["instances"])
    if payload.get("id") is not None:
        candidates.append(payload)
    for candidate in candidates:
        try:
            if int(candidate.get("id", -1)) == wanted_id:
                return candidate
        except (TypeError, ValueError):
            continue
    return None


def resolve_known_instances(
    instance_ids: list[int], token: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve explicitly requested IDs through read-only exact v0 lookups.

    This function is intentionally only called when the CLI receives one or
    more ``--known-instance-id`` values.  The normal guard path therefore
    performs no additional per-instance API requests.
    """

    resolved: list[dict[str, Any]] = []
    lookups: list[dict[str, Any]] = []
    for wanted_id in instance_ids:
        url = f"{API_ROOT}/v0/instances/{wanted_id}/"
        try:
            payload = request_json(url, token)
        except urllib.error.HTTPError as exc:
            if exc.code not in {404, 410}:
                raise
            lookups.append(
                {
                    "requested_id": wanted_id,
                    "verified": False,
                    "status": "not_found",
                    "source": "v0_exact_instance_lookup",
                }
            )
            continue
        instance = _instance_from_payload(payload, wanted_id)
        if instance is None:
            lookups.append(
                {
                    "requested_id": wanted_id,
                    "verified": False,
                    "status": "id_mismatch_or_empty_response",
                    "source": "v0_exact_instance_lookup",
                }
            )
            continue
        resolved.append(instance)
        lookups.append(
            {
                "requested_id": wanted_id,
                "returned_id": int(instance["id"]),
                "actual_status": instance.get("actual_status"),
                "cur_state": instance.get("cur_state"),
                "verified": True,
                "source": "v0_exact_instance_lookup",
            }
        )
    return resolved, lookups


def retained_storage_summary(
    rows: list[dict[str, Any]], verified_instances: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Separate current verified storage from historical charge evidence.

    Charge rows are immutable billing history and can refer to a disk that has
    since been destroyed.  They are therefore never presented as a complete
    live reservation.  Exact v0 instance records supplied through the opt-in
    lookup are the only source used for the current reservation estimate.
    """

    historical_by_id: dict[str, dict[str, Any]] = {}
    historical_rows_without_id: list[dict[str, Any]] = []
    historical_charged = 0.0
    for row_index, row in enumerate(rows):
        items = row.get("items") or []
        disk_items = [item for item in items if item.get("type") == "disk"]
        if not disk_items:
            continue
        instance_id_text = str(row.get("source") or "").removeprefix("instance-") or None
        hourly_rates = [rate for item in disk_items if (rate := _item_hourly_rate(item)) is not None]
        disk_amount = sum(float(item.get("amount") or 0.0) for item in disk_items)
        historical_charged += disk_amount
        if not hourly_rates:
            continue
        parsed_instance_id = (
            int(instance_id_text)
            if instance_id_text and instance_id_text.isdigit()
            else instance_id_text
        )
        record = {
            "instance_id": parsed_instance_id,
            "label": (row.get("metadata") or {}).get("label"),
            "hourly_dollars": round(sum(hourly_rates), 6),
            "daily_dollars": round(sum(hourly_rates) * 24.0, 6),
            "currently_charged_dollars": round(disk_amount, 6),
            "basis": "historical_provider_charge_record",
            "current_binding_verified": False,
            "reservation_eligible": False,
        }
        if instance_id_text:
            previous = historical_by_id.get(instance_id_text)
            if previous is None or record["hourly_dollars"] > previous["hourly_dollars"]:
                historical_by_id[instance_id_text] = record
        else:
            record["instance_id"] = f"unbound-charge-row-{row_index}"
            historical_rows_without_id.append(record)

    verified_records: list[dict[str, Any]] = []
    verified_ids: set[str] = set()
    for instance in verified_instances or []:
        try:
            instance_id = int(instance["id"])
        except (KeyError, TypeError, ValueError):
            continue
        instance_id_text = str(instance_id)
        verified_ids.add(instance_id_text)
        status = instance.get("actual_status") or instance.get("cur_state") or instance.get("state")
        if status not in {"stopped", "exited", "offline"}:
            continue
        hourly = _instance_storage_hourly_rate(instance)
        if hourly is None:
            continue
        historical = historical_by_id.get(instance_id_text)
        verified_records.append(
            {
                "instance_id": instance_id,
                "label": instance.get("label"),
                "actual_status": status,
                "hourly_dollars": round(hourly, 6),
                "daily_dollars": round(hourly * 24.0, 6),
                "currently_charged_dollars": (
                    historical["currently_charged_dollars"] if historical else 0.0
                ),
                "basis": "verified_current_v0_instance_state",
                "current_binding_verified": True,
                "reservation_eligible": True,
            }
        )

    historical_records = [
        record for key, record in historical_by_id.items() if key not in verified_ids
    ] + historical_rows_without_id
    verified_hourly = sum(float(record["hourly_dollars"]) for record in verified_records)
    historical_hourly = sum(float(record["hourly_dollars"]) for record in historical_records)
    status = (
        "verified_requested_instances_with_historical_fallback"
        if verified_records
        else "historical_only_unverified"
        if historical_records
        else "unavailable"
    )
    return {
        "status": status,
        "hourly_dollars": round(verified_hourly, 6),
        "daily_dollars": round(verified_hourly * 24.0, 6),
        "historical_unverified_hourly_dollars": round(historical_hourly, 6),
        "historical_unverified_daily_estimate_dollars": round(historical_hourly * 24.0, 6),
        "currently_charged_dollars": round(historical_charged, 6),
        "included_in_charged_dollars": bool(historical_charged),
        "complete_live_reservation": False,
        "coverage": (
            "verified_for_explicit_instance_ids_only"
            if verified_records
            else "historical_charge_records_only"
            if historical_records
            else "no_storage_evidence"
        ),
        "add_to_projected_dollars": False,
        "double_counting_policy": (
            "Current disk charges are already in charged_dollars. Do not add "
            "currently_charged_dollars again; only a separately verified future "
            "storage rate may be used as an advisory reservation."
        ),
        "records": verified_records + historical_records,
    }


def remaining_utc_storage_reservation(
    rows: list[dict[str, Any]],
    storage: dict[str, Any],
    requested_ids: list[int],
    now: datetime,
) -> dict[str, Any]:
    """Reserve future known-disk charges without adding billed storage twice.

    This optional conservative admission policy requires the provider's observed
    UTC bucket shape. It cannot establish invoice completeness or local-day cost.
    """
    now = now.astimezone(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    intervals = _charge_intervals(rows)
    if not intervals or any(
        interval['start_timestamp'] != midnight.timestamp()
        or interval['end_timestamp'] != midnight.timestamp()
        for interval in intervals
    ):
        raise ValueError('future storage reserve requires current UTC-day provider buckets')
    wanted = set(requested_ids)
    if not wanted:
        raise ValueError('future storage reserve requires explicit known instance IDs')
    records = {
        record['instance_id']: record for record in storage.get('records', [])
        if record.get('current_binding_verified') is True
        and record.get('reservation_eligible') is True
    }
    if not wanted.issubset(records):
        raise ValueError('future storage reserve lacks a verified stopped-disk rate for every requested ID')
    rates = [float(records[instance_id]['hourly_dollars']) for instance_id in sorted(wanted)]
    if any(not math.isfinite(rate) or rate < 0 for rate in rates):
        raise ValueError('future storage reserve contains an invalid hourly rate')
    hours = ((midnight + timedelta(days=1)) - now).total_seconds() / 3600
    return {
        'utc_day': midnight.date().isoformat(),
        'observed_utc': now.isoformat(),
        'hours_remaining': hours,
        'verified_instance_ids': sorted(wanted),
        'hourly_dollars': sum(rates),
        'reserve_dollars': round(sum(rates) * hours, 6),
        'scope': 'future_storage_for_explicit_verified_ids_only',
        'billed_storage_added_again': False,
        'invoice_completeness_proven': False,
    }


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
    parser.add_argument(
        '--reserve-remaining-utc-storage', action='store_true',
        help='With --timezone UTC, reserve known retained disks through midnight in addition to --reserve-dollars (compute only).',
    )
    parser.add_argument("--require-no-active", action="store_true")
    parser.add_argument(
        "--known-instance-id",
        dest="known_instance_ids",
        action="append",
        type=int,
        default=[],
        help="Read exact v0 state for this instance; repeat for each known ID.",
    )
    args = parser.parse_args()

    if args.daily_limit <= 0 or args.reserve_dollars < 0:
        raise SystemExit("daily limit must be positive and reserve must be non-negative")
    if args.reserve_remaining_utc_storage and args.timezone != 'UTC':
        raise SystemExit('--reserve-remaining-utc-storage requires --timezone UTC')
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
    temporal_scope = provider_charge_temporal_scope(
        rows,
        day_start,
        day_end,
        local_day=local_day,
        timezone_name=args.timezone,
    )

    user = request_json(f"{API_ROOT}/v0/users/current/", token)
    credit = float(user.get("credit") or 0.0)
    instances = request_json(f"{API_ROOT}/v1/instances/", token).get("instances") or []
    verified_instances, instance_lookups = resolve_known_instances(
        args.known_instance_ids, token
    )
    retained_storage = retained_storage_summary(rows, verified_instances)
    future_storage = None
    storage_reservation_error = None
    if args.reserve_remaining_utc_storage:
        try:
            future_storage = remaining_utc_storage_reservation(
                rows, retained_storage, args.known_instance_ids, datetime.now(timezone.utc)
            )
        except (ValueError, TypeError, KeyError) as exc:
            storage_reservation_error = str(exc)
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
    future_storage_dollars = future_storage['reserve_dollars'] if future_storage else 0.0
    additional_reserve = args.reserve_dollars + future_storage_dollars
    projected = round(charged + additional_reserve, 6)
    allowed = (
        projected <= args.daily_limit
        and additional_reserve <= credit
        and (not args.require_no_active or not active)
        and storage_reservation_error is None
    )
    print(
        json.dumps(
            {
                "allowed": allowed,
                "local_day": local_day,
                "timezone": args.timezone,
                "charged_dollars": charged,
                "charged_dollars_scope": temporal_scope["scope"],
                "charged_dollars_is_exact_local_day": temporal_scope["exact_local_day"],
                "provider_charge_temporal_scope": temporal_scope,
                "reserve_dollars": args.reserve_dollars,
                "projected_dollars": projected,
                "daily_limit_dollars": args.daily_limit,
                "remaining_daily_budget_dollars": round(
                    max(0.0, args.daily_limit - charged), 6
                ),
                "account_credit_dollars": round(credit, 6),
                "active_instances": active,
                "known_instance_lookups": instance_lookups,
                "retained_storage_reservation": retained_storage,
                "future_utc_storage_reservation": future_storage,
                "future_storage_reservation_error": storage_reservation_error,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if allowed else 3


if __name__ == "__main__":
    raise SystemExit(main())
