#!/usr/bin/env python3
"""Destroy one explicitly named Vast instance after a bounded experiment.

The guard refuses to touch a contract unless both its numeric ID and label
match.  It is intentionally dependency-free so a local systemd timer can run
it even when the project virtual environment is unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request


API_ROOT = "https://console.vast.ai/api/v0"
API_V1_INSTANCES = "https://console.vast.ai/api/v1/instances/"


def load_env(path: Path) -> None:
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def request_json(url: str, token: str, method: str = "GET") -> dict:
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance-id", type=int, required=True)
    parser.add_argument("--expected-label", required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_env(args.env_file)
    token = os.environ.get("VAST_API_KEY", "").strip()
    if not token:
        raise SystemExit("VAST_API_KEY is missing")

    url = f"{API_ROOT}/instances/{args.instance_id}/"
    try:
        payload = request_json(url, token)
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            print(json.dumps({"already_absent": args.instance_id}, sort_keys=True))
            return 0
        raise

    instance = payload.get("instances") or payload.get("instance") or payload
    if not isinstance(instance, dict) or "id" not in instance:
        instances_payload = request_json(API_V1_INSTANCES, token)
        instances = instances_payload.get("instances") or []
        matches = [row for row in instances if int(row.get("id", -1)) == args.instance_id]
        if not matches:
            print(json.dumps({"already_absent": args.instance_id}, sort_keys=True))
            return 0
        if len(matches) != 1:
            raise SystemExit(f"ambiguous instance lookup for {args.instance_id}")
        instance = matches[0]
    actual_id = int(instance.get("id", -1))
    actual_label = instance.get("label")
    if actual_id != args.instance_id or actual_label != args.expected_label:
        print(
            json.dumps(
                {
                    "refused": True,
                    "expected_id": args.instance_id,
                    "actual_id": actual_id,
                    "expected_label": args.expected_label,
                    "actual_label": actual_label,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 3

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "id": actual_id,
                    "label": actual_label,
                    "status": instance.get("actual_status"),
                },
                sort_keys=True,
            )
        )
        return 0

    result = request_json(url, token, method="DELETE")
    print(
        json.dumps(
            {
                "destroyed": actual_id,
                "label": actual_label,
                "success": bool(result.get("success")),
                "message": result.get("msg"),
            },
            sort_keys=True,
        )
    )
    return 0 if result.get("success") else 4


if __name__ == "__main__":
    raise SystemExit(main())
