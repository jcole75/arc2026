#!/usr/bin/env python3
"""Read-only C10b account, owned-contract, and billing settlement receipt.

The local key is never printed or persisted. Only this task's charge rows are
saved; nested line items are not added to their parent charge a second time.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse

import task_c10_vast_20261012 as c10


def snapshot(token, root):
    rental = json.loads((root / "attempt1/rental.json").read_text())
    session = json.loads((root / "session.json").read_text())
    identifier = rental["instance_id"]
    source = f"instance-{identifier}"
    rows = c10.list_instances(token)
    owned = [r for r in rows if int(r["id"]) == identifier or r.get("label") == rental["label"]]
    credit = float(c10.api(token, "/v0/users/current/")["credit"])
    # Vast's official CLI uses JSON-encoded filters and UTC 'day' buckets.
    params = {"select_filters": {"day": {"gte": int(rental["created_unix"]) - 86400,
                                          "lte": int(time.time())},
                                  "type": {"in": ["instance"]}},
              "format": "tree", "limit": 100, "latest_first": True}
    charges, pages, tokens = [], [], set()
    for _ in range(10):
        query = urllib.parse.urlencode({k: v if isinstance(v, str) else json.dumps(v)
                                        for k, v in params.items()})
        response = c10.api(token, "/v0/charges/?" + query)
        if not response.get("success"):
            raise RuntimeError("provider billing query was not successful")
        charges.extend(r for r in response.get("results", []) if r.get("source") == source)
        pages.append({k: response.get(k) for k in ("count", "total", "next_token")})
        next_token = response.get("next_token")
        if not next_token:
            break
        if next_token in tokens:
            raise RuntimeError("provider repeated a billing page token")
        tokens.add(next_token)
        params["after_token"] = next_token
    else:
        raise RuntimeError("billing pagination exceeded the bounded read")
    at = c10.stamp()
    billing = {"at_utc": at, "source": source, "results": charges, "provider_pages": pages,
               "parent_charge_total_rounded": sum(float(r["amount"]) for r in charges)}
    c10.save(root / "billing_charges.json", billing)
    exact = None
    if not owned:
        try:
            exact = c10.api(token, f"/v0/instances/{identifier}/")
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            exact = {"http_status": 404}
        c10.save(root / "exact_contract_after_destroy.json", {"at_utc": at, "response": exact})
        if exact.get("instances") or exact.get("id") == identifier:
            raise RuntimeError("exact-contract GET contradicts the empty owned-contract list")
    result = {"at_utc": at, "instance_id": identifier, "owned_contract_absent": not owned,
              "all_instance_count": len(rows), "account_credit_before": session["initial_account_credit"],
              "account_credit_after": credit,
              "observed_account_debit": session["initial_account_credit"] - credit,
              "parent_charge_total_rounded": billing["parent_charge_total_rounded"],
              "charge_bucket_count": len(charges), "exact_contract_response": exact}
    c10.save(root / "account_snapshot.json", result)
    if not owned:
        c10.save(root / "closeout.json", result)
    with (root / "billing_settlement.jsonl").open("a") as log:
        log.write(json.dumps(result, sort_keys=True) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path("/home/jcole75/arc2026/.env"))
    args = parser.parse_args()
    print(json.dumps(snapshot(c10.key(args.env_file), args.state_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
