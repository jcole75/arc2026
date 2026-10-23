"""Compute Engine REST calls the dispatcher makes: list our boxes by label, create one, delete one."""
from __future__ import annotations

import os
import time

PROJECT = os.environ.get("GCP_PROJECT", "cellensml")
API = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}"


class Gce:
    def __init__(self, session=None, poll_s=5, wait_s=150):
        if session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            session = AuthorizedSession(creds)
        self.s, self.poll_s, self.wait_s = session, poll_s, wait_s

    def instances(self, label):
        """Every VM in the project with label key=value, across zones."""
        k, v = label.split("=", 1)
        out, token = [], None
        while True:
            params = {"maxResults": 500, "filter": f'labels.{k} = "{v}"'}
            if token:
                params["pageToken"] = token
            r = self.s.get(f"{API}/aggregated/instances", params=params, timeout=60)
            r.raise_for_status()
            d = r.json()
            for scope in d.get("items", {}).values():
                for vm in scope.get("instances", []):
                    out.append({"name": vm["name"], "zone": vm["zone"].rsplit("/", 1)[-1], "status": vm["status"],
                                "labels": vm.get("labels", {}), "created": vm.get("creationTimestamp")})
            token = d.get("nextPageToken")
            if not token:
                return out

    def insert(self, zone, body):
        """(result, why, operation): ("ok", None, op) once the create finished; ("refused", why, op) when Compute said
        no (quota, stockout); ("unknown", why, op or None) when the create was sent but its outcome was not seen. With
        the operation's name, a later check reads the outcome with operation(). Polls with GET (not the /wait call)."""
        try:
            r = self.s.post(f"{API}/zones/{zone}/instances", json=body, timeout=60)
        except Exception as exc:  # noqa: BLE001  the request may or may not have arrived
            return "unknown", f"create request: {exc!r}", None
        if r.status_code == 409:
            return "unknown", "a box with this name already exists in this zone", None
        if 400 <= r.status_code < 500:
            return "refused", _err(r), None
        if r.status_code >= 500:
            return "unknown", _err(r), None
        op = r.json()
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.wait_s:
            if _outcome(op):
                return (*_outcome(op), op["name"])
            time.sleep(self.poll_s)
            try:
                g = self.s.get(f"{API}/zones/{zone}/operations/{op['name']}", timeout=30)
                if g.status_code == 200:
                    op = g.json()
            except Exception:  # noqa: BLE001
                pass
        return "unknown", f"create still running after {self.wait_s} s", op["name"]

    def operation(self, zone, name):
        """A create's outcome, read by a later check: ("ok", None), ("refused", why), or ("running", None) while
        Compute is still at it or the operation can't be read. On-demand GPU stockouts often take 2-7 minutes."""
        try:
            r = self.s.get(f"{API}/zones/{zone}/operations/{name}", timeout=30)
        except Exception:  # noqa: BLE001
            return "running", None
        return (_outcome(r.json()) if r.status_code == 200 else None) or ("running", None)

    def delete(self, zone, name):
        r = self.s.delete(f"{API}/zones/{zone}/instances/{name}", timeout=60)
        if r.status_code not in (200, 404):
            r.raise_for_status()


def _outcome(op):
    if op.get("status") != "DONE":
        return None
    if op.get("error"):
        return "refused", "; ".join(f"{e.get('code')}: {e.get('message')}" for e in op["error"].get("errors", []))[:500]
    return "ok", None


def _err(r):
    try:
        e = r.json().get("error", {})
        return f"HTTP {r.status_code}: {e.get('message') or e}"[:500]
    except ValueError:
        return f"HTTP {r.status_code}: {r.text[:300]}"
