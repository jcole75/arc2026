#!/usr/bin/env python3
"""arc2runs: publish an internal ARC-2 run to the team pages on arc.markbarney.net (/team/arc2-evals). Stdlib only.

Every run is one JSON document (the runs API, apiVersion 2; reference: docs/RUNS_API.md) with a kind:
  accuracy  a panel scored output by output: `rows`, then one trace per output (sent after the run)
  speed     a serving A/B: `arms`, each with metrics (genTokS over a window, lanes, kvTokens, stepMs, ...)
  kernel    a kernel bench: `arms` are the kernels, metrics their timings (denseMsPerStep.m17, ...)
  profile   GPU time per decode step: `arms` with profile.familiesMs (moe, attn, dense_int8, ...)

Token: the site's upload token (Son has it). Read from $ARC2_RUNS_TOKEN, else the file named by --token-file or
$ARC2_RUNS_TOKEN_FILE, else ~/.arc2runs/token. Never printed; never put it on a command line.

  python tools/arc2runs/arc2runs.py check                     the token works; versions and kinds the site takes
  python tools/arc2runs/arc2runs.py validate RUN.json|DIR     check without sending (DIR: run.json + trace_*.json)
  python tools/arc2runs/arc2runs.py publish RUN.json|DIR      send the run, then its traces; prints the page
  python tools/arc2runs/arc2runs.py delete KEY --yes          remove a run and its traces

In Python (copy this one file next to your job, or put tools/arc2runs on sys.path):
  import arc2runs as R
  run = R.arms_run("speed", "arc2fnx-lanes-k340-1022", "keep-340: 34 vs 40 lanes", [
            R.arm("34", metrics={"genTokS": 448.4, "lanes": 34, "stepMs": 75.8}),
            R.arm("40", metrics={"genTokS": 471.0, "lanes": 40, "stepMs": 84.9})],
        author="son", model={"name": "Flash-Next keep-340", "dense": "INT8"}, box={"job": "...", "costUsd": 2.1})
  print(R.Client().publish(run))
Publishing the same key again replaces the run (traces are replaced one by one), so a job can publish as it goes.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_VERSION = 2
KINDS = ("accuracy", "speed", "kernel", "profile")
ARM_STATUSES = ("ok", "failed", "skipped")
SITE = "https://arc.markbarney.net"
BASE = "/api/team/arc2-evals"
RUN_KEY = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")
OUTPUT_KEY = re.compile(r"^[0-9a-f]{8}_[0-9]{1,2}$")
MAX_RUN_BYTES = 4 * 1024 * 1024
MAX_TRACE_BYTES = 3 * 1024 * 1024
MAX_ARMS = 64
# Retried with backoff; anything else (400 bad document, 401 bad token, 413 too large) fails at once.
RETRY_STATUS = (429, 500, 502, 503, 504)
# Answers the site gives on purpose: retrying them only repeats the same answer.
FINAL_CODES = ("no_database", "eval_uploads_not_configured")

# The documented metric names (docs/RUNS_API.md). Others are allowed; the page ranks names with a unit part
# (...Ms..., ...Us..., ...Seconds lower; ...TokS... higher) and shows the rest unranked.
METRICS = {
    "genTokS": "decode tokens/s over the measured window, all lanes (higher is better)",
    "perLaneTokS": "genTokS / lanes",
    "promptTokS": "prefill tokens/s over the window",
    "stepMs": "ms per decode step (1000 * lanes / genTokS)",
    "lanes": "concurrent sequences",
    "runningMean": "mean running requests over the window",
    "windowSeconds": "length of the measured window",
    "kvTokens": "KV cache pool, tokens per engine",
    "kvGiB": "KV cache memory, GiB per engine",
    "kvUsageMax": "max KV usage over the window, 0..1",
    "preemptions": "preemptions over the window",
    "weightsGiB": "weights per GPU, GiB",
    "serverReadySeconds": "server start to ready",
    "solved": "outputs solved (accuracy as an arm metric)",
    "parsed": "outputs answered with a readable grid",
    "capOuts": "outputs that hit the token cap",
}


class RunsError(RuntimeError):
    """The site refused a request, or a document is not valid; the message says why."""


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def output_key(task: str, test_index: int) -> str:
    """The trace address of one output: "<8-hex task id>_<test index>", e.g. 7b5033c1_0."""
    return f"{task}_{test_index}"


def _clean(fields: dict) -> dict:
    return {k: v for k, v in fields.items() if v is not None}


def arm(name: str, metrics: dict | None = None, *, label: str | None = None, status: str = "ok",
        error: str | None = None, config: dict | None = None, env: dict | None = None, profile: dict | None = None,
        details=None, links: list | None = None) -> dict:
    """One arm of a speed / kernel / profile run. metrics: {name: number or None}; profile: {"spanMsPerIter",
    "gpuBusyFrac", "iterations", "familiesMs": {family: ms}}; config / env: what differs in this arm (shown as
    chips); details: anything (shown folded away); links: [{"label", "url"}]."""
    return _clean({"name": name, "label": label, "status": status, "error": error, "config": config, "env": env,
                   "metrics": metrics, "profile": profile, "details": details, "links": links})


def arms_run(kind: str, key: str, title: str, arms: list, **fields) -> dict:
    """A speed / kernel / profile run. Useful fields: author, createdAt (default now), question, verdict, model,
    env, box {job, service, machine, costUsd, hours}, links, notes (markdown), baseline (an arm name), headline
    (the metric the runs list shows), metricInfo {metric: {label, unit, better: higher|lower}}, tags."""
    return _clean({"apiVersion": API_VERSION, "kind": kind, "key": key, "title": title,
                   "createdAt": fields.pop("createdAt", None) or now_utc(), **fields, "arms": arms})


def accuracy_run(key: str, title: str, rows: list, summary: dict | None = None, **fields) -> dict:
    """An accuracy run: rows are one per output (outputKey, task, testIndex, ran, finish, parsed, correct,
    hasTrace, ...); summary {outputs, ran, solved, parsed, stop, length, nearMiss, genTokS, clientSeconds}. Also
    panel, client, reference and every field arms_run takes. Traces go separately: Client.publish(run, traces)."""
    return _clean({"apiVersion": API_VERSION, "kind": "accuracy", "key": key, "title": title,
                   "createdAt": fields.pop("createdAt", None) or now_utc(), **fields, "summary": summary,
                   "rows": rows})


def _is_metric(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value))


def _arms_problems(arms) -> list[str]:
    if not isinstance(arms, list) or not 1 <= len(arms) <= MAX_ARMS:
        return [f"arms must be a list of 1 to {MAX_ARMS} arms"]
    problems, names = [], set()
    for i, a in enumerate(arms):
        if not isinstance(a, dict) or not isinstance(a.get("name"), str) or not a["name"].strip() \
                or len(a["name"]) > 80:
            problems.append(f"arms[{i}] needs a name of 1 to 80 characters")
            continue
        if a["name"] in names:
            problems.append(f"arms[{i}]: the name {a['name']!r} is used twice")
        names.add(a["name"])
        if a.get("status", "ok") not in ARM_STATUSES:
            problems.append(f"arms[{i}].status must be one of {', '.join(ARM_STATUSES)}")
        metrics = a.get("metrics")
        if metrics is not None and not isinstance(metrics, dict):
            problems.append(f"arms[{i}].metrics must be an object of numbers")
        for m, v in (metrics or {}).items() if isinstance(metrics, dict) else ():
            if not _is_metric(v):
                problems.append(f"arms[{i}].metrics.{m} must be a finite number or None, not {v!r}")
    return problems


def validate(doc) -> list[str]:
    """Why the site would refuse this run document (or show it badly); empty when it is fine."""
    if not isinstance(doc, dict):
        return ["the run document must be a JSON object"]
    problems = []
    key = doc.get("key")
    if not isinstance(key, str) or not RUN_KEY.match(key):
        problems.append("key must be 1-100 lowercase letters, digits, dots, underscores or dashes")
    version = doc.get("apiVersion", 1)
    if version not in (1, 2) or isinstance(version, bool):
        problems.append("apiVersion must be 1 or 2")
    kind = doc.get("kind", "accuracy" if version == 1 else None)
    if kind not in KINDS:
        problems.append(f"kind must be one of {', '.join(KINDS)}")
    elif version == 1 and kind != "accuracy":
        problems.append("apiVersion 1 documents are accuracy runs; send apiVersion 2 for other kinds")
    elif kind == "accuracy":
        if not isinstance(doc.get("rows"), list):
            problems.append("an accuracy run needs a rows list, one row per output")
    else:
        problems += _arms_problems(doc.get("arms"))
    created = doc.get("createdAt")
    if created is not None and not (isinstance(created, str) and re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d", created)):
        problems.append("createdAt should be an ISO UTC time, e.g. 2026-10-21T16:23:52Z")
    for link in doc.get("links") or []:
        if not isinstance(link, dict) or not isinstance(link.get("url"), str):
            problems.append("links must be a list of {label, url}")
            break
    try:
        size = len(json.dumps(doc, allow_nan=False).encode())
    except ValueError:
        problems.append("the document holds NaN or infinity, which JSON cannot carry (use None)")
    else:
        if size > MAX_RUN_BYTES:
            problems.append(f"the document is {size // 1024} KiB; runs are capped at 4 MiB (move bulk into traces)")
    return problems


def validate_trace(trace, key: str) -> list[str]:
    if not isinstance(trace, dict) or trace.get("key") != key or not OUTPUT_KEY.match(str(trace.get("outputKey"))):
        return [f"a trace needs key {key!r} and an outputKey like 7b5033c1_0"]
    size = len(json.dumps(trace).encode())
    return [f"trace {trace['outputKey']} is {size // 1024} KiB; traces are capped at 3 MiB"] \
        if size > MAX_TRACE_BYTES else []


def _read_token(token_file=None) -> str:
    token = os.environ.get("ARC2_RUNS_TOKEN", "").strip()
    if token:
        return token
    candidates = [token_file, os.environ.get("ARC2_RUNS_TOKEN_FILE"), Path.home() / ".arc2runs" / "token"]
    for path in candidates:
        if path and Path(path).is_file():
            token = Path(path).read_text(encoding="utf-8").strip()
            if token:
                return token
    raise RunsError("no upload token: put it in ~/.arc2runs/token (one line; ask Son), or set ARC2_RUNS_TOKEN_FILE")


class Client:
    """Talks to the site's machine routes with the upload token (X-ARC2-Eval-Token)."""

    def __init__(self, site: str | None = None, token: str | None = None, token_file=None, timeout: float = 60,
                 retries: int = 4):
        self.site = (site or os.environ.get("ARC2_RUNS_SITE") or SITE).rstrip("/")
        self._token = token or _read_token(token_file)
        self.timeout, self.retries = timeout, retries

    def _call(self, method: str, path: str, doc=None):
        data = json.dumps(doc, allow_nan=False).encode() if doc is not None else None
        headers = {"X-ARC2-Eval-Token": self._token, "User-Agent": "arc2runs/2", "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.site + BASE + path, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read() or b"{}").get("data")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")
                try:
                    err = json.loads(body)
                    code, message = err.get("error", ""), err.get("message", "")
                except ValueError:
                    code, message = "", body[:200]
                if exc.code not in RETRY_STATUS or code in FINAL_CODES or attempt == self.retries:
                    raise RunsError(f"{method} {path}: HTTP {exc.code} {code}: {message}".rstrip(": ")) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise RunsError(f"{method} {path}: {exc}") from None
            time.sleep(min(60, 5 * 2 ** attempt))

    def check(self) -> dict:
        """The versions, kinds and limits the site takes; fails on a bad token or an unconfigured site."""
        return self._call("GET", "/machine/schema")

    def publish(self, run: dict, traces=(), check: bool = True) -> str:
        """Send the run, then each trace (accuracy runs). Returns the run's page."""
        traces = list(traces)
        if check:
            problems = validate(run) + [p for t in traces for p in validate_trace(t, run.get("key"))]
            if problems:
                raise RunsError("not sent: " + "; ".join(problems))
        self._call("PUT", f"/machine/runs/{run['key']}", run)
        for trace in traces:
            self._call("PUT", f"/machine/runs/{run['key']}/traces/{trace['outputKey']}", trace)
        return self.page(run["key"])

    def put_trace(self, key: str, trace: dict) -> None:
        self._call("PUT", f"/machine/runs/{key}/traces/{trace['outputKey']}", trace)

    def delete(self, key: str) -> dict:
        return self._call("DELETE", f"/machine/runs/{key}")

    def page(self, key: str) -> str:
        return f"{self.site}/team/arc2-evals/{key}"


def load(path) -> tuple[dict, list[dict]]:
    """A run document and its traces: a .json file (no traces), or a folder with run.json and trace_*.json."""
    path = Path(path)
    if path.is_dir():
        run = json.loads((path / "run.json").read_text(encoding="utf-8"))
        traces = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.glob("trace_*.json"))]
        return run, traces
    return json.loads(path.read_text(encoding="utf-8")), []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--site", help=f"default $ARC2_RUNS_SITE or {SITE}")
    ap.add_argument("--token-file", help="default $ARC2_RUNS_TOKEN_FILE or ~/.arc2runs/token")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    for name in ("validate", "publish"):
        p = sub.add_parser(name)
        p.add_argument("path", help="a run .json, or a folder with run.json and trace_*.json")
    p = sub.add_parser("delete")
    p.add_argument("key")
    p.add_argument("--yes", action="store_true", help="really delete the run and its traces")
    a = ap.parse_args(argv)

    if a.cmd == "validate":
        run, traces = load(a.path)
        problems = validate(run) + [p for t in traces for p in validate_trace(t, run.get("key"))]
        for problem in problems:
            print("problem:", problem)
        kind = run.get("kind", "accuracy") if isinstance(run, dict) else "?"
        print(f"{'INVALID' if problems else 'ok'}: {run.get('key') if isinstance(run, dict) else '?'} ({kind}), "
              f"{len(traces)} traces")
        return 1 if problems else 0
    try:
        client = Client(site=a.site, token_file=a.token_file)
        if a.cmd == "check":
            print(json.dumps(client.check(), indent=1))
        elif a.cmd == "publish":
            run, traces = load(a.path)
            print(client.publish(run, traces), f"({run.get('kind', 'accuracy')}, {len(traces)} traces)")
        elif a.cmd == "delete":
            if not a.yes:
                print("add --yes to delete", a.key, "and its traces")
                return 2
            print(json.dumps(client.delete(a.key)))
    except RunsError as exc:
        print("error:", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
