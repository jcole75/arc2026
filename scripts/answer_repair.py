#!/usr/bin/env python3
"""Close EOS-only reasoning and request one answer continuation; never read labels.

Original records/usage are preserved. Only newly returned content is parsed by
direct_arm.parse_grid. A durable launch journal prevents a resumed/preempted job
from generating twice for the same record (an interrupted request stays unknown).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo


def now():
    return datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(record):
    return record["task"], record["test_index"], record["attempt"]


def eligible(record):
    return record.get("finish") == "stop" and record.get("parsed") is False


def continuation_messages(messages, reasoning):
    if not isinstance(messages, list) or not messages or not isinstance(reasoning, str):
        raise ValueError("Repair requires original messages and saved reasoning")
    return [
        *copy.deepcopy(messages),
        {"role": "assistant", "content": "<think>\n" + reasoning.rstrip() + "\n</think>\n\n"},
    ]


class RepairClient:
    """One successful generation, with fallback only after explicit API rejection."""

    def __init__(
        self, base_url, model, *, effort="low", temperature=None, seed=None, tokenizer_path=None, endpoint="auto"
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.effort = effort
        self.temperature = temperature
        self.seed = seed
        self.tokenizer_path = tokenizer_path
        self.endpoint = endpoint
        self._tokenizer = None
        self._render_lock = threading.Lock()

    def render(self, messages):
        if not self.tokenizer_path:
            raise ValueError("Completions fallback requires --tokenizer (local model directory)")
        with self._render_lock:
            if self._tokenizer is None:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path, local_files_only=True)
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True,
                reasoning_effort=self.effort,
            )

    def post(self, endpoint, body, timeout):
        req = urllib.request.Request(
            self.base_url + endpoint,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def repair(self, messages, reasoning, parser, *, max_tokens=4096, timeout=300, seed=None):
        msgs = continuation_messages(messages, reasoning)
        sampling = {"model": self.model, "max_tokens": max_tokens}
        if self.temperature is not None:
            sampling["temperature"] = self.temperature
        seed = self.seed if seed is None else seed
        if seed is not None:
            sampling["seed"] = seed
        body = {
            **sampling,
            "messages": msgs,
            "continue_final_message": True,
            "add_generation_prompt": False,
            "chat_template_kwargs": {"reasoning_effort": self.effort},
        }
        started = time.monotonic()
        result = {
            "requested": True,
            "max_tokens": max_tokens,
            "parsed": False,
            "grid": None,
            "effort": self.effort,
            "temperature": self.temperature,
            "seed": seed,
        }
        endpoint = self.endpoint
        try:
            if endpoint != "completions":
                endpoint = "chat"
                try:
                    response = self.post("/v1/chat/completions", body, timeout)
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode(errors="replace")[:2000]
                    # No fallback for timeout, 5xx, context overflow or a generated-but-unparsed answer.
                    rejected = exc.code in (400, 404, 422) and (
                        exc.code == 404
                        or any(
                            t in detail.lower()
                            for t in ("continue_final_message", "add_generation_prompt", "final message")
                        )
                    )
                    if self.endpoint != "auto" or not rejected:
                        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
                    result["chat_rejection"] = {"status": exc.code, "detail": detail}
                    endpoint = "completions"
            if endpoint == "completions":
                prompt = self.render(msgs)
                result["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Repair deadline expired before completions fallback")
                response = self.post(
                    "/v1/completions", {**sampling, "prompt": prompt, "add_special_tokens": False}, remaining
                )
            choice = response["choices"][0]
            message = choice.get("message") or {}
            content = (message.get("content") or "") if endpoint == "chat" else (choice.get("text") or "")
            grid = parser(content)
            result.update(
                finish=choice.get("finish_reason"),
                usage=response.get("usage"),
                content=content,
                reasoning=message.get("reasoning") or message.get("reasoning_content") or "",
                parsed=grid is not None,
                grid=grid,
            )
        except Exception as exc:  # A launched request is never automatically regenerated.
            result["error"] = repr(exc)[:2000]
        result.update(endpoint=endpoint, seconds=round(time.monotonic() - started, 3))
        return result


def repair_fields(result):
    return {
        "repair_" + name: result.get(name)
        for name in ("requested", "max_tokens", "finish", "usage", "parsed", "grid", "endpoint", "seconds", "error")
    }


def atomic_json(path, value, *, lines=False):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as stream:
        if lines:
            for row in value:
                stream.write(json.dumps(row) + "\n")
        else:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def load_source(run):
    rows = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines() if line.strip()]
    if len({key(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate original records; freeze one record per task/test/attempt first")
    if any(not isinstance(row["test_index"], int) for row in rows):
        raise ValueError("Joint-output traces require independent single-output records")
    submission = json.loads((run / "submission.json").read_text())
    traces = {}
    for row in rows:
        if not eligible(row):
            continue
        path = run / "traces" / "{}_{}_a{}.json.gz".format(*key(row))
        with gzip.open(path, "rt") as stream:
            trace = json.load(stream)
        if key(trace) != key(row) or trace.get("finish") != "stop":
            raise ValueError("Trace identity/finish mismatch: " + str(path))
        continuation_messages(trace.get("messages"), trace.get("reasoning"))
        traces[key(row)] = (path, trace)
    return rows, submission, traces


def token_sum(rows, field, token):
    return sum((row.get(field) or {}).get(token, 0) or 0 for row in rows)


def summary(rows, launches, started):
    targets = [r for r in rows if eligible(r)]
    responded = [r for r in targets if r.get("repair_finish") is not None]
    repair_tokens = {
        t: token_sum(rows, "repair_usage", t) for t in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    original_tokens = {t: token_sum(rows, "usage", t) for t in repair_tokens}
    return {
        "created_ct": now(),
        "records": len(rows),
        "eligible": len(targets),
        "original_parsed": sum(r.get("parsed") is True for r in rows),
        "recovered_answers": sum(r.get("repair_parsed") is True for r in targets),
        "requests_launched": len(launches),
        "responses_received": len(responded),
        "errors": sum(bool(r.get("repair_error")) for r in targets),
        "unreturned_requests": len(launches) - len(responded),
        "complete": len(responded) == len(targets),
        "original_tokens": original_tokens,
        "repair_tokens": repair_tokens,
        "combined_completion_tokens": original_tokens["completion_tokens"] + repair_tokens["completion_tokens"],
        "seconds": round(time.monotonic() - started, 3),
        "correctness": "Not scored; labels are only read by the offline host grader.",
    }


def run_repairs(args):
    run = Path(args.run_dir).resolve()
    out = Path(args.out).resolve() if args.out else run
    rows, submission, traces = load_source(run)
    original_keys = {key(row) for row in rows}
    if args.expected_records is not None and len(rows) != args.expected_records:
        raise ValueError("Source record count changed")
    if args.expected_eligible is not None and len(traces) != args.expected_eligible:
        raise ValueError("Eligible trace count changed")
    contract = {
        "source_run": str(run),
        "source_hashes": {n: file_hash(run / n) for n in ("records.jsonl", "submission.json")},
        "trace_hashes": {str(p.relative_to(run)): file_hash(p) for p, _ in traces.values()},
        "model": args.model,
        "effort": args.effort,
        "temperature": args.temperature,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "grid_format": args.grid_format,
        "endpoint": args.endpoint,
        "tokenizer": args.tokenizer,
    }
    if args.preflight:
        print(json.dumps({"records": len(rows), "eligible": len(traces), "contract": contract}))
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "repair_manifest.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text())["contract"] != contract:
            raise ValueError("Existing repair requires --resume with the identical frozen contract")
        rows = [json.loads(line) for line in (out / "records_repaired.jsonl").read_text().splitlines()]
    else:
        if any(
            (out / name).exists()
            for name in (
                "records_repaired.jsonl",
                "repair_requests.jsonl",
                "submission_repaired.json",
                "repair_summary.json",
            )
        ):
            raise ValueError("Repair outputs already exist without a matching manifest")
        atomic_json(out / "records_repaired.jsonl", rows, lines=True)
        atomic_json(
            manifest,
            {"created_ct": now(), "contract": contract, "source_sha256": file_hash(__file__), "args": vars(args)},
        )
    journal = out / "repair_requests.jsonl"
    launches = set()
    if journal.exists():
        launches = {tuple(json.loads(line)["key"]) for line in journal.read_text().splitlines() if line.strip()}
    index = {key(row): i for i, row in enumerate(rows)}
    if set(index) != original_keys:
        raise ValueError("Repaired record membership changed")
    for row in rows:
        if eligible(row) and row.get("repair_parsed"):
            submission[row["task"]][row["test_index"]][f"attempt_{row['attempt']}"] = row["repair_grid"]
    try:
        from . import direct_arm as direct
    except ImportError:
        import direct_arm as direct
    direct.GRID_FORMAT = args.grid_format
    client = RepairClient(
        args.base_url,
        args.model,
        effort=args.effort,
        temperature=args.temperature,
        seed=args.seed,
        tokenizer_path=args.tokenizer,
        endpoint=args.endpoint,
    )
    lock = threading.Lock()
    started = time.monotonic()

    def snapshot():
        atomic_json(out / "records_repaired.jsonl", rows, lines=True)
        atomic_json(out / "submission_repaired.json", submission)
        atomic_json(out / "repair_summary.json", summary(rows, launches, started))

    snapshot()

    def repair_one(k):
        timeout = args.request_timeout
        with lock:
            if k in launches:
                return
            if args.deadline_seconds:
                timeout = min(timeout, args.deadline_seconds - (time.monotonic() - started))
                if timeout <= 0:
                    return
            path, trace = traces[k]
            # Write before sending: a preemption/network timeout cannot cause a duplicate generation on resume.
            with journal.open("a") as stream:
                stream.write(json.dumps({"key": list(k), "launched_ct": now(), "trace_sha256": file_hash(path)}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            launches.add(k)
        result = client.repair(
            trace["messages"], trace["reasoning"], direct.parse_grid, max_tokens=args.max_tokens, timeout=timeout
        )
        trace_dir = out / "traces_repaired"
        trace_dir.mkdir(exist_ok=True)
        with gzip.open(trace_dir / "{}_{}_a{}.json.gz".format(*k), "wt") as stream:
            json.dump(
                {
                    "task": k[0],
                    "test_index": k[1],
                    "attempt": k[2],
                    "source_trace": str(path),
                    "messages": continuation_messages(trace["messages"], trace["reasoning"]),
                    **result,
                },
                stream,
            )
        with lock:
            rows[index[k]].update(repair_fields(result))
            if result["parsed"]:
                submission[k[0]][k[1]][f"attempt_{k[2]}"] = result["grid"]
            snapshot()
            print(json.dumps({"key": k, **repair_fields(result)}), flush=True)

    with ThreadPoolExecutor(args.concurrency) as executor:
        list(executor.map(repair_one, traces))
    result = summary(rows, launches, started)
    atomic_json(out / "repair_summary.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", help="default: write repair artifacts next to the original run")
    ap.add_argument("--base-url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--temperature", type=float, help="omit to inherit server generation_config temperature")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--request-timeout", type=float, default=300)
    ap.add_argument("--deadline-seconds", type=float, default=0)
    ap.add_argument("--tokenizer", help="local model path for tokenizer-rendered completions fallback")
    ap.add_argument("--endpoint", choices=("auto", "chat", "completions"), default="auto")
    ap.add_argument("--grid-format", choices=("json", "digits"), default="json")
    ap.add_argument("--expected-records", type=int)
    ap.add_argument("--expected-eligible", type=int)
    ap.add_argument("--preflight", action="store_true", help="CPU-only trace validation; writes no outputs")
    ap.add_argument("--resume", action="store_true", help="never retry already journaled requests")
    args = ap.parse_args()
    if (
        not 0 < args.max_tokens <= 4096
        or args.concurrency <= 0
        or args.request_timeout <= 0
        or args.deadline_seconds < 0
    ):
        ap.error("Repair tokens must be 1..4096, concurrency/timeout positive, and deadline nonnegative")
    result = run_repairs(args)
    if result is not None and not result["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
