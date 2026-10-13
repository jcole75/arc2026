#!/usr/bin/env python3
"""ARC program induction with training-only execution feedback against local vLLM.

Reuses direct_arm's ARC Prize renderer, grid parser, history fields, and trace
format. Round 1 defaults to xhigh / 102,400 output tokens with no thinking cap;
up to two same-conversation repairs get 32,768 tokens each. No test labels are
read. Records keep verified program and model-grid candidates separately. C16
adds direct_then_program and heldout_pair modes without changing C13's default.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import selectors
import subprocess
import sys
import threading
import time
import urllib.request
from zoneinfo import ZoneInfo


try:
    from . import direct_arm as direct
except ImportError:
    try:
        import program_arm_direct as direct  # Immutable staged copy; leave live direct_arm.py alone.
    except ImportError:
        import direct_arm as direct


INSTRUCTION = """Derive one general transformation from every training pair. Do not memorize examples.
Respond with (a) 'Rule:' and a short rule statement, (b) exactly one fenced python block defining
transform(grid: list[list[int]]) -> list[list[int]], and (c) 'Test Output:' followed by your own
predicted output grid for the current test input, in the same grid format as the examples.
The function must be deterministic and apply independently to any input. Use pure Python and the
computation-only standard library: math, cmath, collections, itertools, functools, operator, copy,
heapq, bisect, statistics, fractions, decimal, re, string, typing, enum, dataclasses, array, numbers.
NumPy is unavailable. No I/O, network, subprocesses, private attributes, or environment access.
Return a rectangular list of lists of integer colors 0..9, with dimensions at most 30 by 30.
Your program will be executed on every training input and the visible test inputs. Only training
outputs will be used as correctness feedback. Check that your rule explains every demonstration.
"""
PROGRAM_FOLLOWUP = (
    """Write the Python transform that implements the rule you used for your direct answer.
Keep that answer's rule unless the training demonstrations refute it. Give a short 'Rule:' and
exactly one complete fenced python transform(grid) implementing the rule.
"""
    + INSTRUCTION
)
FENCE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
WORKER = Path(__file__).with_name("program_sandbox.py")


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def valid_grid(grid):
    return (
        isinstance(grid, list)
        and 1 <= len(grid) <= 30
        and all(isinstance(row, list) and 1 <= len(row) <= 30 for row in grid)
        and len({len(row) for row in grid}) == 1
        and all(type(cell) is int and 0 <= cell <= 9 for row in grid for cell in row)
    )


def parse_response(content):
    """Extract the last complete Python block, never treating code literals as answers."""
    content = content or ""
    blocks = [
        m
        for m in FENCE.finditer(content)
        if m.group(1).strip().lower() in ("python", "py")
        or (not m.group(1).strip() and re.search(r"\bdef\s+transform\s*\(", m.group(2)))
    ]
    program = blocks[-1].group(2).strip() if blocks else None
    answer = content
    for match in reversed(blocks):
        answer = answer[: match.start()] + "\n" + answer[match.end() :]
    # A cut-off Python fence cannot supply an answer via a program's literals.
    answer = re.split(r"```(?:python|py)\s*\n", answer, flags=re.I)[0]
    labels = list(re.finditer(r"Test\s+Output\s*:", answer, re.I))
    grid = direct.parse_grid(answer[labels[-1].end() :] if labels else answer)
    rule = re.search(r"Rule:\s*([^`]*?)(?:\n\s*\n|\n\s*```|$)", content, re.I)
    return {
        "program": program,
        "program_sha256": sha256(program) if program else None,
        "program_error": None if program else "No complete fenced Python program",
        "model_grid": grid if valid_grid(grid) else None,
        "rule": rule.group(1).strip()[:2000] if rule else None,
    }


def sandbox_call(payload, timeout=10, memory_mb=512):  # noqa: PLR0912
    """Execute one input in a fresh subprocess, bounding time, memory, and result bytes."""
    started = time.monotonic()
    data = json.dumps({**payload, "timeout": timeout, "memory_mb": memory_mb}).encode()
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-S", str(WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/",
        env=env,
        close_fds=True,
    )
    output = {"stdout": bytearray(), "stderr": bytearray()}
    error = None
    try:
        # Only the trusted worker runs while input is written. Generated code starts after EOF.
        proc.stdin.write(data)
        proc.stdin.close()
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
            selector.register(proc.stderr, selectors.EVENT_READ, "stderr")
            while selector.get_map():
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    error = {"exception": f"Timeout: exceeded {timeout:.3f} seconds", "error_kind": "timeout"}
                    break
                for key, _ in selector.select(min(remaining, 0.1)):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    output[key.data].extend(chunk)
                    if sum(map(len, output.values())) > 1_048_576:
                        error = {"exception": "OutputLimit: exceeded 1 MiB", "error_kind": "output_limit"}
                        break
                if error:
                    break
        if error:
            proc.kill()
        proc.wait(timeout=max(0.1, timeout - (time.monotonic() - started)))
        if error is None:
            try:
                result = json.loads(output["stdout"])
                if not isinstance(result, dict) or proc.returncode:
                    raise ValueError("Invalid sandbox receipt")
                error = result
            except (ValueError, UnicodeError):
                detail = output["stderr"].decode(errors="replace")[-1000:]
                error = {"exception": f"SandboxExit: rc={proc.returncode} {detail}", "error_kind": "worker_exit"}
    except (OSError, subprocess.TimeoutExpired) as exc:
        proc.kill()
        proc.wait()
        error = {"exception": type(exc).__name__ + ": " + str(exc)[:1000], "error_kind": "worker_exit"}
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            stream.close()
    return {**error, "seconds": round(time.monotonic() - started, 3)}


def sandbox_self_test():
    receipt = sandbox_call({"probe": True})
    if receipt.get("probe") != dict.fromkeys(("file_read", "file_write", "network", "fork"), True):
        raise RuntimeError("Sandbox preflight failed: " + json.dumps(receipt))
    return receipt


def grid_diff(expected, produced):
    """Dot-mask correct cells; retain both colors at mismatches, including missing cells."""
    eh, ew = len(expected), len(expected[0])
    ph, pw = (len(produced), len(produced[0])) if produced else (0, 0)
    wrong, correct, expected_mask, produced_mask = [], 0, [], []
    for row in range(max(eh, ph)):
        em, pm = [], []
        for col in range(max(ew, pw)):
            e = expected[row][col] if row < eh and col < ew else None
            p = produced[row][col] if row < ph and col < pw else None
            if e is None and p is None:
                em.append("-")
                pm.append("-")
            elif e == p:
                em.append(".")
                pm.append(".")
                correct += 1
            else:
                wrong.append((row, col))
                em.append(str(e) if e is not None else "-")
                pm.append(str(p) if p is not None else "-")
        expected_mask.append(" ".join(em))
        produced_mask.append(" ".join(pm))
    return {
        "expected_shape": [eh, ew],
        "produced_shape": [ph, pw],
        "shape_match": [eh, ew] == [ph, pw],
        "correct_cells": correct,
        "mismatch_count": len(wrong),
        "mismatch_bbox": (
            [min(r for r, _ in wrong), min(c for _, c in wrong), max(r for r, _ in wrong), max(c for _, c in wrong)]
            if wrong
            else None
        ),
        "expected_diff": "\n".join(expected_mask),
        "produced_diff": "\n".join(produced_mask),
    }


def verify_program(
    program,
    task,
    model_grid,
    test_index,
    *,
    timeout=10,
    memory_mb=512,
    hard_stop=None,
    heldout_index=None,
    heldout_blind=False,
):
    """Expected training outputs stay in this host verifier; child sees one input only."""
    started = time.monotonic()

    def execute(grid):
        if not program:
            return {"exception": "No complete program", "error_kind": "parse_error"}
        budget = timeout if hard_stop is None else min(timeout, hard_stop - time.monotonic())
        if budget <= 0:
            return {"exception": "DeadlineExceeded: verification not launched", "error_kind": "deadline"}
        return sandbox_call({"program": program, "input": grid}, budget, memory_mb)

    training, tests = [], []
    for i, pair in enumerate(task["train"]):
        if i == heldout_index:
            continue
        result = execute(pair["input"])
        produced = result.pop("grid", None)
        training.append(
            {
                "index": i,
                "pass": produced == pair["output"] and produced is not None,
                "expected": pair["output"],
                "input": pair["input"],
                "produced": produced,
                "checked": True,
                "diff": grid_diff(pair["output"], produced),
                **result,
            }
        )
    visible_pass = bool(training) and all(pair["pass"] for pair in training)
    heldout = None
    if heldout_index is not None:
        pair = task["train"][heldout_index]
        result = execute(pair["input"]) if visible_pass else {"skipped": "visible_pairs_failed"}
        produced = result.pop("grid", None)
        heldout = {
            "index": heldout_index,
            "checked": visible_pass,
            "blind": heldout_blind,
            "pass": (produced == pair["output"] and produced is not None) if visible_pass else None,
            "input": pair["input"],
            "expected": pair["output"],
            "produced": produced,
            "diff": grid_diff(pair["output"], produced) if visible_pass else None,
            **result,
        }
        training.append(heldout)
        training.sort(key=lambda pair: pair["index"])
    for i, pair in enumerate(task["test"]):
        result = execute(pair["input"])
        tests.append({"test_index": i, "produced": result.pop("grid", None), **result})
    passed = bool(training) and all(pair["pass"] is True for pair in training)
    produced = tests[test_index]["produced"]
    return {
        "state": "passed" if passed else ("failed" if program else "parse_error"),
        "all_train_pass": passed,
        "visible_train_pass": visible_pass,
        "heldout": heldout,
        "heldout_pass": heldout["pass"] if heldout else None,
        "train_pass_count": sum(pair["pass"] is True for pair in training),
        "train_pair_count": len(training),
        "train": training,
        "test": tests,
        "program_model_agree": (produced == model_grid if produced is not None and model_grid is not None else None),
        "seconds": round(time.monotonic() - started, 3),
    }


def feedback_prompt(verification):
    parts = ["Your program failed the training-pair verifier. Repair the general rule using this feedback."]
    for pair in verification["train"]:
        if pair["pass"] or pair.get("checked") is False:
            continue
        parts.append(
            f"Training Example {pair['index']}:\nInput:\n{direct.fmt(pair['input'])}\n"
            f"Expected:\n{direct.fmt(pair['expected'])}"
        )
        if pair.get("exception"):
            parts.append("Exception: " + pair["exception"])
        else:
            parts.append("Produced:\n" + direct.fmt(pair["produced"]))
        diff = pair.get("diff")
        if diff:
            parts.append(
                f"Shapes expected/produced: {diff['expected_shape']} / {diff['produced_shape']}; "
                f"correct cells: {diff['correct_cells']}; mismatching cells: {diff['mismatch_count']}; "
                f"wrong-cell bbox (inclusive row,col): {diff['mismatch_bbox']}\n"
                "Differences (. = correct, - = missing cell):\nExpected:\n"
                + diff["expected_diff"]
                + "\nProduced:\n"
                + diff["produced_diff"]
            )
    parts.append(
        "Give a corrected short Rule, one complete fenced Python transform(grid), and your own Test Output "
        "grid for the current test input. Recheck every training pair. Keep the same format and restrictions."
    )
    return "\n\n".join(parts)


def answer_slots(candidate_a, candidate_b):
    first = candidate_a if candidate_a is not None else candidate_b
    other = candidate_b if candidate_a is not None else None
    return {
        "attempt_1": first if first is not None else [[0]],
        "attempt_2": other if other is not None and other != first else [[0]],
    }


def policy_fields(record):
    """Null slots are explicit in records; the legacy submission schema uses [[0]]."""
    if record.get("mode") == "direct_then_program":
        first, first_source = record.get("candidate_d"), "D"
        a, c = record.get("candidate_a"), record.get("candidate_c")
        if record.get("verified") and a is not None and a != first:
            second, second_source = a, "A"
        elif c is not None and c != first:
            second, second_source = c, "C"
        else:
            second, second_source = None, None
    else:
        a, b = record.get("candidate_a"), record.get("candidate_b")
        first, first_source = (a, "A") if a is not None else (b, "B" if b is not None else None)
        second = b if a is not None and b is not None and b != first else None
        second_source = "B" if second is not None else None
    return {
        "attempt_1": first,
        "attempt_2": second,
        "attempt_1_source": first_source if first is not None else None,
        "attempt_2_source": second_source,
    }


class ProgramArm:
    def __init__(self, args, challenges, template):
        self.args, self.challenges, self.template = args, challenges, template
        self.out = Path(args.out)
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.submission = {}
        self.hard_stop = self.started + args.hard_deadline_seconds if args.hard_deadline_seconds else None

    def budget(self, requested, hist_tokens, user, feedback=False, sandbox_cases=1):
        elapsed = time.monotonic() - self.started
        if self.args.deadline_seconds and elapsed >= self.args.deadline_seconds:
            return 0, "launch_deadline"
        tokens = min(requested, self.args.context_tokens - hist_tokens - len(user) // 2 - 2048)
        if self.hard_stop is not None:
            remaining = self.hard_stop - time.monotonic() - self.args.sandbox_timeout * sandbox_cases
            if remaining <= 0:
                return 0, "hard_deadline"
            if self.args.stream_tokens_per_second > 0:
                tokens = min(tokens, int(remaining * 0.95 * self.args.stream_tokens_per_second))
        minimum = self.args.min_feedback_tokens if feedback else self.args.min_useful_tokens
        return (tokens, None) if tokens >= minimum else (0, "insufficient_time_or_context")

    def post(self, body):
        timeout = self.args.http_timeout
        if self.hard_stop is not None:
            timeout = min(timeout, max(0.001, self.hard_stop - time.monotonic()))
        request = urllib.request.Request(
            self.args.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def persist(self, record):
        with self.lock:
            record.update(policy_fields(record))
            self.submission[record["task"]][record["test_index"]] = {
                key: record[key] if record[key] is not None else [[0]] for key in ("attempt_1", "attempt_2")
            }
            temporary = self.out / "submission.json.tmp"
            temporary.write_text(json.dumps(self.submission))
            temporary.replace(self.out / "submission.json")
            with (self.out / "records.jsonl").open("a") as fh:
                fh.write(json.dumps(record) + "\n")
            print(
                json.dumps(
                    {
                        k: record.get(k)
                        for k in (
                            "task",
                            "test_index",
                            "round_count",
                            "complete",
                            "stop_reason",
                            "verified",
                            "tokens_per_round",
                            "seconds",
                        )
                    }
                ),
                flush=True,
            )

    def run_unit(self, job):  # noqa: PLR0912, PLR0915
        if self.args.mode == "direct_then_program":
            try:
                from .program_arm_variants import run_direct_then_program
            except ImportError:
                from program_arm_variants import run_direct_then_program
            return run_direct_then_program(self, job)
        task_id, indices = job
        task = self.challenges[task_id]
        history, hist_tokens, verified = [], 0, {}
        heldout_index = len(task["train"]) - 1 if self.args.mode == "heldout_pair" and len(task["train"]) >= 3 else None
        heldout_revealed = False
        for chain_step, j in enumerate(indices):
            started = time.monotonic()
            prompt_task = (
                {**task, "train": task["train"][:heldout_index]}
                if (heldout_index is not None and not heldout_revealed)
                else task
            )
            base = direct.with_before_response(direct.build_prompt(self.template, prompt_task, j), INSTRUCTION)
            user = (
                "Now apply the same transformation independently to this new test input.\n\n--Test Input--\n"
                + direct.fmt(task["test"][j]["input"])
                + "\n--End of Test Input--\n\n"
                + INSTRUCTION
                if history
                else base
            )
            requested = self.args.max_tokens
            if history:
                room = self.args.context_tokens - hist_tokens - len(user) // 2 - 2048
                if min(self.args.chain_max_tokens, room) < self.args.min_useful_tokens // 2:
                    history, hist_tokens, user = [], 0, base
                else:
                    requested = min(requested, self.args.chain_max_tokens, room)
            messages = [*history, {"role": "user", "content": user}]
            record = {
                "task": task_id,
                "mode": self.args.mode,
                "heldout_index": heldout_index,
                "heldout_revealed_before_request": heldout_revealed,
                "test_index": j,
                "attempt": 1,
                "chain_step": chain_step,
                "max_tokens": requested,
                "rounds": [],
                "candidate_a": verified.get(j, {}).get("grid"),
                "candidate_a_source": verified.get(j, {}).get("source"),
                "candidate_b": None,
                "complete": False,
            }
            last_finish, last_answer = None, None
            visible_repairs, heldout_repair_used = 0, False
            for round_index in range(self.args.feedback_rounds + 2):
                requested_round = requested if round_index == 0 else self.args.feedback_max_tokens
                max_tokens, skipped = self.budget(
                    requested_round,
                    hist_tokens,
                    user,
                    feedback=round_index > 0,
                    sandbox_cases=len(task["train"]) + len(task["test"]),
                )
                if skipped:
                    record.update(skipped=skipped if not record["rounds"] else None, stop_reason=skipped, complete=True)
                    break
                body = {
                    "model": self.args.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"reasoning_effort": "xhigh"},
                    "seed": self.args.seed_base + round_index * 500,
                }
                if round_index == 0:
                    record["max_tokens"] = max_tokens
                if self.args.temperature is not None:
                    body["temperature"] = self.args.temperature
                if self.args.top_logprobs:
                    body.update(logprobs=True, top_logprobs=self.args.top_logprobs)
                request_started = time.monotonic()
                round_rec = {
                    "round": round_index + 1,
                    "max_tokens": max_tokens,
                    "seed": body["seed"],
                    "prompt_sha256": sha256(json.dumps(messages, sort_keys=True)),
                    "parsed": False,
                }
                with self.lock, (self.out / "requests.jsonl").open("a") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "task": task_id,
                                "test_index": j,
                                **round_rec,
                                "launched_seconds": round(request_started - self.started, 3),
                            }
                        )
                        + "\n"
                    )
                try:
                    response = self.post(body)
                    choice = response["choices"][0]
                    content = choice["message"].get("content") or ""
                    reasoning = choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or ""
                    parsed = parse_response(content)
                    verification = verify_program(
                        parsed["program"],
                        task,
                        parsed["model_grid"],
                        j,
                        timeout=self.args.sandbox_timeout,
                        memory_mb=self.args.sandbox_memory_mb,
                        hard_stop=self.hard_stop,
                        heldout_index=heldout_index,
                        heldout_blind=heldout_index is not None and not heldout_revealed,
                    )
                    round_rec.update({k: v for k, v in parsed.items() if k != "program"})
                    round_rec.update(
                        finish=choice.get("finish_reason"),
                        usage=response.get("usage"),
                        parsed=parsed["model_grid"] is not None,
                        reasoning_chars=len(reasoning),
                        program_chars=len(parsed["program"] or ""),
                        verification=verification,
                    )
                    if self.args.top_logprobs:
                        round_rec["conf"] = direct.deepconf_summary(choice.get("logprobs"))
                        record["conf"] = round_rec["conf"]
                    if verification["all_train_pass"]:
                        for test in verification["test"]:
                            if test["produced"] is not None:
                                verified[test["test_index"]] = {
                                    "grid": test["produced"],
                                    "source": {
                                        "chain_step": chain_step,
                                        "test_index": j,
                                        "round": round_index + 1,
                                        "program_sha256": parsed["program_sha256"],
                                    },
                                }
                    record.update(
                        candidate_a=verified.get(j, {}).get("grid"),
                        candidate_a_source=verified.get(j, {}).get("source"),
                        candidate_b=parsed["model_grid"],
                        verification=verification,
                        finish=choice.get("finish_reason"),
                        parsed=parsed["model_grid"] is not None,
                        reasoning_chars=len(reasoning),
                        program_sha256=parsed["program_sha256"],
                    )
                    if self.args.save_traces:
                        trace = {
                            "task": task_id,
                            "test_index": j,
                            "attempt": 1,
                            "chain_step": chain_step,
                            "messages": messages,
                            "reasoning": reasoning,
                            "content": content,
                            **round_rec,
                            "program": parsed["program"],
                        }
                        with gzip.open(
                            self.out / "traces" / f"{task_id}_{j}_a1_r{round_index + 1}.json.gz", "wt"
                        ) as fh:
                            json.dump(trace, fh)
                    usage = response.get("usage") or {}
                    messages = [*messages, {"role": "assistant", "content": content, "reasoning_content": reasoning}]
                    hist_tokens = (usage.get("prompt_tokens") or len(json.dumps(body["messages"])) // 2) + (
                        usage.get("completion_tokens") or (len(content) + len(reasoning)) // 2
                    )
                    last_finish, last_answer = (
                        choice.get("finish_reason"),
                        parsed["model_grid"] or record["candidate_a"],
                    )
                    if verification["all_train_pass"]:
                        record.update(complete=True, stop_reason="all_train_pass")
                    else:
                        heldout_failure = verification["visible_train_pass"] and verification["heldout_pass"] is False
                        can_repair = (
                            not heldout_repair_used
                            and (heldout_failure or visible_repairs < self.args.feedback_rounds)
                            and round_index < self.args.feedback_rounds + 1
                        )
                        if can_repair:
                            if heldout_failure:
                                heldout_revealed, heldout_repair_used = True, True
                            else:
                                visible_repairs += 1
                            user = feedback_prompt(verification)
                            if heldout_failure:
                                user = (
                                    "The pair withheld from the prompt failed its held-out check. "
                                    "It is now revealed below; this is your one held-out repair.\n\n" + user
                                )
                            messages = [*messages, {"role": "user", "content": user}]
                        else:
                            record.update(complete=True, stop_reason="feedback_round_limit")
                except Exception as exc:
                    round_rec.update(error=repr(exc)[:1000])
                    record.update(error=round_rec["error"], complete=True, stop_reason="request_error")
                    last_finish, last_answer = None, None
                round_rec["seconds"] = round(time.monotonic() - request_started, 3)
                record["rounds"].append(round_rec)
                record.update(
                    round_count=len(record["rounds"]),
                    tokens_per_round=[(r.get("usage") or {}).get("completion_tokens") for r in record["rounds"]],
                    usage={
                        key: sum((r.get("usage") or {}).get(key, 0) or 0 for r in record["rounds"])
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                    },
                    seconds=round(time.monotonic() - started, 3),
                    verified=record["candidate_a"] is not None,
                    agreement=(
                        record["candidate_a"] == record["candidate_b"]
                        if record["candidate_a"] is not None and record["candidate_b"] is not None
                        else None
                    ),
                    heldout_initial_check=next(
                        (
                            r["verification"]["heldout"]
                            for r in record["rounds"]
                            if ((r.get("verification") or {}).get("heldout") or {}).get("checked")
                        ),
                        None,
                    )
                    if heldout_index is not None
                    else None,
                    heldout_revealed=heldout_revealed,
                )
                self.persist(record)
                if record["complete"]:
                    break
            if not record.get("round_count") or not record["complete"]:
                record.update(
                    round_count=len(record["rounds"]),
                    seconds=round(time.monotonic() - started, 3),
                    verified=record["candidate_a"] is not None,
                )
            # A budget skip after a completed round gets a final snapshot as well.
            if record.get("skipped") or record.get("stop_reason") in (
                "launch_deadline",
                "hard_deadline",
                "insufficient_time_or_context",
            ):
                self.persist(record)
            history = messages if self.args.chain_tests and last_finish == "stop" and last_answer is not None else []
            if not history:
                hist_tokens = 0


def argument_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--challenges")
    ap.add_argument("--out")
    ap.add_argument("--model")
    ap.add_argument("--base-url", default="http://127.0.0.1:8042")
    ap.add_argument("--mode", choices=["program_first", "direct_then_program", "heldout_pair"], default="program_first")
    ap.add_argument("--effort", choices=["xhigh"], default="xhigh")
    ap.add_argument("--max-tokens", type=int, default=102400)
    ap.add_argument("--attempts", type=int, choices=[1], default=1, help="two slots hold the two answer policies")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--template", default=str(Path(__file__).with_name("arcprize_system_prompt.txt")))
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--deadline-seconds", type=float, default=0)
    ap.add_argument("--hard-deadline-seconds", type=float, default=0)
    ap.add_argument("--stream-tokens-per-second", type=float, default=0)
    ap.add_argument("--min-useful-tokens", type=int, default=49152)
    ap.add_argument("--seed-base", type=int, default=20261013)
    ap.add_argument("--targets", help="JSON list of [task_id, test_index, optional priority]")
    ap.add_argument("--chain-tests", action="store_true")
    ap.add_argument("--context-tokens", type=int, default=262144)
    ap.add_argument("--chain-max-tokens", type=int, default=102400)
    ap.add_argument("--feedback-rounds", type=int, choices=range(3), default=None)
    ap.add_argument("--feedback-max-tokens", type=int, default=None)
    ap.add_argument("--min-feedback-tokens", type=int, default=2048)
    ap.add_argument("--grid-format", choices=["json", "digits"], default="json")
    ap.add_argument("--extra-instruction", default="")
    ap.add_argument("--top-logprobs", type=int, default=0)
    ap.add_argument("--save-traces", action="store_true")
    ap.add_argument("--http-timeout", type=float, default=86400)
    ap.add_argument("--sandbox-timeout", type=float, default=10)
    ap.add_argument("--sandbox-memory-mb", type=int, default=512)
    ap.add_argument("--sandbox-self-test", action="store_true")
    return ap


def main(argv=None):  # noqa: PLR0912
    ap = argument_parser()
    args = ap.parse_args(argv)
    if args.feedback_rounds is None:
        args.feedback_rounds = 1 if args.mode == "direct_then_program" else 2
    if args.feedback_max_tokens is None:
        args.feedback_max_tokens = 24576 if args.mode == "direct_then_program" else 32768
    if args.mode == "direct_then_program" and (args.feedback_rounds > 1 or args.feedback_max_tokens > 24576):
        ap.error("direct_then_program permits one repair and at most 24576 follow-up tokens")
    if args.sandbox_self_test:
        print(json.dumps(sandbox_self_test()))
        return
    if not all((args.challenges, args.out, args.model)):
        ap.error("--challenges, --out, and --model are required")
    if not 1 <= args.feedback_max_tokens <= 32768 or not 0 < args.sandbox_timeout <= 10:
        ap.error("feedback-max-tokens must be 1..32768 and sandbox-timeout must be >0..10")
    if (
        min(
            args.max_tokens,
            args.concurrency,
            args.sandbox_memory_mb,
            args.http_timeout,
            args.context_tokens,
            args.chain_max_tokens,
            args.min_useful_tokens,
            args.min_feedback_tokens,
        )
        <= 0
    ):
        ap.error("budgets, concurrency, and timeouts must be positive")
    direct.GRID_FORMAT, direct.EXTRA_INSTRUCTION = args.grid_format, args.extra_instruction
    challenges = json.loads(Path(args.challenges).read_text())
    for task_id, task in challenges.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", task_id) or not task["train"] or not task["test"]:
            ap.error("Require safe task IDs and nonempty train/test pairs")
        if any("output" in pair for pair in task["test"]):
            ap.error("Test outputs are prohibited in challenges")
    template = Path(args.template).read_text() if args.template else direct.FALLBACK_TEMPLATE
    if args.targets:
        entries = json.loads(Path(args.targets).read_text())
        pairs = [(str(e[0]), int(e[1]), int(e[2]) if len(e) > 2 else 0) for e in entries]
        if len({(t, j) for t, j, _ in pairs}) != len(pairs) or any(
            t not in challenges or not 0 <= j < len(challenges[t]["test"]) for t, j, _ in pairs
        ):
            ap.error("Targets must be unique valid task/test pairs")
    else:
        pairs = [(t, j, 0) for t, task in challenges.items() for j in range(len(task["test"]))]
    groups = {}
    for t, j, priority in pairs:
        key = t if args.chain_tests else (t, j)
        group = groups.setdefault(key, {"task": t, "indices": [], "priority": priority})
        group["indices"].append(j)
        group["priority"] = min(group["priority"], priority)
    units = sorted(groups.values(), key=lambda group: (group["priority"], len(json.dumps(challenges[group["task"]]))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "records.jsonl").exists():
        ap.error("Output already contains records; use a fresh output directory")
    sandbox = sandbox_self_test()
    (out / "traces").mkdir(exist_ok=True)
    (out / "TEMPLATE_USED.txt").write_text(template)
    manifest = {
        "created_ct": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "args": vars(args),
        "python": sys.version,
        "machine": platform.machine(),
        "sandbox": sandbox,
        "files": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), WORKER, Path(direct.__file__), Path(args.challenges))
        },
        "template_sha256": sha256(template),
        "program_instruction": INSTRUCTION,
        "program_followup": PROGRAM_FOLLOWUP if args.mode == "direct_then_program" else None,
        "targets": pairs,
        "task_count": len({t for t, _, _ in pairs}),
        "output_count": len(pairs),
        "record_policy": "latest snapshot per (task,test_index,attempt); rounds are cumulative",
    }
    if args.mode == "direct_then_program":
        path = Path(__file__).with_name("program_arm_variants.py")
        manifest["files"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.targets:
        manifest["files"][args.targets] = hashlib.sha256(Path(args.targets).read_bytes()).hexdigest()
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    arm = ProgramArm(args, challenges, template)
    arm.submission = {
        t: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in challenges[t]["test"]] for t in {t for t, _, _ in pairs}
    }
    (out / "submission.json").write_text(json.dumps(arm.submission))
    with ThreadPoolExecutor(args.concurrency) as executor:
        list(executor.map(arm.run_unit, [(group["task"], sorted(group["indices"])) for group in units]))
    (out / "DONE.json").write_text(
        json.dumps(
            {
                "seconds": round(time.monotonic() - arm.started, 3),
                "task_count": len(arm.submission),
                "output_count": len(pairs),
            }
        )
    )
    print("done in", round(time.monotonic() - arm.started), "s")


if __name__ == "__main__":
    main()
