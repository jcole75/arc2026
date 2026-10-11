#!/usr/bin/env python3
"""Codex ChatGPT teacher: efficient prompt, tool-free turns, training-only repair.

This process never opens host solutions or student traces. Grading is a later command.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import (EFFICIENT, ROOT, digest, file_hash, grid_ok, load_panel, now, parse_reply,
                    verify_predictions, verify_training, write_json)

DISABLED = ("shell_tool", "browser_use", "browser_use_external", "in_app_browser", "image_generation",
            "apps", "skill_search", "sleep_tool", "code_mode_host", "computer_use")
CONTRACT = '''Return exactly one JSON object with these fields:
"explanation": a standalone natural-language rule, including object/color roles, selection, geometry,
and output construction. It must be understandable from the supplied examples alone.
"program": Python source defining deterministic transform(grid) -> list[list[int]]. Implement the
general rule, do not hardcode entire grids, task IDs, test indices, or example-specific branches.
Do not mutate the input. Use only the Python standard library (collections, math, itertools,
functools, copy, heapq, bisect, fractions, statistics, re, operator); no file/network access.
"predicted_grid": your predicted output grid for the visible test input, as a JSON array of arrays.
State the rule directly: no references to prior attempts, feedback, a teacher/student, or this conversation.
The program must reproduce every supplied training pair. Escape newlines in the program JSON string.
'''


def first_prompt(task):
    template = (ROOT / "notebooks/lab_prompts/kaggle.txt").read_text()
    template = template.replace("Respond in the format of the training output examples", CONTRACT.strip())
    examples = "".join(f"--Example {i}-- \n\n INPUT: \n\n{json.dumps(p['input'])}\n\n"
                       f"OUTPUT: \n\n{json.dumps(p['output'])}\n\n" for i, p in enumerate(task["train"]))
    prompt = template.format(training_examples=examples, test_input=json.dumps(task["test"][0]["input"]))
    return prompt.replace("Your response:", EFFICIENT + "\n\nYour response:")


def repair_prompt(check, task):
    # Only demonstration outputs can be included in feedback.
    failures = [{"example": p["index"], "program_output": p["output"],
                 "supplied_output": task["train"][p["index"]]["output"],
                 "immutable": p["immutable"], "deterministic": p["deterministic"]}
                for p in check.get("pairs", []) if not p["passed"]]
    issues = {k: v for k, v in check.items() if k not in ("pairs", "passed")}
    return ("The training-only program check found these issues:\n" + json.dumps({"issues": issues, "pairs": failures})
            + "\nUse only the supplied demonstrations to repair the rule/program. Reconsider the rule if errors "
            "are widespread. Return the complete standalone explanation, program, and prediction for test input 0 "
            "again, as the same JSON object. The explanation must contain no discussion of these checks or changes.")


def agreement_repair_prompt(check):
    return ("The label-free host check found disagreement between your program and your predicted grids:\n"
            + json.dumps(check) + "\nNo test answer labels were used. Keep a rule that reproduces all supplied "
            "demonstrations, check its behavior on the visible inputs, and recompute your grids consistently "
            "with that program. Return the complete standalone explanation, program, and prediction for test "
            "input 0 again as the same JSON object. Do not mention these checks in the explanation.")


def parse_first(text):
    obj = parse_reply(text)
    if set(obj) != {"explanation", "program", "predicted_grid"} or not grid_ok(obj["predicted_grid"]):
        raise ValueError("First reply must have exactly explanation, program, predicted_grid and a valid grid")
    return obj


def cli_turn(prompt, thread, args, cwd, env, prefix):
    flags = ["-m", args.model, "-c", f"model_reasoning_effort={args.effort}", "--ignore-user-config",
             "--skip-git-repo-check", "--json"]
    for feature in DISABLED:
        flags += ["--disable", feature]
    command = (["codex", "exec", "resume"] + flags + [thread, "-"] if thread else
               ["codex", "exec"] + flags + ["--sandbox", "read-only", "-"])
    started = time.monotonic()
    result = {"thread": thread, "text": "", "usage": {}, "tools": [], "error": None,
              "prompt_sha256": digest(prompt), "command": shlex.join(command), "started_ct": now()}
    Path(str(prefix) + ".prompt.txt").write_text(prompt)
    try:
        process = subprocess.run(command, input=prompt, capture_output=True, text=True, cwd=cwd, env=env,
                                 timeout=args.timeout)
        Path(str(prefix) + ".events.jsonl").write_text(process.stdout)
        Path(str(prefix) + ".stderr.txt").write_text(process.stderr)
        messages, complete = [], False
        for line in process.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                result["thread"] = event.get("thread_id")
            elif kind == "item.completed":
                item = event.get("item") or {}
                if item.get("type") == "agent_message":
                    messages.append(item.get("text", ""))
                elif item.get("type") not in ("reasoning", "error"):
                    result["tools"].append(item.get("type"))
            elif kind == "turn.completed":
                result["usage"] = event.get("usage") or {}
                complete = True
            elif kind in ("turn.failed", "error"):
                result["error"] = json.dumps(event)[:1000]
        result["text"] = messages[-1] if messages else ""
        if process.returncode or not complete or not result["text"]:
            result["error"] = result["error"] or f"rc={process.returncode}, complete={complete}: {process.stderr[-400:]}"
        if result["tools"]:
            result["error"] = "Tool use violates teacher isolation: " + str(result["tools"])
    except subprocess.TimeoutExpired as exc:
        # Preserve partial events/usage evidence; interrupted turns are never counted as verified.
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        Path(str(prefix) + ".events.jsonl").write_text(stdout)
        result["error"] = "timeout; token usage unavailable for interrupted turn"
    result["seconds"] = round(time.monotonic() - started, 3)
    result["finished_ct"] = now()
    write_json(Path(str(prefix) + ".result.json"), result)
    return result


def run_task(tid, task, args, out, env, stop):
    target_file = out / "candidates" / f"{tid}.json"
    if target_file.exists():
        saved = json.loads(target_file.read_text())
        if saved["challenge_sha256"] != digest(task):
            raise ValueError("Existing candidate challenge hash mismatch")
        return
    if stop.is_set():
        return
    cwd = out / "cwd" / tid
    cwd.mkdir(parents=True, exist_ok=True)
    turns, obj, check, predictions, error, thread = [], None, None, [], None, None
    attempts, prediction_check, retry_kind = [], None, "training_repair"
    prompt = first_prompt(task)
    for repair in range(args.max_repairs + 1):
        turn = cli_turn(prompt, thread, args, cwd, env, out / "turns" / f"{tid}.first.r{repair}")
        turn["kind"] = "first" if repair == 0 else retry_kind
        turns.append(turn)
        thread = turn["thread"]
        if turn["error"]:
            error = turn["error"]
            if any(s in error.lower() for s in ("refresh token", "401", "usage limit", "quota")):
                stop.set()
            break
        try:
            obj = parse_first(turn["text"])
            check = verify_training(obj, task)
        except (ValueError, KeyError, TypeError) as exc:
            obj = None
            check = {"passed": False, "format_error": str(exc), "pairs": []}
        predictions, prediction_check = [], None
        if obj is not None and check["passed"]:
            predictions.append(obj["predicted_grid"])
            for index, pair in enumerate(task["test"][1:], 1):
                chain_prompt = ("Now apply the same transformation to this new test input. Reuse the established rule.\n\n"
                                "--Test Input--\n" + json.dumps(pair["input"]) + "\n--End of Test Input--\n\n"
                                'Return exactly {"predicted_grid": <JSON array of arrays>}.\n\nYour response:')
                turn = cli_turn(chain_prompt, thread, args, cwd, env, out / "turns" / f"{tid}.chain.r{repair}.{index}")
                turn["kind"] = "chain"
                turn["test_index"] = index
                turns.append(turn)
                if turn["error"]:
                    error = turn["error"]
                    if any(s in error.lower() for s in ("refresh token", "401", "usage limit", "quota")):
                        stop.set()
                    break
                try:
                    reply = parse_reply(turn["text"])
                    if set(reply) != {"predicted_grid"} or not grid_ok(reply["predicted_grid"]):
                        raise ValueError("Invalid chain grid")
                    predictions.append(reply["predicted_grid"])
                except (ValueError, KeyError, TypeError):
                    predictions.append(None)
                    break
            if error is None:
                prediction_check = verify_predictions({**obj, "predicted_test_outputs": predictions}, task)
        attempts.append({"attempt": repair, "training_check": check,
                         "label_free_prediction_check": prediction_check})
        if (error is not None or (check["passed"] and prediction_check and prediction_check["passed"])
                or repair == args.max_repairs or thread is None):
            break
        retry_kind = "training_repair" if not check["passed"] else "prediction_agreement_repair"
        prompt = repair_prompt(check, task) if not check["passed"] else agreement_repair_prompt(prediction_check)
    target = {"schema": "arc2-c5-candidate-v1", "task_id": tid, "split": "training",
              "challenge_sha256": digest(task), "explanation": (obj or {}).get("explanation", ""),
              "program": (obj or {}).get("program", ""), "predicted_test_outputs": predictions,
              "training_only_check": check, "label_free_prediction_check": prediction_check,
              "generation_checks": attempts, "generation_error": error, "model": args.model,
              "effort": args.effort, "turns": turns, "created_ct": now()}
    write_json(target_file, target)
    print(json.dumps({"task": tid, "train_pass": bool(check and check["passed"]), "turns": len(turns),
                      "program_grid_agree": bool(prediction_check and prediction_check["passed"]),
                      "output_tokens_thread_cumulative": turns[-1]["usage"].get("output_tokens", 0) if turns else 0,
                      "error": error}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-repairs", type=int, choices=(0, 1, 2), default=1)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--auth", default=str(Path.home() / ".codex/auth.json"))
    ap.add_argument("--reuse-from", help="Reuse hash-sealed, ungraded candidates for identical task/prompt premises")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if any((out / name).exists() for name in ("summary.json", "HOST_GRADING_STARTED.json")):
        raise SystemExit("Host grading already occurred; do not generate after label exposure")
    panel = load_panel(out)
    auth = Path(args.auth).resolve()
    if json.loads(auth.read_text()).get("auth_mode") != "chatgpt":
        raise SystemExit("C5 permits ChatGPT login only, no paid API authentication")
    home = out / "codex_home"
    home.mkdir(exist_ok=True)
    link = home / "auth.json"
    if not link.exists():
        link.symlink_to(auth)
    env = dict(os.environ)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "AZURE_OPENAI_API_KEY"):
        env.pop(name, None)
    env["CODEX_HOME"] = str(home)
    for directory in ("candidates", "turns", "cwd"):
        (out / directory).mkdir(exist_ok=True)
    reuse = {}
    if args.reuse_from:
        source = Path(args.reuse_from).resolve()
        if any((source / name).exists() for name in ("summary.json", "HOST_GRADING_STARTED.json")):
            raise SystemExit("Cannot reuse candidates after host label grading")
        receipt = json.loads((source / "GENERATION_COMPLETE.json").read_text())
        if not receipt["complete"]:
            raise SystemExit("Reuse source must be complete and hash-sealed")
        for tid in panel["task_ids"]:
            candidate = source / "candidates" / f"{tid}.json"
            if not candidate.exists():
                continue
            if file_hash(candidate) != receipt["candidate_file_sha256"].get(tid):
                raise SystemExit("Reuse candidate hash mismatch: " + tid)
            record = json.loads(candidate.read_text())
            if (record["challenge_sha256"] != digest(panel["tasks"][tid]) or record["model"] != args.model
                    or record["effort"] != args.effort or record["turns"][0]["prompt_sha256"] != digest(first_prompt(panel["tasks"][tid]))):
                raise SystemExit("Reuse candidate premises/settings mismatch: " + tid)
            shutil.copyfile(candidate, out / "candidates" / candidate.name)
            for artifact in (source / "turns").glob(tid + ".*"):
                shutil.copyfile(artifact, out / "turns" / artifact.name)
            reuse[tid] = file_hash(candidate)
    settings = {"model": args.model, "effort": args.effort, "max_training_repairs": args.max_repairs,
                "max_retries_per_task": args.max_repairs,
                "retry_checks": ["demonstrations", "label-free program/prediction agreement"],
                "gold_test_feedback": False,
                "concurrency": args.concurrency, "timeout_seconds": args.timeout, "disabled_tools": DISABLED,
                "authentication": "ChatGPT OAuth; API-key variables removed; user config ignored",
                "cli_usage_semantics": "thread cumulative; host grading calculates per-turn differences",
                "codex_version": subprocess.run(["codex", "--version"], env=env, capture_output=True,
                                                text=True, check=True).stdout.strip(),
                "script_sha256": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
                "prompt_variant": "efficient; standalone explanation + transform + grid; chain; no second guess",
                "started_ct": now(), "task_ids_sha256": panel["task_ids_sha256"]}
    settings["reused_ungraded_candidates"] = {"source": str(Path(args.reuse_from).resolve()), "sha256": reuse} if args.reuse_from else {}
    settings_file = out / "generation_settings.json"
    if settings_file.exists():
        previous = json.loads(settings_file.read_text())
        for key in ("model", "effort", "max_training_repairs", "script_sha256", "task_ids_sha256"):
            if previous[key] != settings[key]:
                raise SystemExit("Resume settings changed: " + key)
        settings = previous
    else:
        write_json(settings_file, settings)
    stop = threading.Event()
    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(lambda tid: run_task(tid, panel["tasks"][tid], args, out, env, stop), panel["task_ids"]))
    candidates = [p for p in (out / "candidates").glob("*.json")]
    receipt = {"finished_ct": now(), "expected_tasks": len(panel["task_ids"]), "saved_tasks": len(candidates),
               "complete": len(candidates) == len(panel["task_ids"]), "auth_or_usage_stop": stop.is_set(),
               "candidate_file_sha256": {p.stem: file_hash(p) for p in sorted(candidates)}}
    write_json(out / "GENERATION_COMPLETE.json", receipt)
    print(json.dumps(receipt), flush=True)
    if not receipt["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
