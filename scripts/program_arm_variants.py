"""C16 direct-first conversation branch; executable verification stays in program_arm."""

import gzip
import json
import time


try:
    from . import program_arm as arm
except ImportError:
    import program_arm as arm


def direct_messages(runner, task, index, history, hist_tokens):
    """Match direct_arm.run_chain, keeping only direct turns between test inputs."""
    args, direct = runner.args, arm.direct
    maximum = args.max_tokens
    if args.hard_deadline_seconds and args.stream_tokens_per_second > 0:
        remaining = runner.hard_stop - time.monotonic()
        maximum = min(maximum, int(remaining * 0.95 * args.stream_tokens_per_second))
        if maximum < args.min_useful_tokens:
            return [], 0
    user = (
        "Now apply the same transformation to this new test input.\n\n--Test Input--\n"
        + direct.fmt(task["test"][index]["input"])
        + "\n--End of Test Input--\n\nYour response:"
        if history
        else direct.build_prompt(runner.template, task, index)
    )
    messages = [*history, {"role": "user", "content": user}]
    if history:
        room = args.context_tokens - hist_tokens - len(user) // 2 - 2048
        if min(args.chain_max_tokens, room) < args.min_useful_tokens // 2:
            messages = [{"role": "user", "content": direct.build_prompt(runner.template, task, index)}]
        else:
            maximum = min(maximum, args.chain_max_tokens, room)
    return messages, maximum


def update_record(record, started):
    record.update(
        round_count=len(record["rounds"]),
        tokens_per_round=[(r.get("usage") or {}).get("completion_tokens") for r in record["rounds"]],
        usage={
            key: sum((r.get("usage") or {}).get(key, 0) or 0 for r in record["rounds"])
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        seconds=round(time.monotonic() - started, 3),
        verified=record.get("candidate_a") is not None,
    )
    a, d = record.get("candidate_a"), record.get("candidate_d")
    record["program_direct_agree"] = a == d if a is not None and d is not None else None
    record["agreement"] = record["program_direct_agree"]


def run_direct_then_program(runner, job):  # noqa: PLR0912, PLR0915
    args = runner.args
    task_id, indices = job
    task = runner.challenges[task_id]
    direct_history, direct_tokens = [], 0
    for chain_step, index in enumerate(indices):
        started = time.monotonic()
        messages, maximum = direct_messages(runner, task, index, direct_history, direct_tokens)
        record = {
            "task": task_id,
            "test_index": index,
            "attempt": 1,
            "chain_step": chain_step,
            "mode": "direct_then_program",
            "rounds": [],
            "candidate_d": None,
            "candidate_a": None,
            "candidate_c": None,
            "complete": False,
            "max_tokens": maximum,
            "direct_chain_history_only": True,
        }
        if not maximum or (args.deadline_seconds and started - runner.started >= args.deadline_seconds):
            record.update(complete=True, skipped="launch_deadline", stop_reason="launch_deadline")
            update_record(record, started)
            runner.persist(record)
            continue
        hist_tokens = direct_tokens if len(messages) > 1 else 0
        for round_index in range(2 + args.feedback_rounds):
            phase = ("direct", "program", "repair")[round_index]
            if phase != "direct":
                user = arm.PROGRAM_FOLLOWUP if phase == "program" else arm.feedback_prompt(record["verification"])
                maximum, skipped = runner.budget(
                    args.feedback_max_tokens,
                    hist_tokens,
                    user,
                    feedback=True,
                    sandbox_cases=len(task["train"]) + len(task["test"]),
                )
                if skipped:
                    record.update(complete=True, stop_reason=skipped)
                    update_record(record, started)
                    runner.persist(record)
                    break
                messages = [*messages, {"role": "user", "content": user}]
            body = {
                "model": args.model,
                "messages": messages,
                "max_tokens": maximum,
                "chat_template_kwargs": {"reasoning_effort": "xhigh"},
                "seed": args.seed_base + round_index * 500,
            }
            if args.temperature is not None:
                body["temperature"] = args.temperature
            if args.top_logprobs:
                body.update(logprobs=True, top_logprobs=args.top_logprobs)
            request_started = time.monotonic()
            round_rec = {
                "round": round_index + 1,
                "phase": phase,
                "max_tokens": maximum,
                "seed": body["seed"],
                "prompt_sha256": arm.sha256(json.dumps(messages, sort_keys=True)),
            }
            with runner.lock, (runner.out / "requests.jsonl").open("a") as fh:
                fh.write(
                    json.dumps(
                        {
                            "task": task_id,
                            "test_index": index,
                            **round_rec,
                            "launched_seconds": round(request_started - runner.started, 3),
                        }
                    )
                    + "\n"
                )
            try:
                response = runner.post(body)
                choice = response["choices"][0]
                content = choice["message"].get("content") or ""
                reasoning = choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or ""
                usage = response.get("usage") or {}
                round_rec.update(finish=choice.get("finish_reason"), usage=usage, reasoning_chars=len(reasoning))
                program = None
                if phase == "direct":
                    grid = arm.direct.parse_grid(content)
                    record.update(
                        candidate_d=grid,
                        direct_finish=choice.get("finish_reason"),
                        direct_usage=usage,
                        direct_max_tokens=maximum,
                        parsed=grid is not None,
                    )
                    round_rec.update(model_grid=grid, parsed=grid is not None)
                else:
                    parsed = arm.parse_response(content)
                    program = parsed["program"]
                    verification = arm.verify_program(
                        program,
                        task,
                        parsed["model_grid"],
                        index,
                        timeout=args.sandbox_timeout,
                        memory_mb=args.sandbox_memory_mb,
                        hard_stop=runner.hard_stop,
                    )
                    round_rec.update({k: v for k, v in parsed.items() if k != "program"})
                    round_rec.update(
                        verification=verification,
                        parsed=parsed["model_grid"] is not None,
                        program_chars=len(program or ""),
                    )
                    record.update(verification=verification, program_sha256=parsed["program_sha256"])
                    if phase == "repair":
                        record["candidate_c"] = parsed["model_grid"]
                    if verification["all_train_pass"]:
                        record["candidate_a"] = verification["test"][index]["produced"]
                        record["candidate_a_source"] = {
                            "chain_step": chain_step,
                            "test_index": index,
                            "round": round_index + 1,
                            "program_sha256": parsed["program_sha256"],
                        }
                        record.update(complete=True, stop_reason="all_train_pass")
                    elif phase == "repair" or args.feedback_rounds == 0:
                        record.update(complete=True, stop_reason="feedback_round_limit")
                if args.top_logprobs:
                    round_rec["conf"] = arm.direct.deepconf_summary(choice.get("logprobs"))
                    record["conf"] = round_rec["conf"]
                record.update(finish=choice.get("finish_reason"), reasoning_chars=len(reasoning))
                if args.save_traces:
                    trace = {
                        "task": task_id,
                        "test_index": index,
                        "attempt": 1,
                        "chain_step": chain_step,
                        "messages": messages,
                        "reasoning": reasoning,
                        "content": content,
                        "program": program,
                        **round_rec,
                    }
                    trace_path = runner.out / "traces" / f"{task_id}_{index}_a1_r{round_index + 1}.json.gz"
                    with gzip.open(trace_path, "wt") as fh:
                        json.dump(trace, fh)
                messages = [*messages, {"role": "assistant", "content": content, "reasoning_content": reasoning}]
                hist_tokens = (usage.get("prompt_tokens") or len(json.dumps(body["messages"])) // 2) + (
                    usage.get("completion_tokens") or (len(content) + len(reasoning)) // 2
                )
                if phase == "direct":
                    # Branch before program turns; direct_arm carries history only after a stopped parsed answer.
                    direct_history = (
                        messages
                        if (
                            args.chain_tests
                            and record["candidate_d"] is not None
                            and choice.get("finish_reason") == "stop"
                        )
                        else []
                    )
                    direct_tokens = (
                        (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
                        if direct_history
                        else 0
                    )
            except Exception as exc:
                round_rec["error"] = repr(exc)[:1000]
                record.update(error=round_rec["error"], complete=True, stop_reason="request_error")
                if phase == "direct":
                    direct_history, direct_tokens = [], 0
            round_rec["seconds"] = round(time.monotonic() - request_started, 3)
            record["rounds"].append(round_rec)
            update_record(record, started)
            runner.persist(record)
            if record["complete"]:
                break
