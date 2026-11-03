#!/usr/bin/env python3
"""Build direct_arm_vr.py: the entry client (Son's r64 direct_arm with the finish/ensemble scheduler, extracted from
arc2026-fnx-k256base-ovl-20261102) plus verified program synthesis with same-conversation repair and a consensus stop
(Jack 2-Nov, after the 70.14 LB write-up: verify + repair + spend the clock on unsolved outputs).

  --program               every prompt asks for transform(grid) in a ```python block before the final grid. The program is
                          run (sandboxed subprocess, 10 s) on the task's training pairs; if it reproduces all of them its
                          test output becomes the answer and the output counts as verified.
  --program-repair-rounds the follow-up turn of an attempt whose program fails some pairs: up to N same-conversation
                          turns showing the failing pairs (expected vs produced), stopping at the first verified program.
                          Verified attempts get no follow-up; replies with no program get the usual second guess.
  --program-stop          the tail stops giving attempts to verified outputs, so passes go to the unsolved ones; a
                          verified grid takes slot 1 in the vote.
Usage: make_client.py  (reads direct_arm_entry.py and ../fnx_acc/_job_h2h/direct_arm.py's program helpers)"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "direct_arm_entry.py").read_text()
farm = (HERE.parent / "fnx_acc/_job_h2h/direct_arm.py").read_text().splitlines(keepends=True)
helpers = "".join(farm[283:356])  # PROGRAM_RE .. program_feedback (farm lines 284-356)
assert helpers.startswith("PROGRAM_RE") and "def program_feedback" in helpers and "def apply_program" not in helpers


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:80], src.count(old))
    src = src.replace(old, new)


PROGRAM_REQUEST = '''

PROGRAM_REQUEST = ("Also write a Python 3 function transform(grid) (grid is a list of lists of ints; standard library only) "
                   "in one ```python code block that implements the rule exactly. It will be run on every training input "
                   "and must reproduce every training output. Then give the output grid for the test input as the last "
                   "thing in your response.")

'''

# 1. helpers after the follow-up prompt
sub('# --tail-resume with --tail-force-tokens: closes', PROGRAM_REQUEST + helpers + '\n\n# --tail-resume with --tail-force-tokens: closes')

# 2. flags
sub('    ap.add_argument("--second-guess-max-tokens", type=int, default=16384)\n',
    '    ap.add_argument("--second-guess-max-tokens", type=int, default=16384)\n'
    '    ap.add_argument("--program", action=argparse.BooleanOptionalAction, default=True,\n'
    '                    help="ask for transform(grid); a program that reproduces every training pair gives the answer")\n'
    '    ap.add_argument("--program-timeout", type=float, default=10.0)\n'
    '    ap.add_argument("--program-repair-rounds", type=int, default=2,\n'
    '                    help="same-conversation repair turns (failing pairs shown) replacing the follow-up of an attempt "\n'
    '                         "whose program fails some training pairs")\n'
    '    ap.add_argument("--program-repair-tokens", type=int, default=24576)\n'
    '    ap.add_argument("--program-stop", action=argparse.BooleanOptionalAction, default=True,\n'
    '                    help="no further tail attempts for verified outputs; a verified grid takes slot 1")\n')

# 3. the program request rides on every prompt
sub('    EXTRA_INSTRUCTION = (args.extra_instruction + "\\n\\n" + TWO_ANSWERS).strip() if args.two_answers else args.extra_instruction\n',
    '    EXTRA_INSTRUCTION = (args.extra_instruction + "\\n\\n" + TWO_ANSWERS).strip() if args.two_answers else args.extra_instruction\n'
    '    if args.program:\n'
    '        EXTRA_INSTRUCTION = (EXTRA_INSTRUCTION + "\\n\\n" + PROGRAM_REQUEST).strip()\n')

# 4. verification + repair helpers inside main (before try2_messages)
sub('    def try2_messages(history, hist_tokens, followup, cap):\n',
    '''    verified = {}  # (t, j) -> grid of a program that reproduced every training pair (model frame = original here)
    program_ok = args.program and frame.augment == "none" and frame.color_seed is None

    def check_program(t, j, content, grid, rec):
        """(answer grid, program info): the reply's transform(grid) run on the task's training pairs; a program that
        reproduces all of them gives the answer (its test output) and marks the output verified."""
        if not program_ok or isinstance(j, tuple):
            return grid, None
        info, pg = run_program(content, ch[t], ch[t]["test"][j]["input"], args.program_timeout)
        rec["program"] = {k: v for k, v in info.items() if k != "_got"}
        if info.get("found") and info.get("train_n") and info.get("train_pass") == info.get("train_n") and pg:
            rec["verified"] = True
            if grid is not None and grid != pg:
                rec["program"]["model_grid_differs"] = True
            with lock:
                verified.setdefault((t, j), pg)
            return pg, info
        if grid is None and pg is not None:
            return pg, info
        return grid, info

    def program_repair(t, j, history, info, hist_tokens, seed, base):
        """Up to --program-repair-rounds same-conversation turns showing the failing training pairs; stops at the first
        verified program. Returns (records, last parsed grid)."""
        recs, grid = [], None
        for r in range(args.program_repair_rounds):
            followup = program_feedback(ch[t], info)
            msgs, max_tokens, slim = try2_messages(history, hist_tokens, followup,
                                                   min(args.program_repair_tokens, tail_budget()))
            if max_tokens < 2048:
                break
            msgs = msgs + [{"role": "user", "content": followup}]
            body = {"model": args.model, "messages": msgs, "max_tokens": max_tokens,
                    "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                    "seed": seed + r, **SAMPLING}
            rec = {**base, "program_repair": r + 1, "max_tokens": max_tokens, "seed": body["seed"],
                   **({"slim_history": True} if slim else {})}
            started, g = time.time(), None
            try:
                resp = post(body); c = resp["choices"][0]
                content = c["message"].get("content") or ""
                reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
                g = parse_grid(content)
                rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=g is not None,
                           reasoning_chars=len(reasoning))
                g, info2 = check_program(t, j, content, g, rec)
                u = resp.get("usage") or {}
                hist_tokens = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
                history = msgs + [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
                info = info2 or {"found": False}
            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300])
            rec["seconds"] = round(time.time() - started, 1)
            frame.record(rec, g)
            recs.append(rec)
            if g is not None:
                grid = g
            if rec.get("verified") or "error" in rec or rec.get("finish") != "stop":
                break
        return recs, grid

    def followup(t, j, a, history, first, hist_tokens, rec, pinfo):
        """An attempt's try 2: none when its program is verified, repair turns when its program fails some training
        pairs, else the usual second guess."""
        if rec.get("verified") and args.program_stop:
            if args.resume:
                with lock:
                    completed[f"{t}:{j}"]["second_done"] = True
                    publish()
            return
        if program_ok and args.program_repair_rounds and pinfo and pinfo.get("found"):
            recs, g = program_repair(t, j, history, pinfo, hist_tokens, args.seed_base + a + 700,
                                     {"task": t, "test_index": j, "attempt": a + 2, "second_guess": True,
                                      **frame.metadata()})
            with lock:
                key = f"attempt_{a + 2}"
                fg = frame.inverse(g) if g is not None else None
                if fg is not None and g != first and sub[t][j].get(key) in (None, [[0]]):
                    sub[t][j][key] = fg
                if args.resume:
                    completed[f"{t}:{j}"]["second_done"] = True
                publish()
                with open(out / "records.jsonl", "a") as fh:
                    for r in recs:
                        fh.write(json.dumps(r) + "\\n")
                for r in recs:
                    print(json.dumps(r), flush=True)
            return
        second_guess(t, j, a, history, first, hist_tokens)

    def try2_messages(history, hist_tokens, followup, cap):
''')

# 5. chained inputs also ask for the program
sub('''                            + ("Again give 'Answer 1:' and 'Answer 2:' grids (two different hypotheses).\\n\\n" if args.two_answers else "")
                            + "Your response:")''',
    '''                            + ("Again give 'Answer 1:' and 'Answer 2:' grids (two different hypotheses).\\n\\n" if args.two_answers else "")
                            + (PROGRAM_REQUEST + "\\n\\n" if program_ok else "")
                            + "Your response:")''')

# 6. run_chain: verify, then the dispatching follow-up
sub('''                grid = parse_grid(answer_part) or parse_grid(content)
                grid2 = None
''', '''                grid = parse_grid(answer_part) or parse_grid(content)
                grid2 = None
                grid, pinfo = check_program(t, j, content, grid, rec)
''')
sub('''            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300]); messages = []
''', '''            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300]); messages = []; pinfo = None
''')
sub('''            if args.second_guess and messages:  # history is kept only for a stopped turn with a grid
                second_guess(t, j, a, messages, grid, hist_tokens)
''', '''            if args.second_guess and messages:  # history is kept only for a stopped turn with a grid
                followup(t, j, a, messages, grid, hist_tokens, rec, pinfo)
''')

# 7. run (one output per request): verify, then the dispatching follow-up
sub('''            else:
                grid = parse_grid(content)
                if args.two_answers:
                    grid, grid2 = parse_two(content)
                    rec["two_answers"] = grid2 is not None
                parsed = grid is not None
''', '''            else:
                grid = parse_grid(content)
                if args.two_answers:
                    grid, grid2 = parse_two(content)
                    rec["two_answers"] = grid2 is not None
                grid, pinfo = check_program(t, j, content, grid, rec)
                parsed = grid is not None
''')
sub('''        started = time.time(); grid2 = None
        rec = {"task": t, "test_index": list(j) if isinstance(j, tuple) else j, "attempt": a + 1, "max_tokens": max_tokens,''',
    '''        started = time.time(); grid2 = None; pinfo = None
        rec = {"task": t, "test_index": list(j) if isinstance(j, tuple) else j, "attempt": a + 1, "max_tokens": max_tokens,''')
sub('''            second_guess(t, j, a, history, grid, (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0))
''', '''            followup(t, j, a, history, grid, (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0), rec, pinfo)
''')

# 8. journal: verified outputs (resume-safe) and the last parsed follow-up grid
sub('''            k = (r.get("task"), r.get("test_index"))
            d = info.setdefault(k, {})
            if r.get("second_guess"):
                d["followup"] = r.get("grid")''', '''            k = (r.get("task"), r.get("test_index"))
            d = info.setdefault(k, {})
            if r.get("second_guess"):
                if r.get("grid") is not None or "followup" not in d:  # repair rounds: keep the last parsed grid
                    d["followup"] = r.get("grid")''')
sub('''            if r.get("tail") or isinstance(r.get("test_index"), list):
                continue
            k = (r.get("task"), r.get("test_index"))''', '''            if r.get("verified") and r.get("grid") is not None and not isinstance(r.get("test_index"), list):
                verified.setdefault((r.get("task"), r.get("test_index")), r["grid"])
            if r.get("tail") or isinstance(r.get("test_index"), list):
                continue
            k = (r.get("task"), r.get("test_index"))''')

# 9. vote: a verified grid takes slot 1
sub('''        if args.vote_slots:
            ranked = vote_ranked(*attempt_answers(k, info))
''', '''        if args.vote_slots:
            ranked = vote_ranked(*attempt_answers(k, info))
            if args.program_stop and k in verified:
                ranked = [verified[k]] + [g for g in ranked if g != verified[k]]
''')

# 10. tail: verify fresh reruns; their follow-up is skipped / repaired like the first pass's
sub('''                grid = parse_grid(content)
                rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=grid is not None,
                           reasoning_chars=len(reasoning))
                grid, content, reasoning = repair_eos(rec, body["messages"], reasoning, content, grid, body["seed"])
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:300])
        finally:
            if long_held:''', '''                grid = parse_grid(content)
                rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=grid is not None,
                           reasoning_chars=len(reasoning))
                grid, content, reasoning = repair_eos(rec, body["messages"], reasoning, content, grid, body["seed"])
                grid, pinfo = check_program(t, j, content, grid, rec)
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:300])
        finally:
            if long_held:''')
sub('''        started, grid = time.time(), None
        with lock:
            saved = capped.pop((t, j), None) if which == 1''', '''        started, grid, pinfo = time.time(), None, None
        with lock:
            saved = capped.pop((t, j), None) if which == 1''')
sub('''            finish_record(t, j, rec, saved is not None, final_grid if grid is not None else None, history)
            return''', '''            finish_record(t, j, rec, saved is not None, final_grid if grid is not None else None, history, pinfo)
            return''')
sub('''    def finish_record(t, j, rec, resumed, answer, history):''',
    '''    def finish_record(t, j, rec, resumed, answer, history, pinfo=None):''')
sub('''            need = history is not None and args.second_guess and (top is None or top == s1) \\
                and (not args.followup_on_agree or agreed(k, first_info()))
        if need:
            a_n = rec["tail_attempt"]
            u = rec.get("usage") or {}
            res = tail_followup(''', '''            need = history is not None and args.second_guess and (top is None or top == s1) \\
                and (not args.followup_on_agree or agreed(k, first_info())) \\
                and not (rec.get("verified") and args.program_stop)
        if need and program_ok and args.program_repair_rounds and pinfo and pinfo.get("found"):
            a_n = rec["tail_attempt"]
            u = rec.get("usage") or {}
            recs, g2 = program_repair(t, j, history, pinfo, (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0),
                                      args.seed_base + 1000 * a_n + 700,
                                      {"task": t, "test_index": j, "attempt": 2, "tail": True, "tail_attempt": a_n,
                                       "tail_followup": True, "second_guess": True, **frame.metadata()})
            if recs:
                fg2 = frame.inverse(g2) if g2 is not None else None
                with lock:
                    if a_n == 1:
                        resumed_a1_try2[k] = fg2
                    else:
                        tail_hist[k][a_n - 2][1] = fg2
                    with open(out / "records.jsonl", "a") as fh:
                        for r in recs[:-1]:
                            fh.write(json.dumps(r) + "\\n")
                    book(recs[-1])
            return
        if need:
            a_n = rec["tail_attempt"]
            u = rec.get("usage") or {}
            res = tail_followup(''')

# 11. consensus stop: verified outputs get no further attempts
sub('''            def useful(k, disagree=args.extra_on_disagree):
                slot = sub[k[0]][k[1]]
                top = gate_top.get(k)
                if blank(slot["attempt_1"]) or (top is not None and top != slot["attempt_1"]):
                    return False
''', '''            def useful(k, disagree=args.extra_on_disagree):
                slot = sub[k[0]][k[1]]
                top = gate_top.get(k)
                if blank(slot["attempt_1"]) or (top is not None and top != slot["attempt_1"]):
                    return False
                if args.program_stop and k in verified:  # verified: the clock goes to unsolved outputs
                    return False
''')

sub('import argparse, gzip, hashlib\n', 'import argparse, gzip, hashlib\nimport sys\n')
src = src.replace('"""Direct-prompt ARC arm against an OpenAI-compatible server (ARC Prize baseline).',
                  '"""Direct-prompt ARC arm against an OpenAI-compatible server (ARC Prize baseline), with verified program\n'
                  'synthesis, same-conversation repair and a consensus stop (--program*, verify_repair/make_client.py).', 1)
(HERE / "direct_arm_vr.py").write_text(src)
print("wrote", HERE / "direct_arm_vr.py", len(src.splitlines()), "lines")
