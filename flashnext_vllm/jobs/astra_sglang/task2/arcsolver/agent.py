"""Training-verified Python search, iterative repair, and independent restarts."""
from __future__ import annotations

import ast
import json
import re
import time

from .grids import prompt, valid_grid
from .sandbox import Sandbox
from .vision import image_part, message_chars
from .context import ContextBudget

SYSTEM = """You solve ARC-AGI visual reasoning puzzles. Infer a single simple rule explaining ALL input-output examples, then apply it to unseen inputs. Colors 0..9 are categorical; 0 is often background. Consider objects, geometry, counting, connectivity, symmetry, copying, movement and constraints. Do not special-case examples or memorize outputs.

Use Python to test ideas. The python tool is a persistent workspace with:
  train: list of {'input': np.array, 'output': np.array}
  test: list of np.array test inputs
  np, ndimage, Counter, defaultdict, deque, math, copy
  components(grid, background=0, diagonal=False, same_color=True): list of objects with color, size, bbox=(r0,c0,r1,c1) with exclusive ends, pixels=[(r,c)], and grid=cropped array.
Use zero-based coordinates. Print concise measurements; do not manually count or transcribe grid cells. Form a hypothesis, implement it, and submit early. Failed submissions report exact mismatches, so use that feedback to repair your rule.

The submit tool takes a COMPLETE standalone Python program defining transform(grid). Its input is a list of lists. Return a list of lists or numpy array. numpy, scipy.ndimage and the helpers above are available; imports from common standard-library math/collection modules are allowed. The submitted program runs in a fresh namespace without train/test or variables from python. Include all helper definitions it needs. Avoid long brute-force searches. Once every example matches and test predictions are valid, the program is accepted."""

TOOLS = [{"type": "function", "function": {
    "name": name, "description": desc,
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}
    for name,desc in [
        ("python", "Inspect examples or test a hypothesis. Exact arrays already exist as train[i]['input'], train[i]['output'], and test[i]. Use these variables directly; never retype grids from the prompt. The workspace persists. Use print for results."),
        ("submit", "Test a complete program defining transform(grid) on every example and generate test outputs. Returns exact failure feedback.")]]


def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    for block in reversed(blocks):
        if re.search(r"def\s+transform\s*\(", block):
            return block
    if re.search(r"^def\s+transform\s*\(", text, re.M):
        try:
            ast.parse(text)
            return text
        except SyntaxError:
            pass
    return None


def normalize_calls(calls, turn):
    """Malformed generated JSON must not poison the following API request."""
    normalized=[];bad=set()
    for i,call in enumerate(calls):
        ident=call.get('id') or f'call-{turn}-{i}'
        f=call.get('function',{})
        try:
            args=f.get('arguments',{})
            if isinstance(args,str):args=json.loads(args)
            if not isinstance(args,dict) or not isinstance(args.get('code'),str):raise ValueError()
        except (ValueError,TypeError):
            args={'code':''};bad.add(ident)
        normalized.append({'id':ident,'type':'function','function':{
            'name':f.get('name','submit'),'arguments':json.dumps(args)}})
    return normalized,bad


def trim(messages, max_chars=65000):
    # Preserve call/result groups and original examples. Hysteretic trimming avoids
    # changing cached prefixes on every single turn.
    if sum(message_chars(m) for m in messages) <= max_chars:
        return messages
    starts = [i for i,m in enumerate(messages) if i >= 2 and m["role"] == "assistant"]
    for cut in starts[1:-2]:
        recent = messages[cut:]
        if sum(message_chars(m) for m in messages[:2]+recent) < max_chars*0.72:
            return messages[:2] + [{"role":"user", "content":"Older exploration was removed. Python state persists. Continue with the best rule and submit."}] + recent
    return messages[:2] + messages[starts[-2]:] if len(starts)>2 else messages


def solve_program(task, client, seed, cfg, deadline, workdir):
    t0 = time.monotonic()
    rec = dict(seed=seed, status="active", tokens=0, prompt_tokens=0, candidates=[], transcript=[], turns=0)
    if cfg.get('api_image_fallback_used'):
        rec['api_image_fallback'] = True
    messages = [{"role":"system", "content":SYSTEM}, {"role":"user", "content":prompt(task,cfg.get('compact_grid',False))}]
    if cfg.get('vision'):
        messages[1]['content']=[{'type':'text','text':messages[1]['content']+
            '\nThe attached picture shows the same grids in ARC colors. Use it to see objects and relationships; use Python for exact coordinates and counts.'},image_part(task)]
    sandbox = Sandbox(task, workdir, timeout=cfg.get("python_timeout",12))
    cap = cfg.get("trajectory_tokens", 30000)
    turn_cap = cfg.get("turn_tokens", 10240)
    since_submit = 0
    cuts = 0
    previous_cut = False
    context = ContextBudget(cfg,TOOLS) if cfg.get('context_tokens') or cfg.get('tokenizer_json') else None
    try:
        if cfg.get('initial_program'):
            code=cfg['initial_program'];candidate,result=sandbox.verify(code)
            rec['candidates'].append(candidate)
            rec['transcript'].append({'warm_start':True,'tool':'submit','code':code,'output':result})
            instruction=(
                'A previous program reproduced every example, but its rule may still fail on new inputs. '
                'Independently re-derive the rule from the grids, then critically review the program. '
                'Check assumptions that the examples do not fully test: object sizes, counts, colors, '
                'orientation, borders, alignment, and ties. Use Python for exact measurements. '
                'Prefer a coherent rule explaining all examples over incidental coincidences. '
                'Submit a corrected complete program if needed; retain the original only if it is the best rule. '
                'The program is not defined in the Python workspace.\n\n'
                if cfg.get('review_verified') else
                'A previous attempt produced the candidate below. It matched most examples, but has not solved the task. '
                'Re-evaluate its rule using every example. Repair the specific failure and submit a complete program; '
                'replace the hypothesis if the evidence requires it. The program is not defined in the Python workspace.\n\n'
            )
            messages.append({'role':'user','content':instruction+
                '```python\n'+code+'\n```\n\nFresh verification feedback:\n'+result})
            since_submit=cfg.get('explore_turns',3)
        for turn in range(cfg.get("max_turns", 14)):
            rec["turns"] = turn+1
            if time.time() >= deadline-5:
                rec["status"] = "deadline"; break
            remaining = cap-rec["tokens"]
            if remaining < 1200:
                rec["status"] = "token_limit"; break
            force = "submit" if since_submit >= cfg.get('explore_turns',3) or remaining < turn_cap or turn == cfg.get("max_turns",14)-1 else None
            if force:
                messages.append({"role":"user", "content":"Submit your best complete transform program now. You can repair it from the example feedback."})
            try:
                messages = context.trim(messages) if context else trim(messages, cfg.get("context_chars",65000))
                r = client.chat(messages,
                                max_tokens=min(turn_cap,remaining), seed=seed+turn,
                                timeout=max(1,min(cfg.get('request_timeout',1200),deadline-time.time()-3)), tools=TOOLS, force=force,
                                effort="low" if cuts >= 2 else None,
                                thinking=not (cfg.get("commit_on_cut",True) and (previous_cut or remaining<turn_cap)))
            except Exception as e:
                # Public ARC numeric grids already contain every image cell.
                # For the API-only development comparison, a provider's image
                # inspection false positive can use this complete text input.
                if (cfg.get('api_image_fallback') and getattr(client, 'is_openrouter', False)
                        and 'DataInspectionFailed' in str(e) and cfg.get('vision')
                        and not rec.get('api_image_fallback')):
                    messages[1] = {'role': 'user', 'content': prompt(task, cfg.get('compact_grid', False))}
                    rec['api_image_fallback'] = True
                    continue
                rec["status"] = "model_error"; rec["error"] = str(e); break
            rec["tokens"] += r["usage"].get("completion_tokens",0)
            rec["prompt_tokens"] += r["usage"].get("prompt_tokens",0)
            rec["transcript"].append({"turn":turn, **r})
            calls = r["calls"]
            content = r["content"]
            previous_cut = r["finish"] == "length"
            implicit = False
            if not calls:
                code = extract_code(content)
                if code:
                    calls = [{"id": f"implicit-{turn}", "function":{"name":"submit", "arguments":json.dumps({"code":code})}}]
                    implicit = True
                else:
                    cuts += r["finish"] == "length"
                    # Retain a useful tail if a reasoning-only response was cut.
                    notes = content or r["reasoning"][-8000:]
                    history={"role":"assistant", "content":notes or "(No tool call produced.)"}
                    if cfg.get('keep_reasoning'):
                        history={'role':'assistant','content':content or '(No tool call produced.)',
                                 'reasoning_content':r['reasoning']}
                    messages += [history,
                                 {"role":"user", "content":"Act on your current hypothesis: call python to measure or submit a complete transform. Keep reasoning brief."}]
                    continue
            calls,malformed = normalize_calls(calls,turn)
            msg = {"role":"assistant", "content":content}
            if cfg.get('keep_reasoning'):
                msg['reasoning_content'] = r['reasoning']
            if not implicit:
                msg["tool_calls"] = calls
            messages.append(msg)
            accepted = False
            for call in calls:
                f = call["function"]
                try:
                    if call['id'] in malformed:raise ValueError()
                    args = f["arguments"] if isinstance(f["arguments"],dict) else json.loads(f["arguments"])
                    code = args["code"]
                except (ValueError,KeyError,TypeError):
                    code = ""; result = "Malformed arguments. Supply JSON with a code string."
                else:
                    if f["name"] == "python":
                        since_submit += 1
                        out = sandbox.run("python",code)
                        result = out.get("error","") + out.get("text","")
                        if since_submit >= cfg.get('explore_turns',3)-1:
                            result += "\nNow implement and submit your best rule; example mismatches are useful evidence."
                    elif f["name"] == "submit":
                        since_submit = 0
                        cand,result = sandbox.verify(code)
                        rec["candidates"].append(cand)
                        if cand["n_ok"] == len(task["train"]) and all(valid_grid(g) for g in cand["test"]):
                            accepted = True
                    else:
                        result = "Unknown tool; use python or submit."
                rec["transcript"].append({"tool":f["name"], "code":code, "output":result})
                messages.append({"role":"user", "content":result} if implicit else
                                {"role":"tool", "tool_call_id":call["id"], "content":result})
            if accepted:
                rec["status"] = "verified"; break
        else:
            rec["status"] = "turn_limit"
    finally:
        sandbox.close()
    rec["seconds"] = time.monotonic()-t0
    return rec


def parse_grids(text, n):
    decoder = json.JSONDecoder()
    for pos,ch in enumerate(text):
        if ch not in "[{": continue
        try:
            value,_ = decoder.raw_decode(text[pos:])
        except ValueError:
            continue
        if isinstance(value,dict):
            value = value.get("outputs", value.get("test_outputs", value.get("output")))
        if n == 1 and valid_grid(value): return [value]
        if isinstance(value,list) and len(value) == n and all(valid_grid(v) for v in value): return value
    return None


def solve_direct(task, client, seed, cfg, deadline, workdir):
    t0 = time.monotonic()
    messages = [{"role":"system", "content":"You are an expert at ARC-AGI visual reasoning. Infer the simplest transformation consistent with every example. Apply it to the test inputs. Reason carefully about objects, geometry and relationships."},
                {"role":"user", "content":prompt(task)+ '\n\nReturn the final answer as JSON: {"outputs": [output_grid_for_test_0, ...]}. Each grid is a 2D list of integers. Include one grid per test input in order.'}]
    rec = dict(seed=seed, status="active", tokens=0, prompt_tokens=0, candidates=[], transcript=[])
    try:
        r = client.chat(messages,max_tokens=cfg.get("trajectory_tokens",24000),seed=seed,
                        timeout=max(1,min(1800,deadline-time.time()-5)))
        rec["transcript"].append(r)
        rec["tokens"] += r["usage"].get("completion_tokens",0)
        rec["prompt_tokens"] += r["usage"].get("prompt_tokens",0)
        grids = parse_grids(r["content"],len(task["test"]))
        if grids is None and deadline-time.time() > 15:
            messages += [{"role":"assistant", "content":(r["content"] or r["reasoning"])[-12000:]},
                         {"role":"user", "content":"Commit to your best answer now. Return only the JSON outputs; no further explanation."}]
            r = client.chat(messages, max_tokens=6144, seed=seed+1,
                            timeout=max(1,min(300,deadline-time.time()-5)), thinking=False)
            rec["transcript"].append(r);rec["tokens"] += r["usage"].get("completion_tokens",0)
            grids = parse_grids(r["content"],len(task["test"]))
        rec["status"] = "answered" if grids else "parse_failure"
        if grids:
            rec["candidates"].append(dict(test=grids,n_ok=-1,cell_score=0.0,direct=True))
    except Exception as e:
        rec["status"] = "model_error"; rec["error"] = str(e)
    rec["seconds"] = time.monotonic()-t0
    return rec
