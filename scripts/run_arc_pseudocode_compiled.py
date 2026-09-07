#!/usr/bin/env python3
"""Infer, training-verify, and execute compact pseudocode-derived ARC programs."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request

try:
    from run_arc_pseudocode import grid, visible_prompt, write
except ModuleNotFoundError:
    from scripts.run_arc_pseudocode import grid, visible_prompt, write


SYSTEM = "Solve the ARC task. Follow the requested output format exactly."
PROMPT = (
    "Figure out the transformation demonstrated by the training pairs and express it in "
    "pseudocode. Then implement that pseudocode as a complete deterministic Python function "
    "named transform(grid). The argument and return value are rectangular list[list[int]] grids; "
    "cells are integers 0-9 that name categorical colors, not quantities. Infer one general rule; "
    "do not hard-code training-example dimensions, coordinates, or special cases. "
    "Put the pseudocode in comments or a module docstring and return "
    "only the Python source.\n\n"
)
PSEUDOCODE_ONLY = (
    "Figure out the transformation demonstrated by the training pairs and express it as "
    "clear pseudocode. Return only the pseudocode."
)
COMPILE_PSEUDOCODE = (
    "Implement the supplied pseudocode as a complete deterministic Python function named "
    "transform(grid). The argument and return value are rectangular list[list[int]] grids; "
    "cells are integers 0-9 that name categorical colors, not quantities. Do not hard-code "
    "training-example dimensions, coordinates, or special cases. Return only the Python source.\n\nPSEUDOCODE:\n"
)
REPAIR = (
    "The program below was run on the training pairs. Repair the inferred transformation and "
    "implementation using the training feedback. The argument and return value of transform are "
    "rectangular list[list[int]] grids with categorical integer-color cells. The repair must generalize "
    "rather than hard-code training-example dimensions, coordinates, or special cases. Return only the complete revised Python source."
)
ALLOWED_IMPORTS = {"collections", "copy", "functools", "itertools", "math", "statistics"}
FORBIDDEN_CALLS = {"breakpoint", "compile", "eval", "exec", "globals", "help", "input", "locals", "open", "vars", "__import__"}


def strip_fence(text: str) -> str:
    value = text.strip()
    lines = value.splitlines()
    if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip() + "\n"
    return value + ("\n" if value else "")


def extract_python_source(text: str) -> str:
    """Accept a clean response or extract a complete fenced Python block."""
    value = text.strip()
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", value, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        candidates = [item.strip() + "\n" for item in matches]
        return max(candidates, key=lambda item: ("def transform" in item, len(item)))
    return strip_fence(value)


def validate_source(source: str) -> None:
    tree = ast.parse(source)
    transforms = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transform"]
    if len(transforms) != 1 or len(transforms[0].args.args) != 1:
        raise ValueError("source must define exactly one transform(grid)")
    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)):
            raise ValueError(f"forbidden syntax: {type(node).__name__}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name.split(".")[0] for alias in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            if any(name not in ALLOWED_IMPORTS for name in names):
                raise ValueError("import is outside the pure standard-library allowlist")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise ValueError(f"forbidden call: {node.func.id}")


HARNESS = r'''import copy, importlib.util, json
spec=importlib.util.spec_from_file_location("solver","/workspace/solver.py")
solver=importlib.util.module_from_spec(spec); spec.loader.exec_module(solver)
payload=json.load(open("/workspace/payload.json"))
def valid(x):
 return isinstance(x,list) and 1<=len(x)<=30 and all(isinstance(r,list) and len(r)==len(x[0]) and 1<=len(r)<=30 and all(type(c) is int and 0<=c<=9 for c in r) for r in x)
out=[]
for value in payload["inputs"]:
 original=copy.deepcopy(value); answer=solver.transform(copy.deepcopy(value))
 if value!=original: raise RuntimeError("transform mutated input")
 if not valid(answer): raise RuntimeError("transform returned an invalid grid")
 out.append(answer)
print(json.dumps(out,separators=(",",":")))
'''


def execute_sandboxed(source: str, inputs: list[list[list[int]]], *, timeout: float = 4.0) -> list:
    validate_source(source)
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bubblewrap is required")
    with tempfile.TemporaryDirectory(prefix="arc-pseudocode-program-") as folder:
        root = Path(folder)
        (root / "solver.py").write_text(source)
        (root / "harness.py").write_text(HARNESS)
        (root / "payload.json").write_text(json.dumps({"inputs": inputs}))
        command = [bwrap, "--die-with-parent", "--new-session", "--unshare-net", "--unshare-pid",
            "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink",
            "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--ro-bind", str(root), "/workspace", "--chdir", "/workspace", "/usr/bin/python3", "harness.py"]
        def limits():
            resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, preexec_fn=limits)
        if done.returncode:
            raise RuntimeError((done.stderr or done.stdout).strip()[-2000:])
        result = json.loads(done.stdout)
        if len(result) != len(inputs) or not all(grid(value) for value in result):
            raise ValueError("sandbox returned invalid outputs")
        return result


def compare_training(task: dict, outputs: list | None, error: str | None = None) -> dict:
    pairs = []
    for index, pair in enumerate(task["train"]):
        actual = outputs[index] if outputs and index < len(outputs) else None
        expected = pair["output"]
        if not grid(actual) or len(actual) != len(expected) or len(actual[0]) != len(expected[0]):
            pairs.append({"index": index, "exact": False, "cell_score": 0.0,
                          "expected_shape": [len(expected), len(expected[0])],
                          "actual_shape": [len(actual), len(actual[0])] if grid(actual) else None})
            continue
        misses = [(r, c, actual[r][c], expected[r][c]) for r in range(len(expected))
                  for c in range(len(expected[0])) if actual[r][c] != expected[r][c]]
        cells = sum(map(len, expected))
        pairs.append({"index": index, "exact": not misses, "cell_score": (cells-len(misses))/cells,
                      "expected_shape": [len(expected), len(expected[0])],
                      "actual_shape": [len(actual), len(actual[0])], "first_differences": misses[:12]})
    return {"exact": bool(pairs) and all(row["exact"] for row in pairs), "pairs": pairs,
            "mean_cell_score": sum(row["cell_score"] for row in pairs)/len(pairs), "execution_error": error}


def feedback_text(result: dict) -> str:
    lines = [f"Mean training cell score: {result['mean_cell_score']:.6f}"]
    if result.get("execution_error"):
        lines.append("Execution error: " + result["execution_error"][-1200:])
    for row in result["pairs"]:
        lines.append(json.dumps(row, separators=(",", ":")))
    return "\n".join(lines)


def solve(tid: str, task: dict, args, global_deadline: float) -> list[dict]:
    started = time.time(); deadline = min(global_deadline, started + args.task_budget)
    scratch = args.root / "pilot/scratch" / ("scratch_" + tid); scratch.mkdir(parents=True)
    visible = visible_prompt(task); stages = []; failures = []; warnings = []; stage_lock = threading.Lock()

    def call(name: str, prompt: str, thinking: int, answer: int, seed_offset: int) -> str:
        remaining = deadline - time.time()
        if remaining < 5: raise TimeoutError("task or global budget exhausted")
        request = {"model":"qwen38-nvfp4", "messages":[{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
            "stream":False, "max_tokens":thinking+answer, "thinking_token_budget":thinking, "temperature":0.7,
            "top_p":0.95, "top_k":20, "chat_template_kwargs":{"enable_thinking":True}, "include_reasoning":True,
            "seed":20260906 + args.replicate + seed_offset}
        folder=scratch/name; write(folder/"request.json",request); begin=time.time()
        req=urllib.request.Request(args.base_url.rstrip("/")+"/v1/chat/completions", data=json.dumps(request).encode(), headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=remaining) as stream: response=json.load(stream)
        write(folder/"response.json",response); choice=response["choices"][0]; message=choice.get("message") or {}; usage=response.get("usage") or {}
        item={"stage":name,"seconds":time.time()-begin,"content":message.get("content") or "",
              "reasoning_content":message.get("reasoning_content") or message.get("reasoning") or "",
              "model_result":{"usage":{"steps":1,"input_tokens":usage.get("prompt_tokens",0),"output_tokens":usage.get("completion_tokens",0)}},
              "api_usage":usage,"finish_reason":choice.get("finish_reason")}
        with stage_lock: stages.append(item); write(scratch/"stages.json",sorted(stages,key=lambda x:x["stage"]))
        if choice.get("finish_reason")=="length": raise ValueError("model response truncated")
        return strip_fence(item["content"])

    candidates=[]; chosen=None; training=None; predictions=None; pseudocode=None
    try:
        if args.separate_pseudocode_pass:
            pseudocode=call("01_pseudocode",visible+"\n\n"+PSEUDOCODE_ONLY,
                            args.pseudocode_thinking_tokens,args.pseudocode_answer_tokens,0)
            initial_prompt=visible+"\n\n"+COMPILE_PSEUDOCODE+pseudocode
            source=extract_python_source(call("02_program",initial_prompt,args.initial_thinking_tokens,args.answer_tokens,20))
        else:
            pseudocode=None; initial_prompt=visible+"\n\n"+PROMPT
            source=extract_python_source(call("01_program",initial_prompt,args.initial_thinking_tokens,args.answer_tokens,0))
        candidates.append({"source":source,"pseudocode":pseudocode});
        try: outputs=execute_sandboxed(source,[pair["input"] for pair in task["train"]]); err=None
        except Exception as exc: outputs=None; err=f"{type(exc).__name__}: {exc}"
        first=compare_training(task,outputs,err); candidates[-1]["training"]=first
        chosen=source; training=first
        for repair_index in range(args.max_repairs):
            if training["exact"]:
                break
            repair_prompt=(visible+"\n\n"+REPAIR+"\n\nPROGRAM:\n"+chosen+"\n\nTRAINING FEEDBACK:\n"+feedback_text(training))
            stage_number=(3 if args.separate_pseudocode_pass else 2) + repair_index
            thinking=(args.repair_thinking_tokens if repair_index == 0 else args.later_repair_thinking_tokens)
            answer=(args.answer_tokens if repair_index == 0 else args.later_repair_answer_tokens)
            try:
                revised=extract_python_source(call(f"{stage_number:02d}_repair_{repair_index+1}",
                             repair_prompt,thinking,answer,100 + repair_index * 20))
            except Exception as exc:
                warnings.append(f"repair {repair_index+1}: {type(exc).__name__}: {exc}")
                continue
            try: revised_outputs=execute_sandboxed(revised,[pair["input"] for pair in task["train"]]); revised_err=None
            except Exception as exc: revised_outputs=None; revised_err=f"{type(exc).__name__}: {exc}"
            revised_training=compare_training(task,revised_outputs,revised_err)
            candidates.append({"source":revised,"training":revised_training})
            if (revised_training["exact"],revised_training["mean_cell_score"]) >= (training["exact"],training["mean_cell_score"]):
                chosen,training=revised,revised_training
        if training["exact"]:
            predictions=execute_sandboxed(chosen,[case["input"] for case in task["test"]])
        else:
            failures.append("no program passed every training pair")
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
    write(scratch/"PROGRAM_COMMITTED.json",{"source":chosen,"training":training,"candidates":candidates,"committed_unix":time.time()})
    rows=[]
    for index in range(len(task["test"])):
        rows.append({"task_id":tid,"test_index":index,"attempt_1":predictions[index] if predictions else [],"attempt_2":[],
          "attempt_1_source":"training_verified_pseudocode_program" if predictions else "omitted","attempt_2_source":"omitted",
          "seconds":time.time()-started,"training_ok_final":bool(training and training["exact"]),
          "training_reconstruction_score":training["mean_cell_score"] if training else None,
          "training_reconstruction_exact_pairs":sum(x["exact"] for x in training["pairs"]) if training else 0,
          "training_reconstruction_pairs":len(task["train"]),"revision_applied":len(candidates)>1,
          "repair_attempts":sum("repair" in stage["stage"] for stage in stages),
          "audit":{"protocol_clean":True,"code_executed":True,"execution_sandbox":"bubblewrap_no_network",
                   "training_output_feedback_used":True,"query_labels_available":False},
          "prompt":visible+"\n\n"+(PSEUDOCODE_ONLY if args.separate_pseudocode_pass else PROMPT),
          "content":json.dumps({"pseudocode":pseudocode,"candidates":candidates,"warnings":warnings,"failures":failures}),
          "stages":sorted(stages,key=lambda x:x["stage"]),"parse_errors":failures})
    write(scratch/"solver_done.json",{"finished_unix":time.time(),"query_labels_available":False,"training_output_feedback_used":True})
    return rows


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges",type=Path,required=True); parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--base-url",default="http://127.0.0.1:8000"); parser.add_argument("--replicate",type=int,choices=(0,1),required=True)
    parser.add_argument("--task-budget",type=int,default=900); parser.add_argument("--global-budget",type=int,default=990)
    parser.add_argument("--initial-thinking-tokens",type=int,default=16384); parser.add_argument("--repair-thinking-tokens",type=int,default=12288)
    parser.add_argument("--answer-tokens",type=int,default=8192)
    parser.add_argument("--max-repairs",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--later-repair-thinking-tokens",type=int,default=8192)
    parser.add_argument("--later-repair-answer-tokens",type=int,default=16384)
    parser.add_argument("--separate-pseudocode-pass",action="store_true")
    parser.add_argument("--pseudocode-thinking-tokens",type=int,default=12288)
    parser.add_argument("--pseudocode-answer-tokens",type=int,default=8192); args=parser.parse_args()
    tasks=json.loads(args.challenges.read_text()); [visible_prompt(task) for task in tasks.values()]
    started=float((args.root/"GLOBAL_STARTED_UNIX").read_text()); deadline=started+args.global_budget
    method=("pseudocode_then_code_train_verify" if args.separate_pseudocode_pass
            else "pseudocode_compiled_train_verify") + f"_repairs_{args.max_repairs}"
    write(args.root/"EXECUTION_SETTINGS.json",{"concurrency":len(tasks),"method":method,
      "thinking_enabled":True,"query_labels_available":False,"training_output_feedback_used":True,
      "sandbox":"bubblewrap_unshare_net","answer_count":1,
      "separate_pseudocode_pass":args.separate_pseudocode_pass,"max_repairs":args.max_repairs})
    records=[]; submission={tid:[{"attempt_1":[],"attempt_2":[]} for _ in task["test"]] for tid,task in tasks.items()}; sequence=0
    def publish():
        nonlocal sequence; sequence+=1; write(args.root/"pilot/submission.json",submission); write(args.root/"pilot/records.json",{"records":records,"metadata":{"started_unix":started}})
        raw=(args.root/"pilot/submission.json").read_bytes(); prefix=args.root/"publication_observations"/f"checkpoint_{sequence:06d}"; prefix.parent.mkdir(exist_ok=True)
        prefix.with_suffix(".submission.json").write_bytes(raw); write(prefix.with_suffix(".receipt.json"),{"observed_unix":time.time(),"submission_sha256":hashlib.sha256(raw).hexdigest(),"record_count":len(records)})
    publish()
    def cells(item): return sum(len(row) for pair in item[1]["train"] for value in (pair["input"],pair["output"]) for row in value)
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures={pool.submit(solve,tid,task,args,deadline):tid for tid,task in sorted(tasks.items(),key=cells)}
        for future in as_completed(futures):
            rows=future.result(); records.extend(rows); submission[futures[future]]=[{"attempt_1":r["attempt_1"],"attempt_2":[]} for r in rows]; publish()
    failed=sorted({r["task_id"] for r in records if r["parse_errors"]}); write(args.root/"DELIVERY_HEALTH.json",{"failed_tasks":failed,"total_tasks":len(tasks),"healthy":len(failed)<2})
    (args.root/"GENERATION_FROZEN").write_text(datetime.now(timezone.utc).isoformat()+"\n")


if __name__ == "__main__": main()
