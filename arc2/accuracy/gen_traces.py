"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Record the 27B's own long thinking on ARC-AGI-2 practice puzzles, token for token, so lossy
    speed changes (4-bit weights, 4-bit KV cache) can be checked against it on Jethro. Each sample is
    one shipping-style attempt: the arc2-qwen38-w4-vote notebook's prompt (xhigh), its sampling, a
    thinking cap, the notebook's forced close when the cap is hit, then the answer. The tokens stream
    to disk as they arrive, so a run stopped early still leaves usable partial traces. A finished
    sample also records whether its answer was right, which makes the same files the baseline arm of
    the paired accuracy run. drift_probe.py scores these traces teacher-forced under each setting.
    Run on Jethro against serve_acc.sh (port 8013):
      python3 -I gen_traces.py RUN_DIR --tasks-file T [--think-cap 90000] [--samples 1] [--lanes 24]
SRP/DRY check: Pass - prompt, force-close text, answer cap and answer parsing are the notebook's own
    cells, exec'd unchanged as jethro_vote_run.py does; this file adds token-exact streaming and storage.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import threading
import time
import urllib.request
import zlib
from pathlib import Path

LOCK = threading.Lock()


def log(run: Path, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S', time.gmtime())}Z {msg}"
    with LOCK:
        print(line, flush=True)
        with open(run / "run.log", "a") as f:
            f.write(line + "\n")


def save(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def post(base: str, route: str, body: dict, timeout: float = 120):
    req = urllib.request.Request(base + route, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def tokenize(base: str, model: str, text: str, special: bool) -> list[int]:
    with post(base, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": special}) as r:
        return json.load(r)["tokens"]


def stream(base: str, model: str, ids: list[int], max_tokens: int, seed: int, on_tokens) -> tuple[str, str]:
    """One streamed raw completion from token ids. Calls on_tokens(new_ids, new_text) as chunks land and
    returns (text, finish_reason). Token ids come from return_token_ids (vLLM). Streamed logprobs are not
    asked for: with the MTP drafter on, Jethro's build lists only some of each chunk's tokens there."""
    body = {"model": model, "prompt": ids, "max_tokens": int(max_tokens), "temperature": 1.0, "top_p": 0.95,
            "top_k": 20, "seed": int(seed), "skip_special_tokens": False, "stream": True,
            "return_token_ids": True}
    text, finish = [], ""
    with post(base, "/v1/completions", body, timeout=6 * 3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ch = (json.loads(data).get("choices") or [{}])[0]
            new = ch.get("token_ids")
            if new is None:
                raise RuntimeError("server returned no token_ids; it needs return_token_ids support")
            piece = ch.get("text") or ""
            text.append(piece)
            on_tokens(new, piece)
            finish = ch.get("finish_reason") or finish
    return "".join(text), finish


def right_share(task_sol: list, payload: dict | None, tid: str) -> float:
    slots = (payload or {}).get(tid) or (next(iter(payload.values())) if payload else {})
    n = len(task_sol)
    if not slots:
        return 0.0
    if n == 1:
        return float(task_sol[0] in (slots.get("attempt_1"), slots.get("attempt_2")))
    return sum(task_sol[i] == slots.get(f"attempt_{i + 1}") for i in range(n)) / n


def one_sample(g: dict, a, run: Path, tid: str, task: dict, k: int, sol: dict) -> dict:
    out = run / "traces" / f"{tid}_{k}.json.gz"
    seed = (zlib.crc32(tid.encode()) + 7919 * k) % (2 ** 31)
    p = g["render_prompt"](g["build_prompt"](tid, task), a.effort)
    ids_p = tokenize(a.base, a.model, p, special=False)
    ac = g["_answer_cap"](task)
    first = min(a.think_cap + ac, a.ctx - len(ids_p) - ac - 128)
    rec = {"task": tid, "sample": k, "seed": seed, "effort": a.effort, "think_cap": a.think_cap,
           "prompt_ids": ids_p, "segments": [], "status": "running", "started": time.time()}
    seg = {"kind": "think", "ids": [], "text": "", "finish": ""}
    rec["segments"].append(seg)
    last = [time.time()]

    def grow(new, piece):
        seg["ids"].extend(new)
        seg["text"] += piece
        if time.time() - last[0] > 60:
            last[0] = time.time()
            save(out, rec)

    t0 = time.time()
    text, fin = stream(a.base, a.model, ids_p, first, seed, grow)
    seg["finish"] = fin
    forced = False
    if "</think>" not in text and fin == "length":
        forced = True
        close = tokenize(a.base, a.model, g["FORCE_CLOSE"], special=False)
        rec["segments"].append({"kind": "force_close", "ids": close, "text": g["FORCE_CLOSE"], "finish": ""})
        seg = {"kind": "answer", "ids": [], "text": "", "finish": ""}
        rec["segments"].append(seg)
        _, seg["finish"] = stream(a.base, a.model, ids_p + rec["segments"][0]["ids"] + close, ac, seed, grow)
    elif "</think>" in text and fin == "length":
        done = len(ids_p) + len(seg["ids"])
        seg = {"kind": "answer_more", "ids": [], "text": "", "finish": ""}
        rec["segments"].append(seg)
        _, seg["finish"] = stream(a.base, a.model, ids_p + rec["segments"][0]["ids"],
                                  max(64, min(ac, a.ctx - done - 64)), seed, grow)
    full = "".join(s["text"] for s in rec["segments"]).replace("<|im_end|>", "")
    answer = full.rsplit("</think>", 1)[-1] if "</think>" in full else full[-6 * ac:]
    try:
        payload = g["normalize_response"](tid, task, answer)
    except Exception:
        payload = None
    gen_tokens = sum(len(s["ids"]) for s in rec["segments"])
    rec.update(status="done", forced=forced, natural=not forced and "</think>" in full, payload=payload,
               right=right_share(sol[tid], payload, tid) if tid in sol else None, gen_tokens=gen_tokens,
               wall_s=round(time.time() - t0, 1), finished=time.time())
    save(out, rec)
    log(run, f"[done] {tid}_{k} tokens {gen_tokens} {'forced' if forced else 'natural'} right {rec['right']} "
             f"wall {rec['wall_s'] / 60:.0f} min")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--tasks-file", required=True, help="task ids, whitespace separated")
    ap.add_argument("--nb", default=str(Path.home() / "arc2/bubba-20261007/code/arc2-qwen38-w4-vote.ipynb"))
    ap.add_argument("--data", default=str(Path.home() / "arc2/bubba-20261007/data"))
    ap.add_argument("--base", default="http://127.0.0.1:8013")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--think-cap", type=int, default=90000)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--first-sample", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=24)
    ap.add_argument("--effort", default="xhigh")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    (run / "traces").mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    ch = json.load(open(data / "arc-agi_evaluation_challenges.json"))
    sol = json.load(open(data / "arc-agi_evaluation_solutions.json"))
    cells = [c for c in json.load(open(a.nb))["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "nb", "RUN_START_TS": time.time(), "DEADLINE_MIN": 24 * 60, "RUN_MODE": "submit",
         "CHALLENGES_PATH": str(data / "arc-agi_evaluation_challenges.json"),
         "SOLUTIONS_PATH": str(data / "arc-agi_evaluation_solutions.json"), "ARC_DATA": str(data),
         "MODEL_DIR": "/nonexistent"}
    cwd = os.getcwd()
    os.chdir(run)
    exec("".join(cells[3]["source"]), g)
    g.update(SUBMISSION_FILE=str(run / "nb_submission.json"), OUTPUT_DIR=str(run / "nb_output"), N_PARALLEL=a.lanes)
    exec("".join(cells[4]["source"]), g)
    os.chdir(cwd)
    ids = Path(a.tasks_file).read_text().split()
    jobs = [(t, k) for k in range(a.first_sample, a.first_sample + a.samples) for t in ids
            if not (run / "traces" / f"{t}_{k}.json.gz").exists()
            or json.load(gzip.open(run / "traces" / f"{t}_{k}.json.gz", "rt")).get("status") != "done"]
    json.dump(vars(a) | {"jobs": len(jobs)}, open(run / "config.json", "w"), indent=1)
    log(run, f"[start] {len(jobs)} samples on {len(ids)} tasks, {a.lanes} lanes, cap {a.think_cap}")
    with cf.ThreadPoolExecutor(a.lanes) as ex:
        futs = {ex.submit(one_sample, g, a, run, t, ch[t], k, sol): (t, k) for t, k in jobs}
        for f in cf.as_completed(futs):
            if f.exception():
                log(run, f"[error] {futs[f]}: {f.exception()!r}")
    log(run, "[end]")


if __name__ == "__main__":
    main()
