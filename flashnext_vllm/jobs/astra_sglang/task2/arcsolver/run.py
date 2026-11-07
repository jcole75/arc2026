"""CLI runner shared by API probes, box evaluation, and the offline notebook."""
from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures
import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path

from .agent import solve_direct, solve_program
from .client import Budget, ChatClient
from .grids import atomic_json, fallback, rank_candidates, score_submission, validate_submission


def attempt_limit(cfg):
    """Searches per task; None or 0 means no limit (search until the deadline)."""
    limit=cfg.get('attempts',2)
    return None if not limit else int(limit)


def attempt_config(cfg,attempt):
    result=dict(cfg)
    caps=cfg.get('attempt_tokens') or []
    if attempt<len(caps):result['trajectory_tokens']=caps[attempt]
    overrides=cfg.get('attempt_configs') or []
    if overrides and attempt>=len(overrides) and attempt_limit(cfg) is None:
        # Unlimited search repeats the last listed attempt policy with a new seed.
        attempt=len(overrides)-1
    if attempt<len(overrides):
        allowed={'trajectory_tokens','turn_tokens','thinking_budget','max_turns','effort',
                 'temperature','explore_turns','context_tokens','keep_reasoning','vision',
                 'compact_grid','commit_on_cut'}
        unknown=set(overrides[attempt])-allowed
        if unknown:raise ValueError('Unsupported per-attempt settings: '+str(sorted(unknown)))
        result.update(overrides[attempt])
    return result


def task_signature(task,cfg,attempt=0):
    fields=('model','profile','mode','vision','seed','temperature','effort','trajectory_tokens',
            'turn_tokens','max_turns','thinking_budget','context_chars','commit_on_cut',
            'context_tokens','compact_grid','keep_reasoning','explore_turns')
    effective=attempt_config(cfg,attempt)
    settings={k:effective.get(k) for k in fields}
    if attempt and cfg.get('warm_start'):settings['warm_start']=True
    if attempt and cfg.get('warm_start') and cfg.get('attempt_configs'):
        settings['parent_signature']=task_signature(task,cfg,attempt-1)
    return hashlib.sha256(json.dumps({'task':task,'settings':settings},sort_keys=True).encode()).hexdigest()


def run(cfg, recovery=None):
    start = time.time()
    deadline = min(cfg.get("deadline_epoch",float("inf")), start+cfg.get("hours",11)*3600)
    tasks = json.loads(Path(cfg["challenges"]).read_text())
    # Never pass any test output fields to the solver, even if supplied by a different dataset format.
    tasks = {tid:{"train":t["train"], "test":[{"input":p["input"]} for p in t["test"]]} for tid,t in tasks.items()}
    if cfg.get("task_ids"):
        tasks = {t:tasks[t] for t in cfg["task_ids"]}
    if cfg.get("limit"):
        ids = sorted(tasks);random.Random(cfg.get("selection_seed",2026)).shuffle(ids)
        tasks = {t:tasks[t] for t in ids[:cfg["limit"]]}
    out = Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True)
    records_dir = out/"records";records_dir.mkdir(exist_ok=True)
    sandbox_dir = out/"sandboxes";sandbox_dir.mkdir(exist_ok=True)
    safe_cfg = {k:v for k,v in cfg.items() if "key" not in k}
    atomic_json(out/"config.json",safe_cfg)
    limit=attempt_limit(cfg)
    class Signatures(dict):
        def __missing__(self,key):
            tid,attempt=key
            if tid not in tasks or (limit is not None and attempt>=limit):return None
            value=self[key]=task_signature(tasks[tid],cfg,attempt)
            return value
        def get(self,key,default=None):
            value=self[key]
            return default if value is None else value
    signatures=Signatures()
    source_manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    source_id=hashlib.sha256(json.dumps(source_manifest,sort_keys=True).encode()).hexdigest()
    atomic_json(out/'source-manifests'/f'{source_id}.json',source_manifest)
    if not (out/'source-manifest.json').exists():atomic_json(out/'source-manifest.json',source_manifest)
    records = {tid:[] for tid in tasks}
    for p in records_dir.glob("*.json"):
        r = json.loads(p.read_text())
        if r.get("task_id") in records and r.get('task_signature')==signatures.get((r['task_id'],r.get('attempt',0))):
            records[r["task_id"]].append(r)
    first_pass_seconds=0.0 if all(any(r.get('attempt',0)==0 for r in rows)
                                  for rows in records.values()) else None
    resumed_tokens=sum(r.get('tokens',0) for recs in records.values() for r in recs)
    sub = fallback(tasks)
    for tid in tasks:
        sub[tid] = rank_candidates(tasks[tid],records[tid])
    atomic_json(out/"submission.json",sub)
    key = Path(cfg["api_key_file"]).expanduser().read_text().strip() if cfg.get("api_key_file") else None
    budget = Budget(cfg["budget_file"],cfg.get("dollar_limit",9.5)) if cfg.get("budget_file") else None
    urls = cfg.get("base_urls", ["http://127.0.0.1:8000/v1"])
    lock = threading.Lock()
    def already_verified(tid):
        return any(r.get("status") == "verified" for r in records[tid])
    def work(tid,attempt,number):
        nonlocal first_pass_seconds
        seed = cfg.get("seed",1701) + attempt*100003 + int(hashlib.sha256(tid.encode()).hexdigest()[:7],16)
        previous=[r for r in records[tid] if r.get('seed')==seed]
        if previous:
            retryable=all(r.get('status') in {'model_error','worker_error'} for r in previous)
            if not (cfg.get('retry_errors') and retryable and len(previous)<2):
                return max(previous,key=lambda r:(r.get('status')=='verified',r.get('retry_number',0)))
        if time.time() >= deadline-cfg.get("min_start_seconds",30):
            return
        if attempt and cfg.get("skip_verified",True) and already_verified(tid):
            return
        if attempt and cfg.get('only_verified_retries') and not already_verified(tid):
            return
        attempt_cfg=attempt_config(cfg,attempt)
        client = ChatClient(urls[number%len(urls)],cfg.get('model','arc-model'),key,budget,
                            temperature=attempt_cfg.get('temperature',0.8),
                            effort=attempt_cfg.get('effort','medium'),
                            thinking_budget=attempt_cfg.get('thinking_budget',6144),
                            engine='sglang' if cfg.get('profile')=='flash' else cfg.get('engine','vllm'),
                            recovery=recovery)
        method = solve_direct if cfg.get("mode") == "direct" else solve_program
        if (cfg.get('api_image_fallback') and getattr(client, 'is_openrouter', False)
                and any('DataInspectionFailed' in r.get('error', '') for r in previous)):
            attempt_cfg.update(vision=False, api_image_fallback_used=True)
        if attempt and cfg.get('warm_start') and not already_verified(tid):
            near=[c for r in records[tid] for c in r.get('candidates',[])
                  if c.get('n_ok',0)>=max(1,len(tasks[tid]['train'])-1)
                  and c.get('cell_score',0)>=0.8 and isinstance(c.get('code'),str)]
            if near:
                best=max(near,key=lambda c:(c['n_ok'],c['cell_score'],-len(c['code'])))
                attempt_cfg['initial_program']=best['code']
        try:
            rec = method(tasks[tid],client,seed,attempt_cfg,deadline,str(sandbox_dir))
        except Exception as e:
            rec = dict(seed=seed,status="worker_error",error=str(e),candidates=[],tokens=0)
        signature=signatures[(tid,attempt)]
        rec.update(task_id=tid,attempt=attempt,task_signature=signature,
                   allocated_tokens=attempt_cfg.get('trajectory_tokens',30000),source_manifest=source_id,
                   retry_number=len(previous),completed_epoch=time.time())
        suffix=f'_retry{len(previous)}' if previous else ''
        atomic_json(records_dir/f"{tid}_{seed}_{signature[:10]}{suffix}.json",rec)
        with lock:
            records[tid].append(rec)
            if first_pass_seconds is None and all(any(r.get('attempt',0)==0 for r in rows)
                                                  for rows in records.values()):
                first_pass_seconds=time.time()-start
            sub[tid] = rank_candidates(tasks[tid],records[tid])
            atomic_json(out/"submission.json",sub)
            completed = sum(map(len,records.values()))
            verified = sum(already_verified(t) for t in tasks)
            print(f"{tid} attempt {attempt}: {rec['status']}, {rec.get('tokens',0)} tokens; "
                  f"completed {completed}, verified {verified}/{len(tasks)}, elapsed {time.time()-start:.0f}s",flush=True)
            if cfg.get('debug_transcripts') and completed<=cfg.get('debug_record_limit',3):
                excerpts=[]
                for event in rec.get('transcript',[])[:8]:
                    excerpts.append({k:(v[:1800] if isinstance(v,str) else v)
                                     for k,v in event.items()})
                print('NATIVE_DIAGNOSTIC '+json.dumps({'task_id':tid,'transcript':excerpts})[:18000],flush=True)
        return rec
    # Interleave short and long tasks in a stable seeded order to avoid a long tail
    # and prevent tuning compute allocation to known public answers.
    ids = sorted(tasks);random.Random(cfg.get("order_seed",42)).shuffle(ids)
    # Breadth-first rounds: attempt k of every eligible task starts before any
    # attempt k+1 (the original two-attempt order). Within a round, unverified
    # tasks precede verified ones when prioritize_unverified is set. Without an
    # attempt limit, every finished search queues the task's next round.
    import heapq
    queue=[];pushes=0
    def push(tid,attempt):
        nonlocal pushes
        verified=already_verified(tid) if attempt else False
        rank=1 if verified and cfg.get('prioritize_unverified',True) else 0
        heapq.heappush(queue,(attempt,rank,pushes,tid));pushes+=1
    for tid in ids:push(tid,0)
    futures={};serial=0;concurrency=cfg.get('concurrency',16)
    failures=0;max_failures=cfg.get('max_consecutive_failures',max(8,2*concurrency))
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        while queue or futures:
            if time.time()>=deadline-cfg.get('min_start_seconds',30):
                queue.clear()
            if cfg.get('stop_after_tasks') and sum(bool(r) for r in records.values())>=cfg['stop_after_tasks']:
                queue.clear()
            if failures>=max_failures:
                # The model server is gone and could not be restarted: stop
                # admitting searches instead of recording instant failures.
                if queue:print(f'Stopping admission after {failures} consecutive empty model failures.',flush=True)
                queue.clear()
            while len(futures)<concurrency and queue:
                attempt,_,_,tid=heapq.heappop(queue)
                future=pool.submit(work,tid,attempt,serial);serial+=1
                futures[future]=(tid,attempt)
            if not futures:break
            done,_=concurrent.futures.wait(futures,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                tid,attempt=futures.pop(future);rec=future.result()
                if rec is not None:
                    empty=rec.get('status') in {'model_error','worker_error'} and not rec.get('tokens')
                    failures=failures+1 if empty else 0
                if rec is None or (limit is not None and attempt+1>=limit):continue
                verified=already_verified(tid)
                if verified and cfg.get('skip_verified',True):continue
                if not verified and cfg.get('only_verified_retries'):continue
                push(tid,attempt+1)
    validate_submission(tasks,sub)
    all_records = sum(records.values(),[])
    elapsed = time.time()-start
    total_tokens = sum(r.get("tokens",0) for r in all_records)
    summary = dict(tasks=len(tasks),outputs=sum(len(t["test"]) for t in tasks.values()),
                   first_pass_seconds=first_pass_seconds,
                   seconds=elapsed,generated_tokens=total_tokens,resumed_tokens=resumed_tokens,
                   aggregate_tokens_per_second=(total_tokens-resumed_tokens)/max(elapsed,1),
                   verified_tasks=sum(already_verified(t) for t in tasks),attempts=len(all_records),
                   tasks_started=sum(bool(r) for r in records.values()),
                   unstarted_tasks=[tid for tid in tasks if not records[tid]],
                   tasks_with_candidates=sum(any(r.get('candidates') for r in recs) for recs in records.values()),
                   status_counts={s:sum(r["status"]==s for r in all_records) for s in sorted({r["status"] for r in all_records})})
    # Solutions are read ONLY after all inference and candidate selection finish.
    if cfg.get("solutions"):
        summary["score"] = score_submission(tasks,sub,json.loads(Path(cfg["solutions"]).read_text()))
    atomic_json(out/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "score"},indent=2),flush=True)
    if "score" in summary:
        print("SCORE",summary["score"]["correct_outputs"],"/",summary["score"]["total_outputs"],flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text()))
