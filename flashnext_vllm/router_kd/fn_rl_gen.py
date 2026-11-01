"""Asynchronous rollout generator for fn_rl --async-queue (Lattice 31-Oct; Jack + Son: "the GPUs keep churning out plays with the
latest model while others take the training duty").

One process per answer server. It keeps --lanes samples in flight (--lanes / --n requests of --n samples each, the fn_rl request
shape), and the moment a request's group of --n samples finishes it scores the group exactly like fn_rl.rollout (same fields:
output, prompt_ids, ids, finish, reward, has_grid, grid_h) plus "version" = the adapter version the server held when the request
started. The group goes to <queue>/ready/ as one JSON file (tmp + rename), where trainer ranks claim it by atomic rename. Every
--poll seconds it reads <queue>/weights/latest.json and, when the trainer has published a newer version, loads it into the running
server with arc_load (in place: requests in flight finish on the new weights, PipelineRL-style; each group records the version
it started on). Tasks are drawn like fn_rl --sampler weighted (p(1-p) x max(cap, cap_floor) from --base-rates), skipping the
outputs in <queue>/cooldown.json (written by the trainer) and never two in-flight requests of one output.

  python -m scripts.router_kd.fn_rl_gen --server http://127.0.0.1:18100 --queue Q --challenges C --solutions S --outputs POOL
      --base-rates B --template T --direct-arm DA --n 8 --lanes 128 [--extra-challenges X --extra-solutions Y]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True)
    p.add_argument("--served-name", default="fnx")
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--challenges", type=Path, required=True)
    p.add_argument("--solutions", type=Path, required=True)
    p.add_argument("--extra-challenges", type=Path, default=None)
    p.add_argument("--extra-solutions", type=Path, default=None)
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--holdout", type=Path, default=Path("data/arc2_holdout30_task_ids.json"))
    p.add_argument("--base-rates", type=Path, default=None)
    p.add_argument("--cap-floor", type=float, default=0.05)
    p.add_argument("--augment", type=int, default=1,
                   help="1 (Jack 10-31: fallback augmentation): every repeat draw of an output, and every draw once all outputs are cooled "
                        "down, uses a random dihedral transform + permutation of colors 1-9 of the whole task (train, test, solution); "
                        "the group's output is labelled task:i~<aug>. 0 = never")
    p.add_argument("--online-rate", type=float, default=0.5,
                   help="after each finished group, p <- (1-x) p + x * group accuracy (10-31: the pool's pre-RL ratings went stale; "
                        "NVARC tasks rated 0.5 were solved 0.75 by step 41), so easy tasks lose weight; 0 = static ratings")
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--direct-arm", type=Path, required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--lanes", type=int, default=64, help="samples in flight (requests in flight = lanes / n)")
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--effort", default="xhigh")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261031)
    p.add_argument("--poll", type=float, default=10.0)
    p.add_argument("--max-ready", type=int, default=0, help="pause new requests while this many groups wait unclaimed (0 = never)")
    p.add_argument("--stop-file", type=Path, default=None, help="exit after in-flight requests finish once this file exists")
    a = p.parse_args(argv)
    log = lambda *x: print(time.strftime("%H:%M:%S"), "[gen]", *x, flush=True)  # noqa: E731
    sys.path.insert(0, str(a.direct_arm.parent))
    import direct_arm as da  # noqa: E402

    ready = a.queue / "ready"
    ready.mkdir(parents=True, exist_ok=True)
    (a.queue / "weights").mkdir(parents=True, exist_ok=True)
    CH, SOL = json.loads(a.challenges.read_text()), json.loads(a.solutions.read_text())
    hold = json.loads(a.holdout.read_text())
    hold = set(hold["task_ids"] if isinstance(hold, dict) else hold)
    if a.extra_challenges and a.extra_challenges.exists() and a.extra_solutions and a.extra_solutions.exists():
        xc = json.loads(a.extra_challenges.read_text())
        clash = sorted(set(xc) & set(CH))
        if clash:
            raise SystemExit(f"extra challenges reuse eval task ids, e.g. {clash[:3]}")
        CH.update(xc)
        SOL.update(json.loads(a.extra_solutions.read_text()))
    pool = json.loads(a.outputs.read_text())
    if isinstance(pool, dict):
        hold.update(pool.get("heldout_tasks") or [])
        pool = pool["outputs"]
    outs = []
    for o in pool:
        t, _, i = str(o).partition(":")
        if t in CH and t in SOL:
            outs += [(t, int(i))] if i else [(t, j) for j in range(len(CH[t]["test"]))]
    bad = sorted({t for t, _ in outs if t in hold})
    if bad:
        raise SystemExit(f"refusing: {len(bad)} pool tasks are in the holdout, e.g. {bad[:3]}")
    base = json.loads(a.base_rates.read_text()) if a.base_rates and a.base_rates.exists() else {}
    template = a.template.read_text()

    def weight(o):
        if not base:
            return 1.0
        b = base.get(f"{o[0]}:{o[1]}")
        if not b:
            return 0.0
        # Jack 10-31: repeat the harder items as measured during the rollouts: once an output has its own groups, weight
        # p (1-p)^2 (peak at p = 1/3) instead of the prior's p (1-p)
        hard = (1 - b["p"]) if b.get("seen") else 1.0
        return b["p"] * (1 - b["p"]) * hard * max(b["cap"], a.cap_floor)

    def rerate(o, acc):
        b = base.get(f"{o[0]}:{o[1]}")
        if b and a.online_rate > 0:
            with lock:
                b["p"] = (1 - a.online_rate) * b["p"] + a.online_rate * acc
                b["seen"] = b.get("seen", 0) + 1

    def post(path, body, timeout=7200):
        req = urllib.request.Request(a.server + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read().decode()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code} {path}: {e.read().decode()[:300]}") from None
        return json.loads(txt) if txt.strip().startswith(("{", "[")) else txt

    lock = threading.Lock()
    state = {"version": 0, "inflight": set(), "sent": 0, "groups": 0, "drawn": {}, "aug": 0}
    D8 = [lambda g: g, lambda g: [list(r) for r in zip(*g[::-1])], lambda g: [r[::-1] for r in g[::-1]],
          lambda g: [list(r) for r in zip(*g)][::-1], lambda g: [r[::-1] for r in g], lambda g: g[::-1],
          lambda g: [list(r) for r in zip(*g)], lambda g: [list(r) for r in zip(*g[::-1])][::-1]]

    def augmented(t, i, rnd):
        """a random dihedral transform (not identity unless the colours change) + permutation of colours 1-9 (0 = background kept)"""
        k = rnd.randrange(8)
        perm = [0] + rnd.sample(range(1, 10), 9)
        if k == 0 and perm == list(range(10)):
            k = 1
        f = lambda g: [[perm[v] for v in r] for r in D8[k](g)]  # noqa: E731
        ch = CH[t]
        task = {"train": [{"input": f(x["input"]), "output": f(x["output"])} for x in ch["train"]],
                "test": [{"input": f(x["input"])} for x in ch["test"]]}
        return task, f(SOL[t][i]), f"d{k}c{''.join(map(str, perm[1:]))}"
    rng = random.Random(a.seed)

    def cooldown():
        """union of every trainer rank's cooldown (Codex 10-31: rank 0's alone missed the other ranks' groups)"""
        out = set()
        for f in a.queue.glob("cooldown*.json"):
            try:
                out |= set(json.loads(f.read_text()))
            except (OSError, ValueError):
                pass
        return out

    def pick():
        cd = cooldown()
        with lock:
            fresh = [o for o in outs if f"{o[0]}:{o[1]}" not in cd and weight(o) > 0]
            avail = [o for o in fresh if o not in state["inflight"]]
            exhausted = not fresh and a.augment   # every output cooled down (not merely in flight): augmented copies of the rest
            if exhausted:
                avail = [o for o in outs if o not in state["inflight"] and weight(o) > 0]
            state["exhausted"] = exhausted   # per draw, not sticky (Codex 10-31)
            if not avail:
                return None
            tot = sum(weight(o) for o in avail)
            x, acc = rng.random() * tot, 0.0
            for o in avail:
                acc += weight(o)
                if acc >= x:
                    state["inflight"].add(o)
                    return o, exhausted
            state["inflight"].add(avail[-1])
            return avail[-1], exhausted

    def one(o, exhausted=False):
        t, i = o
        v = state["version"]
        with lock:
            n_prev = state["drawn"].get(o, 0)
            state["drawn"][o] = n_prev + 1
        task, sol, label = CH[t], SOL[t][i], f"{t}:{i}"
        if a.augment and (n_prev > 0 or exhausted):
            task, sol, tag = augmented(t, i, random.Random(f"{a.seed}:{t}:{i}:{n_prev}"))
            label += "~" + tag
            with lock:
                state["aug"] += 1
        body = {"model": a.served_name, "messages": [{"role": "user", "content": da.build_prompt(template, task, i)}],
                "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": 0.95, "top_k": 20, "n": a.n,
                "return_token_ids": True, "chat_template_kwargs": {"reasoning_effort": a.effort}}
        t0 = time.time()
        try:
            r = post("/v1/chat/completions", body)
        except Exception as e:  # noqa: BLE001
            log("request failed", o, str(e)[:200])
            time.sleep(10)
            return
        finally:
            with lock:
                state["inflight"].discard(o)
        g = []
        for c in r["choices"]:
            content = c["message"].get("content") or ""
            grid = da.parse_grid(content) if c.get("finish_reason") == "stop" else None
            g.append({"output": label, "prompt_ids": r["prompt_token_ids"], "ids": c["token_ids"], "finish": c.get("finish_reason"),
                      "reward": float(grid is not None and grid == sol), "has_grid": grid is not None,
                      "grid_h": hashlib.sha1(json.dumps(grid).encode()).hexdigest()[:10] if grid is not None else None,
                      "version": v, "version_end": state["version"], "seconds": round(time.time() - t0, 1)})
        rerate(o, sum(x["reward"] for x in g) / len(g))
        name = f"{time.time():.6f}_{os.getpid()}_{t}_{i}.json"
        tmp = ready / f".{name}"
        tmp.write_text(json.dumps(g))
        os.replace(tmp, ready / name)
        with lock:
            state["groups"] += 1

    def sync_loop():
        while True:
            try:
                info = json.loads((a.queue / "weights" / "latest.json").read_text())
            except (OSError, ValueError):
                info = None
            if info and info.get("version", 0) > state["version"]:
                t0 = time.time()
                try:
                    res = post("/collective_rpc", {"method": "arc_load", "args": [info["path"]]}, timeout=1800)
                    state["version"] = info["version"]
                    log(json.dumps({"loaded_version": info["version"], "s": round(time.time() - t0, 1), "res": str(res)[:120]}))
                except Exception as e:  # noqa: BLE001
                    log("arc_load failed", str(e)[:200])
            time.sleep(a.poll)

    # Codex review 10-31 / GH200 test: never send before the trainer's published starting weights are loaded (the first
    # requests otherwise run on the bare base and get labelled version 0)
    log("waiting for <queue>/weights/latest.json")
    while True:
        try:
            info = json.loads((a.queue / "weights" / "latest.json").read_text())
            res = post("/collective_rpc", {"method": "arc_load", "args": [info["path"]]}, timeout=1800)
            state["version"] = info["version"]
            log(json.dumps({"bootstrap_version": info["version"], "res": str(res)[:120]}))
            break
        except (OSError, ValueError, KeyError):
            time.sleep(a.poll)
        except Exception as e:  # noqa: BLE001
            log("bootstrap arc_load failed, retrying", str(e)[:200])
            time.sleep(a.poll)
    threading.Thread(target=sync_loop, daemon=True).start()
    workers: list[threading.Thread] = []
    slots = max(1, a.lanes // a.n)
    last_log = 0.0
    while True:
        if a.stop_file and a.stop_file.exists():
            log("stop file: waiting for in-flight requests")
            [w.join() for w in workers]
            return 0
        workers = [w for w in workers if w.is_alive()]
        backlog = len(list(ready.glob("*.json"))) if a.max_ready else 0
        if len(workers) < slots and not (a.max_ready and backlog >= a.max_ready):
            o = pick()
            if o is not None:
                w = threading.Thread(target=one, args=o, daemon=True)
                w.start()
                workers.append(w)
                state["sent"] += 1
                continue
        if time.time() - last_log > 60:
            last_log = time.time()
            log(json.dumps({"in_flight": len(workers), "sent": state["sent"], "groups_done": state["groups"],
                            "version": state["version"], "ready_backlog": len(list(ready.glob("*.json"))),
                            "augmented": state["aug"], "pool_exhausted": bool(state.get("exhausted"))}))
        time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())
