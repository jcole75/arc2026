"""CPU test of fn_rl.py's resume path (2026-10-30 audit: GB300 leases are 4 h and can be interrupted).

A fake vLLM server answers as a pure function of (prompt, seed), and --rollout-seed makes the seed a function of (step, slot), so
rollouts do not depend on process state.  Then, on the tiny Albucino-layout checkpoint, bitwise:
1. save -> load -> save of an adapter + AdamW state reproduces the files (LoRA A/B fp32; exp_avg, exp_avg_sq, step);
2. 4 steps in one run == 2 steps + resume to 4: adapters, optimizer state, groups.jsonl and rl_log (minus timings) identical, with the
   weighted sampler and a zero-variance cooldown live (the cooldown map is rebuilt from groups.jsonl on resume);
3. kill mid-save: a .tmp_adapter_step3 left behind is removed and step 3 is redone, same result as 2;
4. kill between the rename and the rl_log append: the missing line is restored from rec.json, same result as 2.

    cd <staging with scripts/router_kd> && python -m scripts.router_kd.test_fn_rl_resume
"""

import hashlib
import json
import random
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from scripts.router_kd import fn_rl
from scripts.router_kd import lora
from scripts.router_kd import tiny
from scripts.router_kd.test_albucino_tiny import albucino_layout
import os

from scripts.router_kd.test_fn_rl_tiny import DIRECT_ARM, load

DIRECT_ARM = Path(os.environ.get("ARC2_DIRECT_ARM", DIRECT_ARM))

TIMING = {"t_rollout", "t_train", "t_step", "t_sync", "grad_tok_s", "sync", "cuda_peak_gib", "util_rollout", "util_train"}


class Pure(BaseHTTPRequestHandler):
    vocab = 100

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        out = {}
        if self.path.startswith("/v1/chat/completions"):
            key = json.dumps(body["messages"]) + str(body.get("seed"))
            rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
            ch = []
            for k in range(body["n"]):
                ok = rng.random() < 0.5
                capped = k == 0 and rng.random() < 0.5   # some groups without a capped sample: zero variance happens
                ch.append({"message": {"content": "" if capped else ("[[1]]" if ok else "[[2]]")},
                           "finish_reason": "length" if capped else "stop",
                           "token_ids": [rng.randrange(Pure.vocab) for _ in range(body["max_tokens"] if capped else rng.randint(10, 30))]})
            out = {"prompt_token_ids": [rng.randrange(Pure.vocab) for _ in range(20)], "choices": ch}
        elif self.path.startswith("/collective_rpc"):
            out = {"results": [{"tensors": 1}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def same_state(d1: Path, d2: Path, k: int) -> list[str]:
    """What differs between two run dirs up to step k (empty = bit-identical)."""
    bad = []
    for j in range(1, k + 1):
        a, b = d1 / f"adapter_step{j}", d2 / f"adapter_step{j}"
        for f in ("adapter.safetensors", "groups.jsonl"):
            if (a / f).read_bytes() != (b / f).read_bytes():
                bad.append(f"step {j} {f}")
        oa, ob = torch.load(a / "optimizer.pt"), torch.load(b / "optimizer.pt")
        for i, st in oa["state"].items():
            for n, t in st.items():
                if not torch.equal(t, ob["state"][i][n]):
                    bad.append(f"step {j} optimizer state {i}.{n}")
        if oa["param_groups"] != ob["param_groups"]:
            bad.append(f"step {j} optimizer param_groups")
    ra = [{x: v for x, v in json.loads(line).items() if x not in TIMING} for line in (d1 / "rl_log.jsonl").read_text().splitlines()]
    rb = [{x: v for x, v in json.loads(line).items() if x not in TIMING} for line in (d2 / "rl_log.jsonl").read_text().splitlines()]
    if [r["step"] for r in ra] != list(range(1, k + 1)) or [r["step"] for r in rb] != list(range(1, k + 1)):
        bad.append(f"rl_log steps {[r['step'] for r in ra]} vs {[r['step'] for r in rb]}")
    for x, y in zip(ra, rb):
        diff = sorted(n for n in set(x) | set(y) if x.get(n) != y.get(n))
        if diff:
            bad.append(f"rl_log step {x['step']}: {diff}")
    return bad


def main() -> int:
    torch.use_deterministic_algorithms(True)
    tmp = Path(tempfile.mkdtemp())
    info = tiny.write_checkpoint(tmp / "ck")
    lay = albucino_layout(info, tmp / "albucino")
    cfg_dir = tmp / "ck" / "config"
    Pure.vocab = info["config"].text_config.vocab_size
    # 1. adapter + optimizer round trip
    m = load(cfg_dir, lay["albucino"])
    ad = lora.apply(m, r=4, alpha=8)
    ps = lora.parameters(ad)
    opt = torch.optim.AdamW(ps, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    for _ in range(2):
        for p in ps:
            p.grad = torch.randn_like(p)
        opt.step()
    lora.save_adapter(ad, tmp / "rt1", {"step": 2})
    torch.save(opt.state_dict(), tmp / "rt1" / "optimizer.pt")
    m2 = load(cfg_dir, lay["albucino"])
    ad2 = lora.apply(m2, r=4, alpha=8)
    opt2 = torch.optim.AdamW(lora.parameters(ad2), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    lora.load_adapter(ad2, tmp / "rt1" / "adapter.safetensors")
    opt2.load_state_dict(torch.load(tmp / "rt1" / "optimizer.pt"))
    lora.save_adapter(ad2, tmp / "rt2", {"step": 2})
    torch.save(opt2.state_dict(), tmp / "rt2" / "optimizer.pt")
    rt = [(tmp / "rt1" / "adapter.safetensors").read_bytes() == (tmp / "rt2" / "adapter.safetensors").read_bytes()]
    s1, s2 = torch.load(tmp / "rt1" / "optimizer.pt"), torch.load(tmp / "rt2" / "optimizer.pt")
    rt.append(all(torch.equal(t, s2["state"][i][n]) for i, st in s1["state"].items() for n, t in st.items()))
    print(json.dumps({"roundtrip_adapter_bitwise": rt[0], "roundtrip_adam_bitwise": rt[1], "adam_keys": sorted(s1["state"][0])}))
    assert all(rt)
    # 2-4. runs against the pure server
    srv = HTTPServer(("127.0.0.1", 0), Pure)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chal = {f"t{i}": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[i]]}]} for i in range(6)}
    (tmp / "ch.json").write_text(json.dumps(chal))
    (tmp / "sol.json").write_text(json.dumps({t: [[[1]]] for t in chal}))
    (tmp / "pool.json").write_text(json.dumps(list(chal)))
    (tmp / "hold.json").write_text(json.dumps({"task_ids": ["zz"]}))
    (tmp / "base.json").write_text(json.dumps({f"t{i}:0": {"n": 4, "p": 0.5, "cap": 0.25 + 0.1 * i, "mean_len": 20, "level": "output"}
                                               for i in range(6)}))
    (tmp / "tpl.txt").write_text("{training_examples}\n{test_input}\nYour response:")
    common = ["--config", str(cfg_dir), "--dense", str(lay["albucino"]), "--experts", "dense", "--device", "cpu", "--no-vision",
              "--kernels", "torch", "--server", f"http://127.0.0.1:{srv.server_port}", "--challenges", str(tmp / "ch.json"),
              "--solutions", str(tmp / "sol.json"), "--template", str(tmp / "tpl.txt"), "--direct-arm", str(DIRECT_ARM),
              "--r", "4", "--alpha", "8", "--lr", "1e-2", "--n", "4", "--tasks-per-step", "3", "--max-window", "16", "--margin", "4",
              "--chunk", "32", "--max-tokens", "40", "--len-soft-start", "20", "--len-penalty", "0.5", "--cap-penalty", "0.5",
              "--reward-mode", "correct_len", "--train-groups", "mixed", "--pg-tokens", "headtail", "--pg-max-tokens", "12",
              "--pg-head-tokens", "4", "--sampler", "weighted", "--base-rates", str(tmp / "base.json"), "--zero-var-cooldown", "2",
              "--early-stop-step", "0", "--rollout-seed", "--outputs", str(tmp / "pool.json"), "--holdout", str(tmp / "hold.json"),
              "--sync-path", str(tmp / "sync" / "m.safetensors")]
    run = lambda out, steps: fn_rl.main(common + ["--out", str(out), "--steps", str(steps)])  # noqa: E731
    ref = tmp / "ref"
    assert run(ref, 4) == 0
    cds = [json.loads(x).get("cooldown") for x in (ref / "rl_log.jsonl").read_text().splitlines()]
    last = json.loads((ref / "rl_log.jsonl").read_text().splitlines()[-1])
    print(json.dumps({"ref_cooldown_per_step": cds, "util_rollout": last.get("util_rollout"), "util_train": last.get("util_train")}))
    assert "tail_s" in last["util_rollout"] and "cpu_cores" in last["util_train"]
    assert any(cds[:2]), "the test must put an output in cooldown in steps 1-2 for the resume to depend on it"
    # 2. clean resume
    res = tmp / "res"
    assert run(res, 2) == 0 and run(res, 4) == 0
    bad2 = same_state(ref, res, 4)
    # 3. kill mid-save of step 3 (a .tmp dir with an adapter but no optimizer), resume
    kill = tmp / "kill_midsave"
    assert run(kill, 3) == 0
    shutil.rmtree(kill / "adapter_step3")
    (kill / "rl_log.jsonl").write_text("".join(x + "\n" for x in (kill / "rl_log.jsonl").read_text().splitlines()[:2]))
    (kill / ".tmp_adapter_step3").mkdir()
    shutil.copy(ref / "adapter_step3" / "adapter.safetensors", kill / ".tmp_adapter_step3")
    assert run(kill, 4) == 0 and not (kill / ".tmp_adapter_step3").exists()
    bad3 = same_state(ref, kill, 4)
    # 4. kill between the rename of adapter_step3 and its rl_log line
    lost = tmp / "kill_prelog"
    assert run(lost, 3) == 0
    (lost / "rl_log.jsonl").write_text("".join(x + "\n" for x in (lost / "rl_log.jsonl").read_text().splitlines()[:2]))
    assert run(lost, 4) == 0
    bad4 = same_state(ref, lost, 4)
    print(json.dumps({"resume_diffs": [len(bad2)] + bad2[:4], "kill_midsave_diffs": [len(bad3)] + bad3[:4], "kill_prelog_diffs": [len(bad4)] + bad4[:4]}))
    assert not bad2 and not bad3 and not bad4
    # 5. --passk-reward 2: an incorrect sample in a group with c of n correct gets + c / (n - 1) on top of its length shaping
    pk = tmp / "passk"
    assert fn_rl.main(common + ["--out", str(pk), "--steps", "1", "--passk-reward", "2"]) == 0
    worst = 0.0
    for line in (pk / "adapter_step1" / "groups.jsonl").read_text().splitlines():
        g = json.loads(line)
        c = sum(x["reward"] for x in g)
        for x in g:
            if not x["reward"]:
                base_r = -0.5 if x["outcome"] == "capped" else 0.0
                worst = max(worst, abs(x["r"] - (base_r + c / (len(g) - 1))))
    div = json.loads((pk / "rl_log.jsonl").read_text().splitlines()[0])["diversity"]
    print(json.dumps({"passk_max_err": worst, "diversity": div}))
    assert worst < 1e-9 and 0 <= div["pass1"] <= div["pass2"] <= 1
    srv.shutdown()
    print("fn_rl resume test OK", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
