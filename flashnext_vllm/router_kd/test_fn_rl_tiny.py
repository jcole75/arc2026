"""CPU test of fn_rl.py (2026-10-25) on the tiny Albucino-layout checkpoint with a fake vLLM server.
1. pg_backward with one window equals plain autograd of scale * sum CE over the sampled tokens;
2. the loss is scale * CE with scale = advantage / tokens: a positive scale (above-mean sample) raises the samples' log-probs after
   an SGD step, a negative one lowers them;
3. the loop runs 2 steps: wake / sleep / arc_load calls in order (no sync before the first update), rewards from the parsed grid,
   only mixed groups trained, adapters + optimizer + merged dense saved, resume skips finished steps; a pool with a holdout task is refused.

    cd <staging with scripts/router_kd> && python -m scripts.router_kd.test_fn_rl_tiny
"""

import json
import random
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.router_kd import checkpoint as ck
from scripts.router_kd import fn_rl
from scripts.router_kd import long_context as lc
from scripts.router_kd import lora
from scripts.router_kd import model as rm
from scripts.router_kd import runner
from scripts.router_kd import tiny
from scripts.router_kd.test_albucino_tiny import albucino_layout

DIRECT_ARM = Path("/home/jcole75/arc2026/scripts/direct_arm.py")


def load(cfg_dir, d):
    return rm.load(cfg_dir, ck.DenseSource(d), ck.ExpertCache(source=ck.DenseSource(d)), vision=False, gradient_checkpointing=False,
                   log=lambda *_: None)


def seq_lp(model, prompt, ids):
    x = torch.tensor([prompt + ids])
    h = lc.text_model(model)(input_ids=x).last_hidden_state[0][len(prompt) - 1:-1]
    return torch.log_softmax(lc.lm_head(model)(h).float(), -1).gather(-1, torch.tensor(ids)[:, None])[:, 0]


class Fake(BaseHTTPRequestHandler):
    calls: list = []
    vocab = 100

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        Fake.calls.append(self.path.split("?")[0])
        if self.path.startswith("/v1/chat/completions"):
            rng = random.Random(len(Fake.calls))
            ch = []
            for k in range(body["n"]):
                ok = rng.random() < 0.5
                capped = k == 0
                nogrid = k == 1
                ch.append({"message": {"content": "" if capped else "I give up, no answer." if nogrid else ("[[1]]" if ok else "[[2]]")},
                           "finish_reason": "length" if capped else "stop",
                           "token_ids": [rng.randrange(Fake.vocab) for _ in range(body["max_tokens"] if capped else rng.randint(10, 30))]})
            out = {"prompt_token_ids": [rng.randrange(Fake.vocab) for _ in range(20)], "choices": ch}
        elif self.path.startswith("/collective_rpc"):
            Path(body["args"][0]).stat()   # the sync file must exist
            out = {"results": [{"tensors": 1}]}
        else:
            out = {}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    info = tiny.write_checkpoint(tmp / "ck")
    lay = albucino_layout(info, tmp / "albucino")
    cfg_dir = tmp / "ck" / "config"
    tc = info["config"].text_config
    Fake.vocab = tc.vocab_size
    # 1. single-window pg_backward == plain autograd
    m = load(cfg_dir, lay["albucino"])
    ad = lora.apply(m, r=4, alpha=8)
    with torch.no_grad():
        for x in ad.values():
            x.lora_B.normal_(0, 0.02)
    rng = random.Random(0)
    prompt = [rng.randrange(tc.vocab_size) for _ in range(20)]
    ids = [rng.randrange(tc.vocab_size) for _ in range(30)]
    # margin past the prompt: one window from position 0 (with w0 > 0 the prefix KV is frozen: truncated backprop by design)
    fn_rl.pg_backward(m, prompt, ids, scale=0.7, max_tokens=10**6, max_window=10**6, margin=10**6, chunk=32)
    g1 = [x.lora_A.grad.clone() for x in ad.values()]
    for x in ad.values():
        x.lora_A.grad = x.lora_B.grad = None
    loss = -0.7 * seq_lp(m, prompt, ids).sum()
    loss.backward()
    g2 = [x.lora_A.grad.clone() for x in ad.values()]
    err = max(float((u - v).abs().max() / (v.abs().max() + 1e-12)) for u, v in zip(g1, g2))
    print(json.dumps({"pg_vs_autograd_max_rel": err}))
    assert err < 1e-3, err
    # 2. sign
    for sign in (+1.0, -1.0):
        mm = load(cfg_dir, lay["albucino"])
        aa = lora.apply(mm, r=4, alpha=8)
        with torch.no_grad():
            before = float(seq_lp(mm, prompt, ids).sum())
        fn_rl.pg_backward(mm, prompt, ids, scale=sign, max_tokens=10**6, max_window=16, margin=4, chunk=32)
        with torch.no_grad():
            for p in lora.parameters(aa):
                p -= 0.5 * p.grad
            after = float(seq_lp(mm, prompt, ids).sum())
        print(json.dumps({"scale": sign, "logp_before": before, "logp_after": after}))
        assert (after > before) if sign > 0 else (after < before), (sign, before, after)
    # 2b. token selection + a headtail PG on a non-contiguous subset runs
    r0 = random.Random(0)
    assert fn_rl.select_tokens(10, "all", 4, r0) == list(range(10))
    assert fn_rl.select_tokens(10, "headtail", 4, r0) == [0, 1, 8, 9]
    w = fn_rl.select_tokens(10, "random", 4, r0)
    assert len(w) == 4 and w == list(range(w[0], w[0] + 4))
    fn_rl.pg_backward(m, prompt, ids, scale=0.1, token_idx=fn_rl.select_tokens(len(ids), "headtail", 10, r0), max_window=8, margin=2,
                      chunk=32)
    # 3. loop against a fake server
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    chal = {f"t{i}": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]} for i in range(4)}
    sol = {t: [[[1]]] for t in chal}
    (tmp / "ch.json").write_text(json.dumps(chal))
    (tmp / "sol.json").write_text(json.dumps(sol))
    (tmp / "pool.json").write_text(json.dumps(list(chal)))
    (tmp / "hold.json").write_text(json.dumps({"task_ids": ["zz"]}))
    (tmp / "tpl.txt").write_text("{training_examples}\n{test_input}\nYour response:")
    common = ["--config", str(cfg_dir), "--dense", str(lay["albucino"]), "--experts", "dense", "--device", "cpu", "--no-vision",
              "--kernels", "torch", "--server", url, "--challenges", str(tmp / "ch.json"), "--solutions", str(tmp / "sol.json"),
              "--template", str(tmp / "tpl.txt"), "--direct-arm", str(DIRECT_ARM), "--r", "4", "--alpha", "8", "--lr", "1e-2",
              "--n", "4", "--tasks-per-step", "2", "--max-window", "16", "--margin", "4", "--chunk", "32",
              "--max-tokens", "40", "--len-soft-start", "20", "--len-penalty", "0.5", "--early-stop-step", "0",
              "--sync-path", str(tmp / "sync" / "m.safetensors")]
    out = tmp / "rl"
    rc = fn_rl.main(common + ["--outputs", str(tmp / "pool.json"), "--holdout", str(tmp / "hold.json"), "--out", str(out), "--steps", "2"])
    recs = [json.loads(x) for x in (out / "rl_log.jsonl").read_text().splitlines()]
    print(json.dumps({"rc": rc, "calls": Fake.calls, "steps": [{k: r.get(k) for k in ("step", "reward", "trained_samples", "mixed_groups",
                                                                                     "grad_norm")} for r in recs]}))
    assert rc == 0 and [r["step"] for r in recs] == [1, 2]
    assert Fake.calls[0] == "/sleep", "the server must sleep before the trainer loads"
    assert Fake.calls.index("/collective_rpc") > Fake.calls.index("/sleep", 1), "no sync before the first update"
    assert Fake.calls.count("/collective_rpc") == 1
    assert all(r["cap_rate"] == 0.25 and r["shaped_reward"] < r["reward"] for r in recs), recs   # one capped sample per group: -0.5
    g = [json.loads(x) for x in (out / "adapter_step1" / "groups.jsonl").read_text().splitlines()]
    assert all(min(x["r"] for x in grp) == -0.5 for grp in g), g
    assert all(r["trained_groups"] == 2 for r in recs)   # a capped sample makes every group vary
    assert all(sum(r["trained_group_kinds"].values()) == r["trained_groups"] and abs(sum(r["update_share"].values()) - 1) < 1e-3
               for r in recs), recs
    assert (out / "adapter_step2" / "optimizer.pt").exists() and (out / "merged_step2.safetensors").exists()
    n_before = len(Fake.calls)
    fn_rl.main(common + ["--outputs", str(tmp / "pool.json"), "--holdout", str(tmp / "hold.json"), "--out", str(out), "--steps", "2"])
    assert [c for c in Fake.calls[n_before:] if c == "/v1/chat/completions"] == [], "resume re-ran a finished step"
    # weighted sampler + cooldown + paired readout, resuming the 2-step run (paired rows of steps 1-2 rebuilt from groups.jsonl)
    (tmp / "base.json").write_text(json.dumps({f"t{i}:0": {"n": 4, "p": 0.5, "cap": [0.0, 0.25, 0.5, 0.75][i], "mean_len": 20,
                                                          "level": "family" if i == 3 else "output"} for i in range(4)}))
    rc = fn_rl.main(common + ["--outputs", str(tmp / "pool.json"), "--holdout", str(tmp / "hold.json"), "--out", str(out), "--steps", "4",
                              "--base-rates", str(tmp / "base.json"), "--sampler", "weighted", "--zero-var-cooldown", "3",
                              "--paired-stop-step", "4", "--early-stop-step", "0"])
    recs = [json.loads(x) for x in (out / "rl_log.jsonl").read_text().splitlines()]
    print(json.dumps({"weighted": [{k: r.get(k) for k in ("step", "paired_mean_eval", "paired_mean_synth", "paired_3step_eval",
                                                          "paired_stop_check", "early_stop")}
                                   for r in recs[2:]]})[:1500])
    assert rc == 0 and [r["step"] for r in recs] == [1, 2, 3, 4]
    assert all(len(r["paired"]) == 2 for r in recs[2:]) and "paired_stop_check" in recs[3]
    # reward mode correct_len (10-26 04:50 dive): solved 1 - soft pen, wrong-committed 0, capped 0, no-grid stop -len_penalty; mixed only
    out3 = tmp / "rl3"
    rc = fn_rl.main(common + ["--outputs", str(tmp / "pool.json"), "--holdout", str(tmp / "hold.json"), "--out", str(out3), "--steps", "1",
                              "--reward-mode", "correct_len", "--train-groups", "mixed"])
    g = [json.loads(x) for x in (out3 / "adapter_step1" / "groups.jsonl").read_text().splitlines()]
    want = {"capped": 0.0, "no_grid_stop": -0.5, "wrong_committed": 0.0}
    bad = [x for grp in g for x in grp if x["outcome"] in want and abs(x["r"] - want[x["outcome"]]) > 1e-9]
    r3 = json.loads((out3 / "rl_log.jsonl").read_text().splitlines()[0])
    print(json.dumps({"correct_len_outcomes": r3["outcomes"], "kinds": r3["trained_group_kinds"]}))
    assert rc == 0 and not bad, bad
    assert r3["outcomes"]["no_grid_stop"] == 0.25 and r3["outcomes"]["capped"] == 0.25
    assert r3["trained_group_kinds"]["all_wrong"] == 0
    (tmp / "hold2.json").write_text(json.dumps({"task_ids": ["t1"]}))
    try:
        fn_rl.main(common + ["--outputs", str(tmp / "pool.json"), "--holdout", str(tmp / "hold2.json"), "--out", str(tmp / "rl2")])
        raise AssertionError("holdout task accepted")
    except SystemExit as e:
        assert "holdout" in str(e)
    srv.shutdown()
    print("fn_rl tiny test OK", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
