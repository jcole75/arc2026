"""CPU test of asynchronous RL (Lattice 31-Oct): fn_rl_gen.py generators feed fn_rl --async-queue, against the pure fake vLLM
server of test_fn_rl_resume (chat completions + collective_rpc), on the tiny Albucino-layout checkpoint.
1. one generator + one trainer: 3 updates, each on --async-groups claimed groups; weights v0..v3 published (latest.json = 3),
   the generator reloads newer versions, every claimed group carries the version it started on;
2. two DP ranks on one queue: no group claimed twice, both ranks finish with bitwise-identical adapters.

    cd <staging with scripts/router_kd> && python -m scripts.router_kd.test_fn_rl_async
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import HTTPServer
from pathlib import Path

from scripts.router_kd import tiny
from scripts.router_kd.test_albucino_tiny import albucino_layout
from scripts.router_kd.test_fn_rl_resume import DIRECT_ARM, Pure


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    info = tiny.write_checkpoint(tmp / "ck")
    lay = albucino_layout(info, tmp / "albucino")
    Pure.vocab = info["config"].text_config.vocab_size
    srv = HTTPServer(("127.0.0.1", 0), Pure)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    chal = {f"t{i}": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[i]]}]} for i in range(12)}
    (tmp / "ch.json").write_text(json.dumps(chal))
    (tmp / "sol.json").write_text(json.dumps({t: [[[1]]] for t in chal}))
    (tmp / "pool.json").write_text(json.dumps(list(chal)))
    (tmp / "hold.json").write_text(json.dumps({"task_ids": ["zz"]}))
    (tmp / "tpl.txt").write_text("{training_examples}\n{test_input}\nYour response:")
    data = ["--challenges", str(tmp / "ch.json"), "--solutions", str(tmp / "sol.json"), "--outputs", str(tmp / "pool.json"),
            "--holdout", str(tmp / "hold.json"), "--template", str(tmp / "tpl.txt"), "--direct-arm", str(DIRECT_ARM)]
    py = [sys.executable, "-c"]
    gen_code = "import json,sys; from scripts.router_kd import fn_rl_gen; sys.exit(fn_rl_gen.main(json.loads(sys.argv[1])))"
    tr_code = ("import json,sys,torch; torch.use_deterministic_algorithms(True); from scripts.router_kd import fn_rl; "
               "sys.exit(fn_rl.main(json.loads(sys.argv[1])))")
    train = ["--config", str(tmp / "ck" / "config"), "--dense", str(lay["albucino"]), "--experts", "dense", "--device", "cpu",
             "--no-vision", "--kernels", "torch", "--server", url, "--r", "4", "--alpha", "8", "--lr", "1e-2", "--n", "4",
             "--max-window", "16", "--margin", "4", "--chunk", "32", "--max-tokens", "40", "--reward-mode", "correct_len",
             "--train-groups", "mixed", "--len-soft-start", "20", "--len-penalty", "0.5", "--cap-penalty", "0.5",
             "--pg-tokens", "headtail", "--pg-max-tokens", "12", "--pg-head-tokens", "4", "--early-stop-step", "0",
             "--async-groups", "3", "--zero-var-cooldown", "2", *data]

    def run(case: str, ranks: int):
        q = tmp / case
        stop = q / "STOP"
        gen = subprocess.Popen(py + [gen_code, json.dumps(["--server", url, "--queue", str(q), "--n", "4", "--lanes", "8",
                                                           "--max-tokens", "40", "--poll", "0.5", "--stop-file", str(stop), *data])],
                               cwd=os.getcwd())
        extra = ["--dp-world", str(ranks), "--dp-dir", str(q / "dp"), "--dp-timeout", "600"] if ranks > 1 else []
        trs = [subprocess.Popen(py + [tr_code, json.dumps(train + ["--out", str(q / f"out{r}"), "--steps", "3", "--seed", str(100 + r),
                                                                    "--sync-path", str(q / f"sync{r}.safetensors"), "--async-queue", str(q),
                                                                    *extra, *(["--dp-rank", str(r)] if ranks > 1 else [])])],
                                cwd=os.getcwd()) for r in range(ranks)]
        rc = [t.wait(timeout=1200) for t in trs]
        time.sleep(2)
        stop.write_text("")
        gen.wait(timeout=300)
        return q, rc

    # 1. one trainer
    q, rc = run("one", 1)
    assert rc == [0], rc
    latest = json.loads((q / "weights" / "latest.json").read_text())
    logs = [json.loads(x) for x in (q / "out0" / "rl_log.jsonl").read_text().splitlines()]
    claimed = sorted((q / "claimed" / "rank0").rglob("*.json"))
    versions = sorted({json.loads(f.read_text())[0]["version"] for f in claimed})
    print(json.dumps({"latest": latest["version"], "steps": [r["step"] for r in logs], "async": [r.get("async") for r in logs],
                      "claimed": len(claimed), "versions_seen": versions}))
    assert latest["version"] == 3 and [r["step"] for r in logs] == [1, 2, 3]
    assert all(r["async"]["informative"] == 3 and r["async"]["groups"] >= 3 for r in logs) and len(claimed) >= 9
    assert (q / "cooldown.json").exists()
    # 2. two DP ranks on one queue
    q, rc = run("dp", 2)
    assert rc == [0, 0], rc
    names = [f.name for r in (0, 1) for f in (q / "claimed" / f"rank{r}").rglob("*.json")]
    assert len(names) == len(set(names)), "a group was claimed twice"
    a0 = (q / "out0" / "adapter_step3" / "adapter.safetensors").read_bytes()
    a1 = (q / "out1" / "adapter_step3" / "adapter.safetensors").read_bytes()
    print(json.dumps({"dp_claimed": len(names), "dp_adapters_identical": a0 == a1}))
    assert a0 == a1
    srv.shutdown()
    print("fn_rl async test OK", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
