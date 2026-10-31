"""CPU test of fn_rl.py's data-parallel mode (2026-10-31: one adapter trained on 8 GPUs, not 8 copies).

Two ranks with different --seed (different task draws) share one --dp-dir against the pure fake server of test_fn_rl_resume.
1. After every step both ranks hold bitwise-identical adapters and AdamW state (same start + same averaged grads);
2. each step's rl_log "dp" record has weight_total = the sum of both ranks' local token weights, and members [0, 1];
3. the averaged update differs from either rank's solo update (the average really mixes the two batches);
4. a relaunched rank that lost its newest step takes rank 0's with --dp-sync-from.

    cd <staging with scripts/router_kd> && python -m scripts.router_kd.test_fn_rl_dp
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import HTTPServer
from pathlib import Path

import torch

from scripts.router_kd import fn_rl
from scripts.router_kd import tiny
from scripts.router_kd.test_albucino_tiny import albucino_layout
from scripts.router_kd.test_fn_rl_resume import DIRECT_ARM, Pure


def main() -> int:
    torch.use_deterministic_algorithms(True)
    tmp = Path(tempfile.mkdtemp())
    info = tiny.write_checkpoint(tmp / "ck")
    lay = albucino_layout(info, tmp / "albucino")
    cfg_dir = tmp / "ck" / "config"
    Pure.vocab = info["config"].text_config.vocab_size
    srv = HTTPServer(("127.0.0.1", 0), Pure)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chal = {f"t{i}": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[i]]}]} for i in range(8)}
    (tmp / "ch.json").write_text(json.dumps(chal))
    (tmp / "sol.json").write_text(json.dumps({t: [[[1]]] for t in chal}))
    (tmp / "pool.json").write_text(json.dumps(list(chal)))
    (tmp / "hold.json").write_text(json.dumps({"task_ids": ["zz"]}))
    (tmp / "tpl.txt").write_text("{training_examples}\n{test_input}\nYour response:")
    common = ["--config", str(cfg_dir), "--dense", str(lay["albucino"]), "--experts", "dense", "--device", "cpu", "--no-vision",
              "--kernels", "torch", "--server", f"http://127.0.0.1:{srv.server_port}", "--challenges", str(tmp / "ch.json"),
              "--solutions", str(tmp / "sol.json"), "--template", str(tmp / "tpl.txt"), "--direct-arm", str(DIRECT_ARM),
              "--r", "4", "--alpha", "8", "--lr", "1e-2", "--n", "4", "--tasks-per-step", "3", "--max-window", "16", "--margin", "4",
              "--chunk", "32", "--max-tokens", "40", "--reward-mode", "correct_len", "--train-groups", "mixed",
              "--len-soft-start", "20", "--len-penalty", "0.5", "--cap-penalty", "0.5", "--pg-tokens", "headtail",
              "--pg-max-tokens", "12", "--pg-head-tokens", "4", "--early-stop-step", "0", "--rollout-seed",
              "--outputs", str(tmp / "pool.json"), "--holdout", str(tmp / "hold.json")]
    dpd = tmp / "dp"

    def rank(r: int, out: Path, steps: int, extra=()):   # one process per rank, as on the GPUs (threads would share torch's RNG)
        argv = common + ["--out", str(out), "--steps", str(steps), "--seed", str(100 + r),
                         "--sync-path", str(tmp / f"sync{r}" / "m.safetensors"), "--dp-world", "2", "--dp-rank", str(r),
                         "--dp-dir", str(dpd), "--dp-timeout", "600", *extra]
        code = ("import json, sys, torch; torch.use_deterministic_algorithms(True); from scripts.router_kd import fn_rl; "
                "sys.exit(fn_rl.main(json.loads(sys.argv[1])))")
        return subprocess.Popen([sys.executable, "-c", code, json.dumps(argv)], cwd=os.getcwd())

    outs = [tmp / "r0", tmp / "r1"]
    procs = [rank(r, outs[r], 3) for r in range(2)]
    rc = [p_.wait() for p_ in procs]
    assert rc == [0, 0], rc
    bad = []
    for j in range(1, 4):
        a, b = outs[0] / f"adapter_step{j}", outs[1] / f"adapter_step{j}"
        if (a / "adapter.safetensors").read_bytes() != (b / "adapter.safetensors").read_bytes():
            bad.append(f"step {j} adapter")
        oa, ob = torch.load(a / "optimizer.pt"), torch.load(b / "optimizer.pt")
        if any(not torch.equal(t, ob["state"][i][n]) for i, st in oa["state"].items() for n, t in st.items()):
            bad.append(f"step {j} optimizer")
    logs = [[json.loads(x) for x in (o / "rl_log.jsonl").read_text().splitlines()] for o in outs]
    wsum = [(x["dp"]["weight_total"], x["dp"]["local"] + y["dp"]["local"]) for x, y in zip(*logs)]
    members = [json.loads((dpd / f"step{j}" / "members.json").read_text())["members"] for j in range(1, 4) if (dpd / f"step{j}").exists()]
    groups_differ = (outs[0] / "adapter_step1" / "groups.jsonl").read_text() != (outs[1] / "adapter_step1" / "groups.jsonl").read_text()
    # 3. rank 0 alone (no DP) from the same start takes a different first update than the averaged one
    solo = tmp / "solo"
    assert fn_rl.main(common + ["--out", str(solo), "--steps", "1", "--seed", "100", "--sync-path", str(tmp / "syncs" / "m.safetensors")]) == 0
    mixed = (solo / "adapter_step1" / "adapter.safetensors").read_bytes() != (outs[0] / "adapter_step1" / "adapter.safetensors").read_bytes()
    # 4. rank 1 loses step 3 (crash before its save), relaunches with --dp-sync-from rank 0's out: takes rank 0's step 3
    shutil.rmtree(outs[1] / "adapter_step3")
    assert rank(1, outs[1], 3, ["--dp-sync-from", str(outs[0])]).wait() == 0
    rejoin = (outs[1] / "adapter_step3" / "adapter.safetensors").read_bytes() == (outs[0] / "adapter_step3" / "adapter.safetensors").read_bytes()
    print(json.dumps({"rank_diffs": bad, "weight_total_vs_sum": wsum, "members": members, "rank_draws_differ": groups_differ,
                      "dp_update_differs_from_solo": mixed, "rejoin_identical": rejoin}))
    assert not bad and all(abs(x - y) < 1e-9 for x, y in wsum) and all(m == [0, 1] for m in members)
    assert groups_differ and mixed and rejoin
    srv.shutdown()
    print("fn_rl dp test OK", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
