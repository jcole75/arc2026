"""Son 1-Nov: the P2P all-reduce gate (ARC2_FNX_P2P_GATE=rs, p2p_comm.py) against no gate on one box, one point
(64 lanes x 45k). Was: a per-kernel-family profile of the entry's serving config
before building more kernels. The v2 stack (arc2fnx-e60h-v2-1029's env: FP8 indexer, KV block 1280, compact rejection,
GDN replay 8, gdn_spec_private, state slots 96) on keep256_reap without skip-4 (the RL entries serve it so) and with
the server-side stop bias -3. fnx_acc's KPROF: 64 synthetic lanes at ~30k and ~60k prompt depth, a 60 s decode-only
tok/s window, then vLLM's torch profiler for 16 steps on every rank. Compare with arc2fnx-kprof2-1029 (r64, skip-4,
64 x 39k: 92 ms per step, P2P sums 18 ms of it, 12 ms of that waiting on the peer).
Run from D:/codex-work/arc2026 with ARC2JOBS_KEY set.  DRY=1 prints the env."""
import json
import os
import subprocess
import sys

SCRATCH = os.path.dirname(os.path.abspath(__file__))
BUNDLE = r"D:/codex-work/arc2-vllm-fnx/jobs/fnx_tail_ab/_bundle_p2pgate"
V2 = json.load(open(os.path.join(SCRATCH, "v2_arms_env.json")))["arc2fnx-e60h-v2-1029"]
NS = V2["FNX_ACC_ARMS"].replace("int8-skip4-fuse-", "int8-")
env = {k: v for k, v in V2.items() if k not in ("FNX_ACC_WINDOW_MINUTES", "FNX_ACC_CLIENT_EXTRA", "FNX_ACC_PANEL")}
env.update({
    "FNX_ACC_ARMS": NS + "," + NS.replace("-p2p-", "-p2p-gate-"),
    "FNX_ACC_SERVER_ENV": V2["FNX_ACC_SERVER_ENV"] + ",ARC2_FNX_LOGIT_BIAS=248046:-3;248044:-3",
    "FNX_ACC_KPROF": "64:45000:4000:16",
    "BUDGET_SECONDS": "9000",
})
assert "skip" not in env["FNX_ACC_ARMS"] and env["FNX_ACC_ARMS"].count("-gate-") == 1
key = "arc2fnx-kprof-p2pgate-1101"
cmd = [sys.executable, "-I", "tools/arc2jobs/boxjobs.py", "submit-box", "--client-key", key, "--dir", BUNDLE,
       "--entry", "run.sh", "--hours", "2.5", "--network", "--prefer-us"]
for k, v in env.items():
    cmd += ["--env", f"{k}={v}"]
if os.environ.get("DRY"):
    print(json.dumps(env, indent=1))
    sys.exit()
r = subprocess.run(cmd, capture_output=True, text=True)
print(key, (r.stdout + r.stderr).strip().splitlines()[-1])
