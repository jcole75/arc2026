"""Son 1-Nov ("try 150k, 180k, 210k, 260k ... do a rerun to help out confirming the gains"): v2 without the follow-up
second guess (arc2fnx-e60h-v2nosg-1031's env), eval60, 64 lanes, 125-min window, at more contexts, plus reruns of 98k
and 120k. All four take a new seed base (20261101), so the reruns are independent of the 31-Oct pair.
Contexts are multiples of the 1280-token KV block, under the model's 262,144 positions. In this window an output
started at minute 0 generates at most ~140k tokens (~19 tok/s per lane), so 180k and 210k would behave like 261k.
Run from D:/codex-work/arc2026 with ARC2JOBS_KEY set.  DRY=1 prints the env differences."""
import json
import os
import subprocess
import sys

SCRATCH = os.path.dirname(os.path.abspath(__file__))
BUNDLE = r"D:/codex-work/arc2-vllm-fnx/jobs/fnx_tail_ab/_bundle_k192rl2"
V2 = json.load(open(os.path.join(SCRATCH, "v2_arms_env.json")))["arc2fnx-e60h-v2-1029"]
SEED = "--seed-base 20261101"


def arm(ctx):
    extra = V2["FNX_ACC_CLIENT_EXTRA"]
    assert "--tail-resume-total 98304" in extra
    env = {"FNX_ACC_SECOND_GUESS": "0", "FNX_ACC_CLIENT_EXTRA": extra.replace(
        "--tail-resume-total 98304", f"--tail-resume-total {ctx}") + " " + SEED}
    if ctx != 98304:
        env["FNX_ACC_ARMS"] = V2["FNX_ACC_ARMS"] + f"-ctx{ctx}"
    return env


ARMS = {"r98": ("arc2fnx-e60h-v2nosg-r2-1101", arm(98304)),
        "r120": ("arc2fnx-e60h-v2nosg120-r2-1101", arm(122880)),
        "c150": ("arc2fnx-e60h-v2nosg150-1101", arm(153600)),
        "c261": ("arc2fnx-e60h-v2nosg261-1101", arm(261120))}
for name in sys.argv[1:] or list(ARMS):
    key, extra = ARMS[name]
    env = {**V2, **extra}
    cmd = [sys.executable, "-I", "tools/arc2jobs/boxjobs.py", "submit-box", "--client-key", key, "--dir", BUNDLE,
           "--entry", "run.sh", "--hours", "3.25", "--network", "--prefer-us"]
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    if os.environ.get("DRY"):
        print(key, json.dumps(extra))
        continue
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(key, (r.stdout + r.stderr).strip().splitlines()[-1])
