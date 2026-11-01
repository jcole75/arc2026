"""Son 1-Nov ("do all the final lossless increase possible"): state reload on the v2 stack (host_tier's V2 layouts:
saves canonicalised in place, GDN replay buffers flushed into column 0, state_slots' private rows in an extra host slot)
plus ARC2_FNX_NO_STOP_DRAFT (the greedy MTP drafter never proposes <|im_end|> / <|endoftext|>, so a stopped turn's
state can be saved). Bundle _bundle_v2reload (the reload client as direct_arm.py, the tree's fnx_acc with the reload
smoke). Arms on the v2 eval60 env (arc2fnx-e60h-v2-1029's), host tier 16 GiB per engine:
  nsg  no follow-up second guess, seed 20261101: against arc2fnx-e60h-v2nosg-r2-1101 (same seed, no reload)
  sg   second guesses on (the original v2 arm, seed 20261021): against arc2fnx-e60h-v2od-1029 (50.0, 823 / 885)
Run from D:/codex-work/arc2026 with ARC2JOBS_KEY set.  DRY=1 prints the env differences."""
import json
import os
import subprocess
import sys

SCRATCH = os.path.dirname(os.path.abspath(__file__))
BUNDLE = r"D:/codex-work/arc2-vllm-fnx/jobs/fnx_tail_ab/_bundle_v2reload"
V2 = json.load(open(os.path.join(SCRATCH, "v2_arms_env.json")))["arc2fnx-e60h-v2-1029"]
SERVER = V2["FNX_ACC_SERVER_ENV"] + ",ARC2_FNX_HOST_TIER=16,ARC2_FNX_STATE_RELOAD=1,ARC2_FNX_NO_STOP_DRAFT=248046,248044"
ARMS = {"nsg": ("arc2fnx-e60h-v2nsgreload-1101", {"FNX_ACC_SECOND_GUESS": "0", "FNX_ACC_SERVER_ENV": SERVER,
                                                  "FNX_ACC_CLIENT_EXTRA": V2["FNX_ACC_CLIENT_EXTRA"]
                                                  + " --state-reload --seed-base 20261101"}),
        "sg": ("arc2fnx-e60h-v2sgreload-1101", {"FNX_ACC_SERVER_ENV": SERVER,
                                                "FNX_ACC_CLIENT_EXTRA": V2["FNX_ACC_CLIENT_EXTRA"] + " --state-reload"})}
for name in sys.argv[1:] or list(ARMS):
    key, extra = ARMS[name]
    env = {**V2, **extra}
    cmd = [sys.executable, "-I", "tools/arc2jobs/boxjobs.py", "submit-box", "--client-key", key, "--dir", BUNDLE,
           "--entry", "run.sh", "--hours", "3.25", "--network", "--prefer-us"]
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    if os.environ.get("DRY"):
        print(key, {k: v for k, v in env.items() if V2.get(k) != v})
        continue
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(key, (r.stdout + r.stderr).strip().splitlines()[-1])
