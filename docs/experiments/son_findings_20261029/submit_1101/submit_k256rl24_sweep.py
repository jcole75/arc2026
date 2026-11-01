"""Son 1-Nov (via the orchestrator): "try reloading + no follow-up second guess on our best checkpoints provided by
Jack, at 98k, 120k, 150k, 210k and 260k". Checkpoint: Jack's keep256 RL step 24 (his ledger's best: holdout28 x3
27.5 vs base 23.5), from his prebuilt overlay (jcole75/arc2fnx-k256rl-overlay-build: keep256_reap prune, the step-24
merge with its 156-tensor receipt, q8lmhcd requant), its 1,335 final tensors written over this harness's own
keep256_reap q8lmhcd checkpoint (FNX_ACC_FINAL_OVERLAY; upload mounted at /kaggle/input/ovl). v2 stack, no skip-4,
server stop bias -3, util 0.96, eval60, entry client, T 0.6, no follow-up second guess, 64 lanes, MTP-1, seed
20261101, 125-min window. Reload arms: host tier 24 GiB per engine, state reload (saves kept 2 h for tail resumes),
no stop-token drafts, client --state-reload (first passes stop at the soft cap on the server, then continue in place
from the save or resume from it in the tail). Control c98: the same at 98k with reload off.
Contexts are multiples of the 1280-token KV block; 261,120 is the largest under the model's 262,144 positions.
Run from D:/codex-work/arc2026 with ARC2JOBS_KEY set.  DRY=1 prints the env differences."""
import json
import os
import subprocess
import sys

SCRATCH = os.path.dirname(os.path.abspath(__file__))
BUNDLE = r"D:/codex-work/arc2-vllm-fnx/jobs/fnx_tail_ab/_bundle_k256rl24"
UPLOAD = "u20261101172909a2d18f49"  # D:/codex-work/_dl/k256rl24_upload: overlay-00001-of-00001.safetensors (4.04 GB)
V2 = json.load(open(os.path.join(SCRATCH, "v2_arms_env.json")))["arc2fnx-e60h-v2-1029"]
NS = V2["FNX_ACC_ARMS"].replace("int8-skip4-fuse-", "int8-")
assert "skip" not in NS and NS.endswith("-slots")
BIAS = ",ARC2_FNX_LOGIT_BIAS=248046:-3;248044:-3"
# 16 GiB: 24 OOM-killed the workers at the tier allocation (r150 -1101: two private PLE copies ~102 GB + 51.5 GB pinned
# on a 188 GB box with no swap); 16 is what v1reload ran and what the Kaggle reload entry uses
RELOAD = (",ARC2_FNX_HOST_TIER=16,ARC2_FNX_STATE_RELOAD=1,ARC2_FNX_STATE_RELOAD_TTL=7200"
          ",ARC2_FNX_NO_STOP_DRAFT=248046,248044")


def arm(ctx, reload):
    extra = V2["FNX_ACC_CLIENT_EXTRA"]
    assert "--tail-resume-total 98304" in extra
    extra = extra.replace("--tail-resume-total 98304", f"--tail-resume-total {ctx}") + " --seed-base 20261101"
    env = {"FNX_ACC_SECOND_GUESS": "0", "FNX_ACC_ARMS": NS + ("" if ctx == 98304 else f"-ctx{ctx}"),
           "FNX_ACC_SERVER_ENV": V2["FNX_ACC_SERVER_ENV"] + BIAS + (RELOAD if reload else ""),
           "FNX_ACC_CLIENT_EXTRA": extra + (" --state-reload" if reload else ""),
           "FNX_ACC_FINAL_OVERLAY": "/kaggle/input/ovl/overlay-00001-of-00001.safetensors",
           "FNX_ACC_FINAL_OVERLAY_TENSORS": "1335", "FNX_ACC_UTIL": "0.96"}
    return env


ARMS = {"r98": ("arc2fnx-e60h-k256rl24-r98b-1101", arm(98304, True)),
        "r120": ("arc2fnx-e60h-k256rl24-r120b-1101", arm(122880, True)),
        "r150": ("arc2fnx-e60h-k256rl24-r150b-1101", arm(153600, True)),
        "r210": ("arc2fnx-e60h-k256rl24-r210b-1101", arm(215040, True)),
        "r261": ("arc2fnx-e60h-k256rl24-r261b-1101", arm(261120, True)),
        "c98": ("arc2fnx-e60h-k256rl24-c98-1101", arm(98304, False))}
# 1-Nov 2:50 PM ET: the P2P gate won its same-box A/B (+16.5% decode tok/s, bit-equal checks): the candidate final
# config, step 24 + reload + gate at 98k, against r98b (reload, no gate) and c98 (neither)
ARMS["g98"] = ("arc2fnx-e60h-k256rl24-r98g-1101", {**arm(98304, True), "FNX_ACC_ARMS": NS.replace("-p2p-", "-p2p-gate-")})
assert ARMS["g98"][1]["FNX_ACC_ARMS"].count("-gate-") == 1
ON_DEMAND = {"r98"}  # (Lattice decides the final entry on r98 vs c98 at ~5 PM CST: no Spot wait for it)
for name in sys.argv[1:] or list(ARMS):
    key, extra = ARMS[name]
    env = {**V2, **extra}
    cmd = [sys.executable, "-I", "tools/arc2jobs/boxjobs.py", "submit-box", "--client-key", key, "--dir", BUNDLE,
           "--entry", "run.sh", "--hours", "3.5", "--network", "--prefer-us", "--mount", f"ovl={UPLOAD}"] + (["--on-demand"] if name in ON_DEMAND else [])
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    if os.environ.get("DRY"):
        print(key, json.dumps({k: v for k, v in env.items() if V2.get(k) != v}))
        continue
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(key, (r.stdout + r.stderr).strip().splitlines()[-1])
