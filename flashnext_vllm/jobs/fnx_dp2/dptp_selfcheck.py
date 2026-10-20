#!/usr/bin/env python3
"""Box-side check of arc2_fnx_plugins.dp_tp_moe against the installed vLLM 0.30 (no GPU work, a few seconds).

For each mode, in a fresh interpreter: stock use_sequence_parallel_moe is True for DP2 x TP2 + EP with the
allgather_reducescatter backend (the diagnosis), the plugin is discoverable through vllm.general_plugins, and after
vLLM's own plugin loader runs the property / constructors are patched as intended (and the oom_margin probe wraps the
QSA indexer's _prefill_logits).
Prints one JSON line per mode and a final SELFCHECK line; exit code 0 only if every check passed.
"""
import json
import os
import subprocess
import sys

CASE = r'''
import json, os, types
from importlib.metadata import entry_points
from vllm.config.parallel import ParallelConfig
from vllm.model_executor.models import qwen3_next
from vllm.models.qwen4_exp.nvidia import model as model_mod

def ns(dp, tp, ep=True, backend="allgather_reducescatter"):
    return types.SimpleNamespace(data_parallel_size=dp, tensor_parallel_size=tp, enable_expert_parallel=ep,
                                 all2all_backend=backend)

prop = ParallelConfig.__dict__["use_sequence_parallel_moe"]
res = {"mode": os.environ.get("ARC2_FNX_DPTP_MOE")}
res["stock_dp2tp2"] = prop.fget(ns(2, 2))
res["stock_tp4"] = prop.fget(ns(1, 4))
res["stock_dp4"] = prop.fget(ns(4, 1))
res["entry_points"] = sorted(e.value for e in entry_points(group="vllm.general_plugins"))
from vllm.plugins import load_general_plugins
load_general_plugins()
prop = ParallelConfig.__dict__["use_sequence_parallel_moe"]
res["after_dp2tp2"] = prop.fget(ns(2, 2))
res["after_tp4"] = prop.fget(ns(1, 4))
res["decoder_wrapped"] = hasattr(model_mod.Qwen4ExpDecoderLayer.__init__, "__wrapped__")
res["moe_wrapped"] = hasattr(qwen3_next.Qwen3NextSparseMoeBlock.__init__, "__wrapped__")
from arc2_fnx_plugins import dp_tp_moe
res["installed"] = dp_tp_moe._STATE["mode"]
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qi
res["margin_probe"] = getattr(qi._prefill_logits, "__module__", "") == "arc2_fnx_plugins.oom_margin"
print("CASE " + json.dumps(res))
'''


def main():
    ok = True
    for mode in ("sp", "dp"):
        env = dict(os.environ, ARC2_FNX_DPTP_MOE=mode, ARC2_FNX_OOM_MARGIN="/tmp/arc2/selfcheck_margin")
        r = subprocess.run([sys.executable, "-c", CASE], capture_output=True, text=True, env=env, timeout=600)
        line = next((l for l in r.stdout.splitlines() if l.startswith("CASE ")), None)
        if not line:
            print(json.dumps({"mode": mode, "error": (r.stdout + r.stderr)[-2000:]}))
            ok = False
            continue
        res = json.loads(line[5:])
        checks = {
            "diagnosis": res["stock_dp2tp2"] is True and res["stock_tp4"] is False and res["stock_dp4"] is False,
            "discoverable": "arc2_fnx_plugins.dp_tp_moe:register" in res["entry_points"],
            "installed": res["installed"] == mode,
            "flag": res["after_dp2tp2"] is (mode == "sp") and res["after_tp4"] is False,
            "guards": res["decoder_wrapped"] == res["moe_wrapped"] == (mode == "sp"),
            "margin_probe": res["margin_probe"] is True,
        }
        res["checks"] = checks
        ok &= all(checks.values())
        print(json.dumps(res))
    print("SELFCHECK", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
