#!/usr/bin/env python3
"""Upload folder for the eval60 tail A/B (Son, 22-Oct): the fnx_acc_k340 accuracy box with Jack's newest client.

Same files as jobs/fnx_acc_k340/make_bundle.py except:
  direct_arm.py         jobs/fnx_tail_ab/direct_arm.py: Jack's origin/dev client (--tail-pass, --tail-priority tiered,
                        8c544531) plus --adaptive-cap (stream; cut at the soft cap only while fresh main jobs wait;
                        answer forced at the context limit by the server's thinking budget)
  eval60_task_ids.json  the fixed 60-task half of eval120 (FNX_ACC_PANEL=eval60)
  keep340_reap.json     keep340_tau's per-layer counts, experts re-ranked by REAP (masks/repair/keep340_reap.json),
                        for the mask-only -rep arm (FNX_ACC_REPAIR_MASK=keep340_reap.json)
Writes jobs/fnx_tail_ab/_bundle/ (gitignored). No solutions.
FNX_TAIL_CLIENT=<direct_arm.py> ships that client instead (23-Oct: the s56 Kaggle notebook's own direct_arm.py, so a
box runs exactly the client the entry ships) into FNX_TAIL_OUT (default _bundle).

  python jobs/fnx_tail_ab/make_bundle.py
"""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("acc_bundle", ROOT / "jobs/fnx_acc_k340/make_bundle.py")
acc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acc)

FILES = {**acc.FILES,
         "direct_arm.py": Path(os.environ.get("FNX_TAIL_CLIENT") or HERE / "direct_arm.py"),
         "eval60_task_ids.json": ROOT / "jobs/fnx_acc_k340/eval60_task_ids.json",
         "keep340_reap.json": ROOT / "masks/repair/keep340_reap.json",
         "keep256_reap.json": ROOT / "masks/repair/keep256_reap.json",
         "code_verify.py": HERE / "code_verify.py",
         "prof_k8.py": ROOT / "jobs/fnx_int8k/prof_k8.py"}  # FNX_ACC_KPROF's family table


def main():
    out = HERE / os.environ.get("FNX_TAIL_OUT", "_bundle")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = Path(src).read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    acc.dp2_bundle.wheel(ROOT / "fnx/plugins", out, extra=["arc2_fnx_plugins/dp_tp_moe.py", "arc2_fnx_plugins/oom_margin.py",
                                                         "arc2_fnx_plugins/w8a16.py", "arc2_fnx_plugins/logits_topk.py",
                                                         "arc2_fnx_plugins/pause_in_place.py",
                                                         "arc2_fnx_plugins/p2p_comm.py",
                                                         "arc2_fnx_plugins/qsa_decode_tune.py",
                                                         "arc2_fnx_plugins/route_fused.py",
                                                         "arc2_fnx_plugins/hc_down_fused.py",
                                                         "arc2_fnx_plugins/expert_placement.py",
                                                         "arc2_fnx_plugins/kv_block.py",
                                                         "arc2_fnx_plugins/indexer_shard.py",
                                                         "arc2_fnx_plugins/fault_probe.py",
                                                         "arc2_fnx_plugins/qsa_sparse_tune.py",
                                                         "arc2_fnx_plugins/compact_sample.py",
                                                         "arc2_fnx_plugins/hc_upmix.py",
                                                         "arc2_fnx_plugins/hada_pad.py",
                                                         "arc2_fnx_plugins/kv_roll.py",
                                                         "arc2_fnx_plugins/state_slots.py",
                                                         "arc2_fnx_plugins/qsa_select_probe.py",
                                                         "arc2_fnx_plugins/compact_reject.py",
                                                         "arc2_fnx_plugins/gdn_replay.py",
                                                         "arc2_fnx_plugins/gdn_spec_private.py",
                                                         "arc2_fnx_plugins/host_tier.py"])
    acc.dp2_bundle.wheel(ROOT / "jobs/fnx_dp2/dptp_entry", out, extra=["pyproject.toml"])
    for whl in sorted(out.glob("*.whl")):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    if any("solution" in n for n in manifest):
        raise SystemExit("solutions must not go to the box")
    if b"--adaptive-cap" not in (out / "direct_arm.py").read_bytes() or b"--tail-pass" not in (out / "direct_arm.py").read_bytes():
        raise SystemExit("direct_arm.py lacks the tail pass or the adaptive cap")
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
