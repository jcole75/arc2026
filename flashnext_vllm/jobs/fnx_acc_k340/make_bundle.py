#!/usr/bin/env python3
"""Assemble the flat upload folder for the keep-340 Flash-Next accuracy box: jobs/fnx_acc_k340/_bundle/ (gitignored).

Everything fnx_dp2's bundle has (server, prune, requant, plugin and entry-point wheels), plus fnx_acc.py, Jack's client
and prompt (unchanged, from his repo), the public eval challenges, his targets30 panel and holdout30 list. No solutions."""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# jcole75/arc2026: the repo this tree sits in as flashnext_vllm/, else $ARC2026_DIR, else Son's checkout
JACK = Path(os.environ.get("ARC2026_DIR") or (ROOT.parent if (ROOT.parent / "scripts/direct_arm.py").exists()
                                              else r"D:\codex-work\arc2026"))

spec = importlib.util.spec_from_file_location("dp2_bundle", ROOT / "jobs/fnx_dp2/make_bundle.py")
dp2_bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp2_bundle)

FILES = {**dp2_bundle.FILES,
         "fnx_acc.py": ROOT / "jobs/fnx_acc_k340/fnx_acc.py",
         "run.sh": ROOT / "jobs/fnx_acc_k340/run.sh",
         "targets30.json": JACK / "flashnext_vllm/jobs/fnx_acc/targets30.json",
         "direct_arm.py": JACK / "scripts/direct_arm.py",
         "arcprize_system_prompt.txt": JACK / "scripts/arcprize_system_prompt.txt",
         "arc-agi-2_evaluation_challenges.json": JACK / "data/arc-agi-2_evaluation_challenges.json",
         "arc2_holdout30_task_ids.json": JACK / "data/arc2_holdout30_task_ids.json"}
FILES.pop("arc-agi-2_training_challenges.json", None)  # the replay prompts; this job doesn't replay
# k8bench's W8A16 tile table for the -mix arms (lev-d's, with the HC down shape)
W8_TABLE = Path(os.environ.get("FNX_ACC_W8_TABLE", ROOT / "out/lev-d-1022-final/k8bench/w8a16_configs.json"))
if W8_TABLE.exists():
    FILES["w8a16_configs.json"] = W8_TABLE
# -rep arms (a MoE-repaired checkpoint, jobs/fnx_repair): its mask and patch, only when given at bundle time
FILES["patch_tensors.py"] = ROOT / "arc2vllm/patch_tensors.py"
# -pause arms run vLLM's real scheduler on CPU against the plugin before serving
FILES["check_pause_in_place.py"] = ROOT / "jobs/fnx_preempt/check_pause_in_place.py"
FILES["check_preempt_policy.py"] = ROOT / "jobs/fnx_preempt/check_preempt_policy.py"
# -fuse arms check the Triton refill against the torch rule (keep 1..6) on GPU 0 before serving
FILES["skipfuse_check.py"] = ROOT / "jobs/fnx_int8k/skipfuse_check.py"
FILES["placement_keep340_tau.json"] = ROOT / "jobs/fnx_int8k/placement_keep340_tau.json"  # -pl (make_placement.py)
REPAIR = {k: os.environ.get(k) for k in ("FNX_ACC_REPAIR_MASK_SRC", "FNX_ACC_REPAIR_PATCH_SRC")}
if any(REPAIR.values()):
    if not all(REPAIR.values()):
        raise SystemExit("-rep needs both FNX_ACC_REPAIR_MASK_SRC and FNX_ACC_REPAIR_PATCH_SRC")
    FILES[Path(REPAIR["FNX_ACC_REPAIR_MASK_SRC"]).name] = Path(REPAIR["FNX_ACC_REPAIR_MASK_SRC"])
    FILES["repair_patch.safetensors"] = Path(REPAIR["FNX_ACC_REPAIR_PATCH_SRC"])


def main():
    out = ROOT / "jobs/fnx_acc_k340/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF (the prompt file stays byte-exact)
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    dp2_bundle.wheel(ROOT / "fnx/plugins", out, extra=["arc2_fnx_plugins/dp_tp_moe.py", "arc2_fnx_plugins/oom_margin.py",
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
                                                     "arc2_fnx_plugins/hada_pad.py",
                                                     "arc2_fnx_plugins/gdn_fakequant.py",
                                                     "arc2_fnx_plugins/gdn_int8.py",
                                                     "arc2_fnx_plugins/compact_reject.py",
                                                     "arc2_fnx_plugins/gdn_replay.py"])
    dp2_bundle.wheel(ROOT / "jobs/fnx_dp2/dptp_entry", out, extra=["pyproject.toml"])
    for whl in sorted(out.glob("*.whl")):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    if any("solution" in n for n in manifest):
        raise SystemExit("solutions must not go to the box")
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")
    if any(REPAIR.values()):
        print(f"-rep arms: --env FNX_ACC_REPAIR_MASK={Path(REPAIR['FNX_ACC_REPAIR_MASK_SRC']).name} "
              "--env FNX_ACC_REPAIR_PATCH=repair_patch.safetensors")


if __name__ == "__main__":
    main()
