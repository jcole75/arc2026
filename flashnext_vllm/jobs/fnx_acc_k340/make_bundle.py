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
         "arc2_holdout30_task_ids.json": JACK / "data/arc2_holdout30_task_ids.json",
         "keep320_reapsum_tau.json": ROOT / "masks/reap_arc2/keep320_reapsum_tau.json",  # FNX_K340_MASK (10-23)
         "keep256_reapsum_tau.json": ROOT / "masks/reap_arc2/keep256_reapsum_tau.json"}
FILES.pop("arc-agi-2_training_challenges.json", None)  # the replay prompts; this job doesn't replay


def main():
    out = ROOT / "jobs/fnx_acc_k340/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for f in sorted((ROOT / "jobs/fnx_acc_k340/harness").glob("*")):  # harness search: flat h_<name> files
        FILES["h_" + f.name] = f
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF (the prompt file stays byte-exact)
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    dp2_bundle.wheel(ROOT / "fnx/plugins", out, extra=["arc2_fnx_plugins/dp_tp_moe.py", "arc2_fnx_plugins/oom_margin.py"])
    dp2_bundle.wheel(ROOT / "jobs/fnx_dp2/dptp_entry", out, extra=["pyproject.toml"])
    for whl in sorted(out.glob("*.whl")):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    if any("solution" in n for n in manifest):
        raise SystemExit("solutions must not go to the box")
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB")


if __name__ == "__main__":
    main()
