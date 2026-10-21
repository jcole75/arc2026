#!/usr/bin/env python3
"""Assemble the flat upload folder for the preemption-policy job: jobs/fnx_preempt/_bundle/ (gitignored).

fnx_hostkv's bundle (lanes / boot / quality helpers, pruner, requant, Jack's direct_arm client with his admission patch,
eval challenges, the first 30 dev40 targets, the keep-384 mask) without its own scripts and the held-out traces, plus
fnx_preempt.py and check_preempt_policy.py. The plugin wheel is built from a copy of fnx/plugins whose register() also
wires ARC2_FNX_EMBED_HOST, ARC2_FNX_PREEMPT_LOG and ARC2_FNX_PREEMPT_POLICY when the shared __init__.py does not yet.
Before building, the stub test runs against that copy. Usage: make_bundle.py
"""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(r"D:\codex-work\_tmp\fnx_preempt_build")
spec = importlib.util.spec_from_file_location("hostkv_bundle", ROOT / "jobs/fnx_hostkv/make_bundle.py")
hostkv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hostkv)
FILES = {k: v for k, v in hostkv.FILES.items() if k not in ("fnx_hostkv.py", "check_embed_host.py", "run.sh")}
FILES.update({
    "fnx_preempt.py": ROOT / "jobs/fnx_preempt/fnx_preempt.py",
    "check_preempt_policy.py": ROOT / "jobs/fnx_preempt/check_preempt_policy.py",
    "run.sh": ROOT / "jobs/fnx_preempt/run.sh",
})
REGISTER = '''    if os.environ.get("ARC2_FNX_PREEMPT_POLICY"):
        from .preempt_policy import install as install_preempt_policy

        install_preempt_policy(os.environ["ARC2_FNX_PREEMPT_POLICY"])
'''


def plugin_wheel(out: Path) -> str:
    src = WORK / "plugins"
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(ROOT / "fnx/plugins", src, ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__",
                                                                              "tests"))
    init = src / "arc2_fnx_plugins/__init__.py"
    text = init.read_text()
    notes = []
    if "embed_host" not in text:
        text = text.rstrip("\n") + "\n" + hostkv.REGISTER
        notes.append("embed_host / preempt_log")
    if "preempt_policy" not in text:
        text = text.rstrip("\n") + "\n" + REGISTER
        notes.append("preempt_policy")
    init.write_text(text)
    test = ROOT / "fnx/plugins/tests/test_stub_preempt_policy.py"
    subprocess.run([sys.executable, str(test), str(src)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(src)], check=True)
    return "shared register()" if not notes else "register() lines appended by make_bundle: " + ", ".join(notes)


def main():
    out = ROOT / "jobs/fnx_preempt/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    patch = hostkv.quality.JACK / "scripts/patch_direct_admission.py"  # Jack's KV-aware admission, as the quality job
    subprocess.run([sys.executable, str(patch), str(FILES["direct_arm.py"]), str(out / "direct_arm.py")], check=True)
    manifest["direct_arm.py"] = hashlib.sha256((out / "direct_arm.py").read_bytes()).hexdigest()
    dev30 = json.loads(hostkv.quality.DEV40.read_text())[:30]
    (out / "dev30_eval120_armE.json").write_text(json.dumps(dev30) + "\n")
    manifest["dev30_eval120_armE.json"] = hashlib.sha256((out / "dev30_eval120_armE.json").read_bytes()).hexdigest()
    note = plugin_wheel(out)
    for whl in out.glob("arc2_fnx_plugins-*.whl"):
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(out, len(manifest), "files", sum((out / n).stat().st_size for n in manifest) // 1024, "KiB; plugin wheel:",
          note)


if __name__ == "__main__":
    main()
