#!/usr/bin/env python3
"""Assemble the flat upload folder for the host-RAM job: jobs/fnx_hostkv/_bundle/ (gitignored).

The quality bundle (lanes / boot helpers, pruner, requant, tf_corpus, Jack's direct_arm client with his admission
patch, eval challenges, the first 30 dev40 targets, held-out traces) plus fnx_hostkv.py, check_embed_host.py and
the keep-384 mask. The plugin wheel is built from a copy of fnx/plugins whose register() also wires the two
modules of this job (ARC2_FNX_EMBED_HOST, ARC2_FNX_PREEMPT_LOG) when the shared __init__.py does not yet.
Usage: make_bundle.py [--traces DIR_OF_*.json.gz] (default: the traces file of jobs/fnx_quality/_bundle)
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(r"D:\codex-work\_tmp\fnx_hostkv_build")
spec = importlib.util.spec_from_file_location("quality_bundle", ROOT / "jobs/fnx_quality/make_bundle.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)
FILES = dict(quality.FILES, **{
    "fnx_hostkv.py": ROOT / "jobs/fnx_hostkv/fnx_hostkv.py",
    "check_embed_host.py": ROOT / "jobs/fnx_hostkv/check_embed_host.py",
    "run.sh": ROOT / "jobs/fnx_hostkv/run.sh",
    "keep384_jack.json": ROOT / "masks/keep384_jack.json",
})
REGISTER = '''    if os.environ.get("ARC2_FNX_EMBED_HOST") == "1":
        from .embed_host import install as install_embed_host

        install_embed_host()
    if os.environ.get("ARC2_FNX_PREEMPT_LOG"):
        from .preempt_log import install as install_preempt_log

        install_preempt_log(os.environ["ARC2_FNX_PREEMPT_LOG"])
'''


def plugin_wheel(out: Path) -> str:
    src = WORK / "plugins"
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(ROOT / "fnx/plugins", src, ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__",
                                                                              "tests"))
    init = src / "arc2_fnx_plugins/__init__.py"
    text = init.read_text()
    note = "shared register()"
    if "embed_host" not in text:
        init.write_text(text.rstrip("\n") + "\n" + REGISTER)
        note = "register() lines appended by make_bundle"
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(src)], check=True)
    return note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, default=None)
    a = ap.parse_args()
    out = ROOT / "jobs/fnx_hostkv/_bundle"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    manifest = {}
    for name, src in FILES.items():
        data = src.read_bytes()
        if name.endswith((".sh", ".py")):
            data = data.replace(b"\r\n", b"\n")  # bash on the box needs LF
        (out / name).write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    patch = quality.JACK / "scripts/patch_direct_admission.py"  # Jack's KV-aware admission, as the quality job
    subprocess.run([sys.executable, str(patch), str(FILES["direct_arm.py"]), str(out / "direct_arm.py")], check=True)
    manifest["direct_arm.py"] = hashlib.sha256((out / "direct_arm.py").read_bytes()).hexdigest()
    if a.traces:
        blob = gzip.compress(json.dumps([json.load(gzip.open(p)) for p in sorted(a.traces.glob("*.json.gz"))]).encode())
    else:
        blob = (ROOT / "jobs/fnx_quality/_bundle/traces_heldout.json.gz").read_bytes()
    (out / "traces_heldout.json.gz").write_bytes(blob)
    manifest["traces_heldout.json.gz"] = hashlib.sha256(blob).hexdigest()
    dev30 = json.loads(quality.DEV40.read_text())[:30]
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
