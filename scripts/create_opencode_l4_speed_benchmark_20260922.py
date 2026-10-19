#!/usr/bin/env python3
"""Build a private, offline, 75-minute physical four-L4 serving comparison."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"
OUT = ROOT / "notebooks/opencode-l4-speed-benchmark-20260922.ipynb"
SLUG = "jcole75/opencode-l4x4-serving-speed-audit-20260922"
HELPERS = ("now", "remaining", "write_json", "digest", "command", "find_input", "first_named", "enforce_four_l4", "prepare_runtime", "prepare_assets", "prepare_cuda_linker")


ASSET_OVERRIDES = '''
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            _deadline_checkpoint()
            h.update(block)
    _deadline_checkpoint()
    return h.hexdigest()


def _extract_wheel_pack(pack, wheel_dir):
    wheel_root = wheel_dir.resolve()
    with tarfile.open(pack, "r:*") as tar:
        while True:
            _deadline_checkpoint()
            member = tar.next()
            if member is None:
                break
            target = (wheel_dir / member.name).resolve()
            if not str(target).startswith(str(wheel_root) + os.sep):
                raise RuntimeError("wheel pack path traversal")
            if not member.isfile():
                raise RuntimeError("wheel pack contains a non-regular member")
            _deadline_checkpoint()
            tar.extract(member, wheel_dir)
'''


def _rewrite_asset_helper(helpers):
    old = '''        with tarfile.open(pack, "r:*") as tar:
            for member in tar.getmembers():
                target = (wheel_dir / member.name).resolve()
                if not str(target).startswith(str(wheel_dir.resolve()) + os.sep):
                    raise RuntimeError("wheel pack path traversal")
            tar.extractall(wheel_dir)'''
    if helpers.count(old) != 1:
        raise RuntimeError("base wheel extraction helper is not unique")
    return helpers.replace(old, "        _extract_wheel_pack(pack, wheel_dir)", 1)


def build_notebook():
    notebook = json.loads(BASE.read_text())
    source = "".join(notebook["cells"][1]["source"])
    tree = ast.parse(source)
    constants = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONSTANTS" for t in n.targets))
    meta = constants["METADATA"]
    # AST-extracted, already validated setup; no embedded research harness or labels.
    helpers = "\n\n".join(ast.get_source_segment(source, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS)
    assert all(f"def {name}(" in helpers for name in HELPERS)
    helpers = helpers.replace('"--no-index", "--no-deps",', '"--no-index", "--no-deps", "--no-compile",')
    helpers = _rewrite_asset_helper(helpers)
    setup = '''import hashlib, json, os, signal, shutil, subprocess, sys, tarfile, time
import urllib.request, urllib.error
from pathlib import Path
RUN_ID = "opencode_l4_speed_benchmark_20260922"
WORK = Path("/kaggle/working") / RUN_ID
WORK.mkdir(parents=True, exist_ok=True)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").lower() not in {"", "0", "false", "no", "off"}:
    raise RuntimeError("Serving diagnostic refuses hidden reruns")
STARTED = time.time()
MAX_SECONDS = 4500
STATE = {"run_id": RUN_ID, "status": "starting", "started_unix": STARTED}
'''
    benchmark = (ROOT / "scripts/opencode_l4_speed_benchmark.py").read_text()
    code = setup + "META = " + repr(meta) + "\n\n" + helpers + "\n\n" + ASSET_OVERRIDES + benchmark
    compile(code, str(OUT), "exec")
    notebook["cells"] = [
        {"cell_type": "markdown", "metadata": {}, "source": ["# OpenCode serving speed comparison on four L4 GPUs\n", "Fixed synthetic training-grid traffic: TP4 MTP2 baseline, MTP off, larger prefill batch, and two TP2 replicas. Exact token counts, cold/repeated prefixes, TTFT, response hashes, Prometheus counters and startup timing. Serving evidence only; no ARC score or competition submission.\n"]},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)},
    ]
    notebook["metadata"] = {"kernelspec": notebook["metadata"]["kernelspec"], "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaL4", "isInternetEnabled": False}, "benchmark": {"base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(), "max_seconds": 4500}}
    return notebook


if __name__ == "__main__":
    OUT.write_text(json.dumps(build_notebook(), indent=1) + "\n")
    print(OUT)
