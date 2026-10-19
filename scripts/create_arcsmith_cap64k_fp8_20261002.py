#!/usr/bin/env python3
"""Build the cap-64k / fp8-KV ARCsmith fallback candidate from the immutable, scored v13 source.

Changes against v13 (`nvarc-arcsmith-l4x4-lower-quartile-kgmon` version 13, public 29.44), all in the
ARCsmith fallback stage; NVARC settings, routing (holes only) and merge policy are untouched:
  * `--kv-cache-dtype` exposed in SETTINGS (default "auto"/bf16: fp8 gives no extra KV capacity on this hybrid
    model, whose page pool is Mamba-state-bound; measured 1.65M tokens either way on 4x24 GB);
  * agent context 131,072 (OpenCode compacts at 131,072 - 32,768 = 98k instead of 32k);
  * a loopback proxy (`scripts/max_tokens_proxy.py`, bundled and hash-listed) between OpenCode and vLLM
    that raises `max_tokens` from OpenCode's 32,000 clamp to 65,536 and strips the dead reasoning of
    capped turns; the runner's --base-url points at it.
Evidence: docs/experiments/arcsmith_prefix_cache_audit_20261001.md (vast.ai arms A-F).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from repair_arcsmith_nvarc_runtime_20260925 import code, put, replace_assignment, source

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "work/arcsmith_score625_audit_20260925/inference_repl_repair_20260926/uploaded_source.ipynb"
BASE_SHA = "f45e8623fa97befe78790b3cb4f9e5d555372972079b99013a75f00364e2d94e"
PROXY = ROOT / "scripts/max_tokens_proxy.py"
OUTPUT = ROOT / "notebooks/arc2026-nvarc-arcsmith-cap64k-fp8-20261002.ipynb"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one source anchor: {old[:100]!r}")
    return text.replace(old, new, 1)


def assignment_literal(text, name):
    import ast
    return next(ast.literal_eval(n.value) for n in ast.parse(text).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


PROXY_START = '''

def start_proxy(phase_deadline):
    """Loopback max_tokens proxy between OpenCode and vLLM (see scripts/max_tokens_proxy.py)."""
    global PROXY
    bundle = Path(STATE["bundle"]["path"])
    log = (WORK / "proxy.log").open("w")
    cmd = [sys.executable, str(bundle / "scripts/max_tokens_proxy.py"),
           "--listen", str(SETTINGS["proxy_port"]), "--upstream", f"http://127.0.0.1:{SERVER_PORT}",
           "--max-tokens", str(SETTINGS["proxy_max_tokens"]), "--strip-capped-reasoning",
           "--log", str(WORK / "proxy_requests.jsonl")]
    PROXY = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    while now() < phase_deadline:
        if PROXY.poll() is not None:
            raise RuntimeError(f"max_tokens proxy exited during startup ({PROXY.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SETTINGS['proxy_port']}/v1/models", timeout=3) as response:
                if response.status == 200:
                    break
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(1)
    else:
        raise TimeoutError("max_tokens proxy did not become ready")
    STATE["proxy"] = {"argv": cmd, "pid": PROXY.pid, "ready_unix": now(), "port": SETTINGS["proxy_port"],
                      "max_tokens": SETTINGS["proxy_max_tokens"]}
    write_json("PROXY_READY.json", STATE["proxy"])
'''


def build():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Immutable v13 source changed")
    nb = copy.deepcopy(json.loads(raw))

    settings_cell = next(c for c in nb["cells"] if source(c).startswith("# Edit these values"))
    settings = assignment_literal(source(settings_cell), "SETTINGS")
    assert settings["agent_context_tokens"] == 65536 and settings["max_num_seqs"] == 16
    settings.update(agent_context_tokens=131072, kv_cache_dtype="auto", proxy_max_tokens=65536, proxy_port=8043,
                    run_id=settings["run_id"] + "_cap64k_fp8")
    put(settings_cell, replace_assignment(source(settings_cell), "SETTINGS", settings))

    # Bundle the proxy as a readable, hash-listed source cell next to the other bundle scripts.
    module_cell = next(c for c in nb["cells"] if source(c).startswith("%%writefile ")
                       and source(c).splitlines()[0].endswith("/scripts/run_nvarc_opencode_fallback.py"))
    bundle_prefix = source(module_cell).splitlines()[0].removeprefix("%%writefile ").rsplit("/scripts/", 1)[0]
    proxy_src = PROXY.read_text()
    proxy_cell = code(f"%%writefile {bundle_prefix}/scripts/max_tokens_proxy.py\n{proxy_src}")
    nb["cells"].insert(nb["cells"].index(module_cell) + 1, proxy_cell)
    checksum_cell = next(c for c in nb["cells"] if source(c).lstrip().startswith("# Exact checksums"))
    checksums = assignment_literal(source(checksum_cell), "INLINE_SOURCE_SHA256")
    checksums["scripts/max_tokens_proxy.py"] = hashlib.sha256(proxy_src.encode()).hexdigest()
    put(checksum_cell, replace_assignment(source(checksum_cell), "INLINE_SOURCE_SHA256", checksums))

    runtime_cell = next(c for c in nb["cells"] if "def runner_command(" in source(c)
                        and not source(c).startswith("%%writefile "))
    text = source(runtime_cell)
    text = replace_once(text, '"--kv-cache-memory-bytes", str(SETTINGS["kv_cache_bytes"]),',
                        '"--kv-cache-memory-bytes", str(SETTINGS["kv_cache_bytes"]),\n'
                        '        "--kv-cache-dtype", SETTINGS["kv_cache_dtype"],')
    text = replace_once(text, '    write_json("SERVER_READY.json", STATE["server"])\n',
                        '    write_json("SERVER_READY.json", STATE["server"])\n    start_proxy(phase_deadline)\n' + PROXY_START)
    text = replace_once(text, 'SERVER = None\n', 'SERVER = None\nPROXY = None\n')
    text = replace_once(text, '"--allowed-task-ids", ",".join(ids), "--base-url", f"http://127.0.0.1:{SERVER_PORT}",',
                        '"--allowed-task-ids", ",".join(ids), "--base-url", f"http://127.0.0.1:{SETTINGS[\'proxy_port\']}",')
    assert text.count("terminate_process(SERVER, grace=5)") == 2
    text = text.replace("terminate_process(SERVER, grace=5)",
                        "terminate_process(PROXY, grace=5)\n    terminate_process(SERVER, grace=5)")
    compile(text, "run_cell", "exec")
    put(runtime_cell, text)
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUT)
    args = ap.parse_args()
    nb = build()
    args.output.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(json.dumps({"output": str(args.output), "sha256": digest, "cells": len(nb["cells"])}))


if __name__ == "__main__":
    main()
