#!/usr/bin/env python3
"""Build C23's self-contained notebook and metadata locally; never pushes."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
STEM = "arc2026-flashnext-l4-speed-canary-20261015"
NOTEBOOK = ROOT / "notebooks" / (STEM + ".ipynb")
SIDECAR = ROOT / "notebooks" / (STEM + ".kernel-metadata.json")


def cell(kind, source):
    value = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        ast.parse(source)
        value.update(execution_count=None, outputs=[])
    return value


def build():
    sources = {name: (ROOT / "scripts" / name).read_text()
               for name in ("c23_flashnext_prune.py", "c23_flashnext_canary.py")}
    mask = (ROOT / "configs/flashnext/prune12_csaky_20260928.json").read_text()
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}
    first = '''# The absolute 75-minute clock starts before assets, pip or GPU work.
import time
C23_STARTED = time.time()
import hashlib, json, os, pathlib, subprocess, sys
os.environ["TZ"] = "America/Chicago"
time.tzset()
C23_WORK = pathlib.Path("/kaggle/working/c23")
C23_WORK.mkdir(parents=True, exist_ok=False)
test_files = sorted(pathlib.Path("/kaggle/input").rglob("arc-agi_test_challenges.json"))
if len(test_files) != 1:
    raise RuntimeError("expected one competition placeholder challenges file")
placeholder = json.loads(test_files[0].read_text())
submission = {task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for item in task["test"]]
              for task_id, task in placeholder.items()}
pathlib.Path("/kaggle/working/submission.json").write_text(json.dumps(submission))
assert set(submission) == set(placeholder)
assert all(len(submission[k]) == len(v["test"]) for k, v in placeholder.items())
training_files = sorted(pathlib.Path("/kaggle/input").rglob("arc-agi_training_challenges.json"))
if len(training_files) != 1:
    raise RuntimeError("expected one public training challenges file; fallback already saved")
(C23_WORK / "inputs.json").write_text(json.dumps({"training": str(training_files[0]), "placeholder": str(test_files[0])}))
(C23_WORK / "clock.json").write_text(json.dumps({"started": C23_STARTED, "max_seconds": 4500}))
'''
    first += "INLINE_SOURCES = " + repr(sources) + "\n"
    first += "INLINE_SHA256 = " + repr(hashes) + "\n"
    first += "PRUNE12_TEXT = " + repr(mask) + "\n"
    first += '''code = C23_WORK / "code"
code.mkdir()
for name, source in INLINE_SOURCES.items():
    assert hashlib.sha256(source.encode()).hexdigest() == INLINE_SHA256[name]
    compile(source, name, "exec")
    (code / name).write_text(source)
(C23_WORK / "prune12.json").write_text(PRUNE12_TEXT)
assert hashlib.sha256(PRUNE12_TEXT.encode()).hexdigest() == "e625b8b6b54e23d311b3a46a7d4573231569db4b8011da1beefe08babd093193"
(C23_WORK / "owned_processes.json").write_text("[]\\n")
guard_log = (C23_WORK / "watchdog.log").open("w")
C23_GUARD = subprocess.Popen([sys.executable, str(code / "c23_flashnext_canary.py"), "watchdog", "--started", str(C23_STARTED)],
                             stdout=guard_log, stderr=subprocess.STDOUT, start_new_session=True)
print("Complete placeholder submission saved. First-cell watchdog active; no hidden labels are opened.")
'''
    second = '''# Offline setup <=22 min; then 8 and 16 streams, 25 min each, 59k starting depth.
runtime_log = (C23_WORK / "runtime.log").open("w")
C23_RUNTIME = subprocess.Popen([sys.executable, str(C23_WORK / "code/c23_flashnext_canary.py"), "run", "--started", str(C23_STARTED)],
                               stdout=runtime_log, stderr=subprocess.STDOUT, start_new_session=True)
identity = pathlib.Path(f"/proc/{C23_RUNTIME.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
owned = C23_WORK / "owned_processes.json"
owned.write_text(json.dumps([{"pid": C23_RUNTIME.pid, "start": identity}]))
offset = 0
try:
    while C23_RUNTIME.poll() is None and time.time() < C23_STARTED + 4490:
        time.sleep(5)
        with (C23_WORK / "runtime.log").open() as stream:
            stream.seek(offset)
            text = stream.read()
            offset = stream.tell()
        if text:
            print(text, end="", flush=True)
finally:
    if C23_RUNTIME.poll() is None:
        import signal
        os.killpg(C23_RUNTIME.pid, signal.SIGTERM)
    runtime_log.close()
print("Runtime exit:", C23_RUNTIME.poll())
'''
    third = '''result = C23_WORK / "RESULT.json"
if result.exists():
    print(result.read_text())
elif (C23_WORK / "TIMEOUT.json").exists():
    print("Global watchdog expired:", (C23_WORK / "TIMEOUT.json").read_text())
else:
    print("No terminal result: inspect /kaggle/working/c23/runtime.log and server.log")
assert pathlib.Path("/kaggle/working/submission.json").is_file()
print("Artifacts: RESULT.json, server.log, ASSETS.json, PROMPTS.json, c8/c16 metrics and summaries; placeholder submission.json")
'''
    metadata = dict(id="jcole75/" + STEM, title="C23 Flash-Next L4 speed canary 20261015",
                    code_file=NOTEBOOK.name, language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=True, enable_internet=False, machine_shape="NvidiaL4",
                    dataset_sources=["jcole75/vllm0300-cu130-py312-wheelhouse", "richardcsaky/arc-expert-gptq-arc-v1"],
                    model_sources=["keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"],
                    competition_sources=["arc-prize-2026-arc-agi-2"], kernel_sources=[])
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                  language_info=dict(name="python", version="3.12.3"),
                                  kaggle=dict(accelerator="nvidiaL4", isGpuEnabled=True, isInternetEnabled=False,
                                              language="python", sourceType="notebook", kernelRunTimeout=4500),
                                  c23=dict(status="build only; GPU validation pending", source_hashes=hashes,
                                           metadata_sidecar=SIDECAR.name, cpu_weight_offload_gb=0,
                                           streams=[8, 16], seconds_per_phase=1500, context_depth=59000)),
                    cells=[cell("markdown", """# C23 — Flash-Next on four L4s: speed canary

Build only. TP4+EP4, ARC-GPTQ NVFP4/Marlin, physical prune12 (448 experts),
MTP0, vision dropped, 98304 context, native host FP8 PLE, BF16 QSA and GDN state, zero
generic CPU weight offload. Requires the attached **vLLM 0.30 Py312** wheelhouse.
All code and the hash-pinned 25 KB public mask are inline. No source-code dataset.

The first cell saves a complete zero-grid placeholder submission and starts
the absolute watchdog. Setup/load has 22 minutes; two 25-minute windows follow,
at 8 and 16 offered streams. Each request starts at exactly 59000 tokens using
repeated **public training examples**, xhigh template, ignore-EOS, and a 32768
output cap. This synthetic depth workload measures serving, not task accuracy.
Prefix caching is disabled. Counters include unfinished requests; SSE usage
reports context depth. Cache pressure, preemptions, five-minute rates and failures
are saved. Capacity can reduce resident concurrency below offered concurrency.

Speed passes if **at least one** complete window averages >=350 tok/s and every
last-three five-minute window for that stream count sustains >=350 tok/s at verified >=59k depth,
with no request errors. Pruned dev40 >=22/40 remains a separate accuracy gate.
No Kaggle push or submission is performed by this notebook or its builder.
"""), cell("code", first), cell("code", second), cell("code", third)])
    for index, value in enumerate(notebook["cells"]):
        value["id"] = "c23-" + str(index)
    return notebook, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, help="also write notebook + kernel-metadata.json here")
    parser.add_argument("--check", action="store_true", help="verify committed outputs, do not rewrite")
    args = parser.parse_args()
    notebook, metadata = build()
    artifacts = {NOTEBOOK: json.dumps(notebook, indent=1) + "\n",
                 SIDECAR: json.dumps(metadata, indent=2) + "\n"}
    for path, content in artifacts.items():
        if args.check:
            if path.read_text() != content:
                raise SystemExit("stale generated artifact: " + str(path))
        else:
            path.write_text(content)
        print(path.relative_to(ROOT), hashlib.sha256(content.encode()).hexdigest())
    if args.bundle_dir:
        args.bundle_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(NOTEBOOK, args.bundle_dir / NOTEBOOK.name)
        (args.bundle_dir / "kernel-metadata.json").write_text(artifacts[SIDECAR])
        print("Local bundle only:", args.bundle_dir)


if __name__ == "__main__":
    main()
