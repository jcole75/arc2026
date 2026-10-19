#!/usr/bin/env python3
"""Build the bounded, no-history OpenCode replay notebook for four Kaggle L4s."""

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"
REQUEST_ROOT = ROOT / "work/opencode-l4-audit-20260922/baseline-initial-requests/opencode_public2h_c16_bounded_20260919/http_capture"
OUT = ROOT / "notebooks/opencode-l4-realistic-replay-20260922.ipynb"
SLUG = "jcole75/opencode-l4-realistic-replay-20260922"
HELPERS = (
    "now",
    "remaining",
    "write_json",
    "digest",
    "command",
    "find_input",
    "first_named",
    "enforce_four_l4",
    "prepare_assets",
    "prepare_cuda_linker",
)


def _source_payloads():
    payloads = []
    manifest = []
    for index in range(1, 17):
        matches = sorted(REQUEST_ROOT.glob(f"{index:06d}_*/request.body"))
        if len(matches) != 1:
            raise RuntimeError(f"expected exactly one first-request body for {index}, got {matches}")
        path = matches[0]
        raw = path.read_bytes()
        payload = json.loads(raw)
        messages = payload.get("messages")
        roles = [message.get("role") for message in messages] if isinstance(messages, list) else []
        if roles != ["system", "user"]:
            raise RuntimeError(f"request {index} has non-cold-start roles: {roles}")
        if len(payload.get("tools", [])) != 8:
            raise RuntimeError(f"request {index} does not contain eight tools")
        if any(message.get("role") in {"assistant", "tool"} for message in messages):
            raise RuntimeError(f"request {index} contains prior response history")
        if any(key in payload for key in ("response", "responses", "solution", "solutions")):
            raise RuntimeError(f"request {index} contains a response/solution field")
        payloads.append(payload)
        manifest.append(
            {
                "index": index,
                "source_path": str(path.relative_to(ROOT)),
                "source_bytes": len(raw),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "roles": roles,
                "message_chars": [len(message.get("content", "")) for message in messages],
                "tool_count": len(payload.get("tools", [])),
                "model": payload.get("model"),
                "original_max_tokens": payload.get("max_tokens"),
            }
        )
    def panel(count):
        source_hash = hashlib.sha256(
            b"".join(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
                for payload in payloads[:count]
            )
        ).hexdigest()
        return {
            "count": count,
            "source_panel_sha256": source_hash,
            "requests": manifest[:count],
        }

    return payloads, {
        "count": len(payloads),
        "source_panel_sha256": panel(len(payloads))["source_panel_sha256"],
        "requests": manifest,
        "panels": {"c8": panel(8), "c16": panel(16)},
    }


def build_notebook():
    notebook = json.loads(BASE.read_text())
    source = "".join(notebook["cells"][1]["source"])
    tree = ast.parse(source)
    constants = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CONSTANTS" for target in node.targets)
    )
    meta = constants["METADATA"]
    helpers = "\n\n".join(
        ast.get_source_segment(source, node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in HELPERS
    )
    if not all(f"def {name}(" in helpers for name in HELPERS):
        raise RuntimeError("base notebook helper extraction is incomplete")
    helpers = helpers.replace('"--no-index", "--no-deps",', '"--no-index", "--no-deps", "--no-compile",')
    payloads, manifest = _source_payloads()
    setup = '''import hashlib, json, os, signal, shutil, subprocess, sys, tarfile, time
import urllib.request, urllib.error
from pathlib import Path
RUN_ID = "opencode_l4_realistic_replay_20260922"
WORK = Path("/kaggle/working") / RUN_ID
WORK.mkdir(parents=True, exist_ok=True)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").lower() not in {"", "0", "false", "no", "off"}:
    raise RuntimeError("Serving diagnostic refuses hidden reruns")
STARTED = time.time()
MAX_SECONDS = 3300
STATE = {
    "run_id": RUN_ID,
    "status": "starting",
    "started_unix": STARTED,
    "max_seconds": MAX_SECONDS,
    "runtime": {
        "mode": "serving_only",
        "dataset": None,
        "binaries": {},
        "receipt": {},
        "note": (
            "Serving-only replay: OpenCode, PRoot, and Bubblewrap agent binaries are "
            "intentionally not copied or executed."
        ),
    },
}
'''
    benchmark = (ROOT / "scripts/opencode_l4_realistic_replay_benchmark.py").read_text()
    marker = "REPLAY_PAYLOADS = []"
    if benchmark.count(marker) != 1:
        raise RuntimeError("replay payload marker is not unique")
    benchmark = benchmark.replace(marker, "REPLAY_PAYLOADS = " + repr(payloads), 1)
    manifest_marker = "REPLAY_SOURCE_MANIFEST = {}"
    if benchmark.count(manifest_marker) != 1:
        raise RuntimeError("replay source manifest marker is not unique")
    benchmark = benchmark.replace(manifest_marker, "REPLAY_SOURCE_MANIFEST = " + repr(manifest), 1)
    code = setup + "META = " + repr(meta) + "\n\n" + helpers + "\n\n" + benchmark
    compile(code, str(OUT), "exec")
    notebook["cells"] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# OpenCode realistic cold-start replay on four L4 GPUs\n",
                "Sixteen fixed first requests captured from the public OpenCode run are replayed as c8 and c16 waves with only system/user messages and eight tool schemas. The panel uses max_tokens=1024, seed=73, a stream schema/finish/usage canary, a verified vLLM prefix reset before each case, and cold/repeated c8 and c16 waves for TP4/MTP2 and two TP2/MTP2 replicas. Both arms use gpu_memory_utilization=0.90 and explicitly disable TRTLLM attention for a controlled L4 comparison; the separate quickconclusion production server uses an 8 GiB KV pool, so this replay does not claim equivalence on that long-tail memory configuration. TP4 has one 8192-token scheduler while TP2x2 has two independent 8192-token schedulers; the analyzer records that aggregate batch-capacity caveat. The replay uses no held-out query-output labels, prior assistant responses, or tool results. Root selects the serving arm from the receipt.\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": code.splitlines(keepends=True),
        },
    ]
    notebook["metadata"] = {
        "kernelspec": notebook["metadata"]["kernelspec"],
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaL4", "isInternetEnabled": False},
        "benchmark": {
            "base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
            "source_panel_sha256": manifest["source_panel_sha256"],
            "source_request_count": len(payloads),
            "concurrencies": [8, 16],
            "source_panels": {
                label: {
                    "count": panel["count"],
                    "source_panel_sha256": panel["source_panel_sha256"],
                }
                for label, panel in manifest["panels"].items()
            },
            "max_seconds": 3300,
            "arms": ["tp4_mtp2_replay", "tp2x2_mtp2_replay"],
            "concurrency": 8,
            "runtime_mode": "serving_only",
            "runtime_note": (
                "The replay starts vLLM only; OpenCode, PRoot, and Bubblewrap agent "
                "binaries are intentionally not copied or executed."
            ),
            "root_selects_winner": True,
            "kaggle_slug": SLUG,
            "gpu_memory_utilization": 0.90,
            "kv_cache_memory_bytes": None,
            "custom_all_reduce": "disabled (NCCL comparison baseline)",
            "attention_config": {"use_trtllm_attention": False},
            "aggregate_batch_capacity_caveat": (
                "max_num_batched_tokens is per vLLM server: TP4 has one 8192-token scheduler; "
                "TP2x2 has two independent 8192-token schedulers (16384 aggregate)."
            ),
            "kv_cache_note": "Separate quickconclusion production server uses an 8 GiB KV pool; this replay uses the common 0.90 setting.",
        },
    }
    return notebook, manifest


if __name__ == "__main__":
    built, manifest = build_notebook()
    OUT.write_text(json.dumps(built, indent=1) + "\n")
    print(json.dumps({"notebook": str(OUT), "manifest": manifest}, indent=2))
