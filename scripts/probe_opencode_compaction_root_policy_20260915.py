#!/usr/bin/env python3
"""Exercise native overflow compaction and record role/options at each request.

This is a model-free transport fixture. It uses a deterministic loopback
provider, no ARC task, no labels, and an isolated temporary OpenCode state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse

from probe_opencode_native_compaction_20260908 import (
    DEFAULT_OPENCODE, FakeProviderServer, http_json, reserve_port, terminate_process,
)
from qwen38_compaction_routing import apply_compaction_thinking_only_policy


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "docs/experiments/opencode_compaction_root_policy_probe_20260915.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(port: int, *, explicit_root_policy: bool) -> dict:
    base = {
        "$schema": "https://opencode.ai/config.json",
        "model": "fake/solver",
        "provider": {"fake": {
            "npm": "@ai-sdk/openai-compatible",
            "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "probe-key"},
            "models": {"solver": {
                "id": "solver", "name": "Synthetic root", "reasoning": True,
                "temperature": True, "tool_call": True,
                "limit": {"context": 4096, "output": 1024},
                "cost": {"input": 0, "output": 0},
            }},
        }},
        "agent": {"title": {"disable": True}, "summary": {"disable": True}},
        "compaction": {"auto": True, "reserved": 128},
    }
    if explicit_root_policy:
        base["agent"]["build"] = {
            "model": "fake/solver",
            "options": {"max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": True}},
        }
    return apply_compaction_thinking_only_policy(base, provider_id="fake", served_model_id="solver")


PLUGIN = r'''import { appendFile } from "node:fs/promises";
import { join } from "node:path";
export default async function Probe({ directory }) {
  const write = (row) => appendFile(join(directory, "route.jsonl"), JSON.stringify(row) + "\n");
  return {
    "chat.params": async (input, output) => write({
      hook: "chat.params", agent: input.agent,
      message_agent: input.message?.agent ?? null,
      message_model: input.message?.model ?? null,
      model_id: input.model?.id ?? null,
      options: output.options, max_output_tokens: output.maxOutputTokens,
    }),
    "experimental.compaction.autocontinue": async (input, output) => write({
      hook: "compaction.autocontinue", agent: input.agent,
      message_agent: input.message?.agent ?? null,
      message_model: input.message?.model ?? null,
      model_id: input.model?.id ?? null, overflow: input.overflow,
      enabled: output.enabled,
    }),
  };
}
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--opencode", type=Path, default=DEFAULT_OPENCODE)
    ap.add_argument("--root-policy", choices=("implicit", "explicit"), default="explicit")
    args = ap.parse_args()
    root = Path(tempfile.mkdtemp(prefix="opencode-root-policy-"))
    project = root / "project"; project.mkdir()
    (project / ".opencode/plugins").mkdir(parents=True)
    (project / ".opencode/plugins/route-probe.js").write_text(PLUGIN)
    fake = FakeProviderServer()
    # Make the first completed root response exceed the next-turn compaction
    # threshold; every later deterministic response is small.
    fake.usage_sequence = [
        {"prompt_tokens": 3700, "completion_tokens": 100, "total_tokens": 3800},
        *[{"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120} for _ in range(8)],
    ]
    thread = threading.Thread(target=fake.serve_forever, daemon=True); thread.start()
    proc = None; log = None
    receipt = {
        "schema": "opencode-native-compaction-root-policy-probe-v1",
        "created_unix": time.time(), "synthetic_only": True,
        "arc_data_loaded": False, "query_labels_loaded": False, "gpu_calls": False,
        "opencode": {"path": str(args.opencode.resolve()), "sha256": sha256_file(args.opencode.resolve())},
    }
    try:
        explicit_root = args.root_policy == "explicit"
        receipt["root_policy"] = args.root_policy
        (project / "opencode.json").write_text(json.dumps(config(fake.server_address[1], explicit_root_policy=explicit_root), indent=2) + "\n")
        env = os.environ.copy()
        for name in ("config", "data", "cache", "state"):
            p = root / name; p.mkdir()
            env[{"config":"XDG_CONFIG_HOME","data":"XDG_DATA_HOME","cache":"XDG_CACHE_HOME","state":"XDG_STATE_HOME"}[name]] = str(p)
        env.update({"OPENCODE_DISABLE_MODELS_FETCH":"1", "NO_COLOR":"1"})
        port = reserve_port(); log = (root / "opencode.log").open("w")
        proc = subprocess.Popen([str(args.opencode), "serve", "--pure", "--port", str(port),
                                 "--hostname", "127.0.0.1", "--log-level", "WARN"],
                                cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, text=True)
        base = f"http://127.0.0.1:{port}"; query = "?directory=" + urllib.parse.quote(str(project), safe="")
        deadline = time.monotonic() + 25
        while True:
            try:
                status, _ = http_json(base, "/config" + query, timeout=2)
                if status == 200: break
            except Exception:
                if time.monotonic() >= deadline: raise
                time.sleep(.2)
        _, session = http_json(base, "/session" + query, "POST", {"title":"root policy probe"})
        sid = session["id"]
        turns = []
        request_counts_after_turn = []
        for text in ("Synthetic initial root turn.", "Synthetic next root turn after the reported context is full."):
            status, response = http_json(base, f"/session/{sid}/message" + query, "POST",
                                         {"agent":"build", "parts":[{"type":"text", "text":text}]}, timeout=45)
            turns.append({"status":status, "agent":response.get("info",{}).get("agent"),
                          "modelID":response.get("info",{}).get("modelID")})
            request_counts_after_turn.append(len(fake.chats))
        time.sleep(.5)
        routes = ([json.loads(x) for x in (project / "route.jsonl").read_text().splitlines()]
                  if (project / "route.jsonl").exists() else [])
        receipt["turns"] = turns; receipt["request_counts_after_turn"] = request_counts_after_turn
        receipt["route_hooks"] = routes
        receipt["provider_requests"] = [x["request"] for x in fake.chats]
        options = [x["request"].get("chat_template_kwargs") for x in fake.chats]
        receipt["finding"] = {
            "first_turn_provider_calls": request_counts_after_turn[0],
            "initial_root_kwargs": options[0] if len(options) > 0 else None,
            "compactor_kwargs": options[1] if len(options) > 1 else None,
            "resumed_root_kwargs": options[2] if len(options) > 2 else None,
            "plugin_hooks_loaded_under_pure": bool(routes),
        }
        expected_root = {"enable_thinking": True} if explicit_root else None
        receipt["checks"] = {
            "overflow_cycle_in_first_turn": request_counts_after_turn[0] == 3,
            "compactor_is_nonthinking": receipt["finding"]["compactor_kwargs"] == {"enable_thinking": False},
            "resumed_root_matches_configured_root_policy": receipt["finding"]["resumed_root_kwargs"] == expected_root,
        }
        receipt["status"] = "PASS" if all(receipt["checks"].values()) else "FAIL"
    except Exception as exc:
        receipt["status"] = "ERROR"; receipt["error"] = {"type":type(exc).__name__, "message":str(exc)}
        receipt["provider_requests"] = [x["request"] for x in fake.chats]
    finally:
        terminate_process(proc)
        if log: log.close()
        fake.shutdown(); fake.server_close()
        receipt["opencode_log_tail"] = (root / "opencode.log").read_text()[-4000:] if (root / "opencode.log").exists() else ""
        args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        shutil.rmtree(root, ignore_errors=True)
    print(json.dumps({"status":receipt["status"], "finding":receipt.get("finding"), "error":receipt.get("error")}, sort_keys=True))
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
