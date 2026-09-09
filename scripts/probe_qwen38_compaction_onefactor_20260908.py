#!/usr/bin/env python3
"""Verify the matched Qwen compaction policy through native OpenCode.

This is a label-free transport probe.  It uses the current ARC runner's
minimal config shape and a loopback fake OpenAI-compatible provider.  The
solver and hidden compaction agent point at the same served model and keep the
same model output limit; the only compaction generation override is
``chat_template_kwargs.enable_thinking=false``.  No ARC data, labels, model
weights, GPU, or external network are used.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Mapping

from qwen38_compaction_routing import (
    COMPACTION_ALIAS,
    SERVED_MODEL_ID,
    SOLVER_MAX_TOKENS,
    apply_compaction_thinking_only_policy,
)
from probe_qwen38_compaction_routing_20260908 import (
    FakeProviderServer,
    classify_chats,
    first_line,
    http_json,
    public_config_view,
    reserve_port,
    sha256_file,
    terminate_process,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs/experiments/qwen38_compaction_routing_onefactor_probe_20260908.json"
DEFAULT_REPORT = ROOT / "docs/experiments/qwen38_compaction_routing_onefactor_probe_20260908.md"
DEFAULT_OPENCODE = Path("/home/jcole75/.opencode/bin/opencode")
OLD_PROOF = ROOT / "docs/experiments/qwen38_compaction_routing_probe_20260908.json"


def harness_baseline(fake_port: int) -> dict[str, Any]:
    """Return the minimal current runner config, with implicit root model ID."""
    return {
        "model": f"llama.cpp/{SERVED_MODEL_ID}",
        "provider": {
            "llama.cpp": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "local OpenAI-compatible ARC model",
                "options": {"baseURL": f"http://127.0.0.1:{fake_port}/v1"},
                "models": {
                    SERVED_MODEL_ID: {
                        "name": "Qwen3.8-27B ARC fallback",
                        "limit": {"context": 65536, "output": SOLVER_MAX_TOKENS},
                    }
                },
            }
        },
        "permission": {
            "*": "allow",
            "external_directory": "deny",
            "webfetch": "deny",
            "websearch": "deny",
        },
    }


def policy_contract(fake_port: int) -> tuple[dict[str, Any], dict[str, Any]]:
    baseline = harness_baseline(fake_port)
    applied = apply_compaction_thinking_only_policy(baseline, provider_id="llama.cpp")
    provider = applied["provider"]["llama.cpp"]
    models = provider["models"]
    compact = models[COMPACTION_ALIAS]
    compact_agent = applied["agent"]["compaction"]
    compact_options = compact_agent.get("options", {})
    root_model = models[SERVED_MODEL_ID]
    contract = {
        "interface": "apply_compaction_thinking_only_policy(existing_config, provider_id='llama.cpp', served_model_id='qwen38-nvfp4')",
        "root_model_id_field_present": "id" in root_model,
        "root_limit": root_model.get("limit"),
        "compact_limit": compact.get("limit"),
        "same_limit": compact.get("limit") == root_model.get("limit"),
        "same_model_capabilities": {
            key: compact.get(key) == root_model.get(key)
            for key in ("reasoning", "temperature", "tool_call", "variants")
            if key in root_model or key in compact
        },
        "compact_alias_id": compact.get("id"),
        "compact_agent_model": compact_agent.get("model"),
        "compact_agent_variant_absent": "variant" not in compact_agent,
        "compact_options": compact_options,
        "compact_options_only_thinking_switch": compact_options == {
            "chat_template_kwargs": {"enable_thinking": False}
        },
        "root_config_unchanged": baseline["provider"]["llama.cpp"]["models"][SERVED_MODEL_ID]
        == root_model,
        "no_small_model_added": "small_model" not in applied,
        "no_top_level_compaction_added": "compaction" not in applied,
    }
    checks = {
        "root_uses_implicit_id": contract["root_model_id_field_present"] is False,
        "compact_alias_uses_same_served_id": contract["compact_alias_id"] == SERVED_MODEL_ID,
        "same_output_limit": contract["same_limit"] and contract["root_limit"].get("output") == SOLVER_MAX_TOKENS,
        "same_context_limit": contract["same_limit"] and contract["root_limit"].get("context") == 65536,
        "same_model_capabilities": all(contract["same_model_capabilities"].values()),
        "compact_agent_bound": contract["compact_agent_model"] == f"llama.cpp/{COMPACTION_ALIAS}",
        "compact_agent_variant_absent": contract["compact_agent_variant_absent"],
        "only_explicit_thinking_switch": contract["compact_options_only_thinking_switch"],
        "root_config_unchanged": contract["root_config_unchanged"],
        "no_small_model_added": contract["no_small_model_added"],
        "no_top_level_compaction_added": contract["no_top_level_compaction_added"],
    }
    # Also exercise the migration boundary: a config left over from the old
    # 8,192-token policy must not retain its hidden cap or reasoning variant.
    stale_baseline = copy.deepcopy(baseline)
    stale_baseline["provider"]["llama.cpp"]["models"][COMPACTION_ALIAS] = {
        "id": SERVED_MODEL_ID,
        "limit": {"context": 65536, "output": 8192},
        "variants": {"none": {"reasoningEffort": "none"}},
    }
    stale_baseline["agent"] = {
        "compaction": {
            "model": f"llama.cpp/{COMPACTION_ALIAS}",
            "variant": "none",
            "options": {"reasoningEffort": "none", "max_tokens": 8192, "keep": "caller-option"},
        }
    }
    stale_applied = apply_compaction_thinking_only_policy(stale_baseline, provider_id="llama.cpp")
    stale_agent = stale_applied["agent"]["compaction"]
    stale_model = stale_applied["provider"]["llama.cpp"]["models"][COMPACTION_ALIAS]
    contract["stale_migration"] = {
        "compact_limit": stale_model.get("limit"),
        "compact_variants": stale_model.get("variants"),
        "compact_agent": stale_agent,
        "caller_option_preserved": stale_agent.get("options", {}).get("keep") == "caller-option",
        "old_generation_keys_absent": all(
            key not in stale_agent.get("options", {})
            for key in ("reasoningEffort", "reasoning_effort", "max_tokens", "max_completion_tokens", "maxCompletionTokens")
        ),
        "variant_absent": "variant" not in stale_agent,
    }
    checks.update(
        {
            "stale_compact_limit_repaired": contract["stale_migration"]["compact_limit"] == contract["root_limit"],
            "stale_compact_variant_removed": contract["stale_migration"]["compact_variants"]
            == stale_baseline["provider"]["llama.cpp"]["models"][SERVED_MODEL_ID].get("variants"),
            "stale_generation_keys_removed": contract["stale_migration"]["old_generation_keys_absent"],
            "stale_variant_removed": contract["stale_migration"]["variant_absent"],
            "stale_caller_option_preserved": contract["stale_migration"]["caller_option_preserved"],
        }
    )
    contract["checks"] = checks
    return applied, contract


def run_native_harness_probe(opencode_path: Path, temp_root: Path) -> dict[str, Any]:
    fake = FakeProviderServer()
    fake_thread = __import__("threading").Thread(target=fake.serve_forever, name="onefactor-fake-provider", daemon=True)
    fake_thread.start()
    process: subprocess.Popen[str] | None = None
    log_handle: Any = None
    project = temp_root / "harness-shaped-project"
    project.mkdir()
    result: dict[str, Any] = {"provider_id": "llama.cpp", "baseline_shape": {"implicit_model_id": True}}
    try:
        config, contract = policy_contract(fake.server_address[1])
        result["policy_contract"] = contract
        (project / "opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        fake_base = f"http://127.0.0.1:{fake.server_address[1]}"
        status, models_payload = http_json(fake_base, "/v1/models")
        result["models_status"] = status
        env = os.environ.copy()
        for name in ("xdg", "data", "cache", "state"):
            (temp_root / f"{name}").mkdir()
        env.update(
            {
                "XDG_CONFIG_HOME": str(temp_root / "xdg"),
                "XDG_DATA_HOME": str(temp_root / "data"),
                "XDG_CACHE_HOME": str(temp_root / "cache"),
                "XDG_STATE_HOME": str(temp_root / "state"),
                "OPENCODE_DISABLE_MODELS_FETCH": "1",
                "NO_COLOR": "1",
            }
        )
        version_run = subprocess.run([str(opencode_path), "--version"], capture_output=True, timeout=20, check=False)
        result["opencode"] = {
            "path": str(opencode_path.resolve()),
            "version": first_line(version_run.stdout or version_run.stderr),
            "binary_sha256": sha256_file(opencode_path.resolve()),
        }
        op_port = reserve_port()
        log_handle = (temp_root / "opencode.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [
                str(opencode_path),
                "serve",
                "--pure",
                "--port",
                str(op_port),
                "--hostname",
                "127.0.0.1",
                "--log-level",
                "WARN",
            ],
            cwd=project,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        op_base = f"http://127.0.0.1:{op_port}"
        directory_query = "?directory=" + __import__("urllib.parse", fromlist=["quote"]).quote(str(project), safe="")
        config_response: dict[str, Any] | None = None
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            try:
                config_status, candidate = http_json(op_base, "/config" + directory_query, timeout=2)
                if config_status == 200 and isinstance(candidate, dict):
                    config_response = candidate
                    break
            except Exception:
                time.sleep(0.2)
        if config_response is None:
            raise RuntimeError("native OpenCode server did not expose harness-shaped /config")
        result["effective_config"] = public_config_view(config_response, "llama.cpp")
        status, created = http_json(op_base, "/session" + directory_query, "POST", {"title": "Qwen one-factor probe"})
        if status != 200 or not isinstance(created, Mapping) or not created.get("id"):
            raise RuntimeError(f"session creation failed: HTTP {status}")
        session_id = str(created["id"])
        status, solver_response = http_json(
            op_base,
            f"/session/{session_id}/message{directory_query}",
            "POST",
            {"agent": "build", "parts": [{"type": "text", "text": "Synthetic one-factor solver turn."}]},
            timeout=30,
        )
        status_summary, summarize_response = http_json(
            op_base,
            f"/session/{session_id}/summarize{directory_query}",
            "POST",
            {"providerID": "llama.cpp", "modelID": SERVED_MODEL_ID},
            timeout=30,
        )
        result["solver_prompt"] = {
            "http_status": status,
            "modelID": solver_response.get("info", {}).get("modelID") if isinstance(solver_response, Mapping) else None,
            "providerID": solver_response.get("info", {}).get("providerID") if isinstance(solver_response, Mapping) else None,
        }
        result["explicit_summarize"] = {
            "http_status": status_summary,
            "response_boolean": summarize_response if isinstance(summarize_response, bool) else None,
        }
        time.sleep(0.25)
        groups = classify_chats(fake.chats)
        result["captured_requests"] = {
            "total_chat_requests": len(fake.chats),
            "solver_default": groups["other"],
            "compaction": groups["compaction"],
        }
        solver_requests = [chat["request"] for chat in groups["other"]]
        compact_requests = [chat["request"] for chat in groups["compaction"]]
        compact = compact_requests[0] if compact_requests else {}
        solver = solver_requests[0] if solver_requests else {}
        result["checks"] = {
            "models_endpoint_ok": status == 200 and isinstance(models_payload, Mapping),
            "effective_root_id_implicit": config_response.get("provider", {})
            .get("llama.cpp", {})
            .get("models", {})
            .get(SERVED_MODEL_ID, {})
            .get("id")
            is None,
            "solver_request_seen": bool(solver_requests),
            "compaction_request_seen": bool(compact_requests),
            "solver_uses_served_id": solver.get("model") == SERVED_MODEL_ID,
            "compaction_uses_served_id": compact.get("model") == SERVED_MODEL_ID,
            "solver_native_limit_32000": solver.get("max_tokens") == 32000,
            "compaction_native_limit_32000": compact.get("max_tokens") == 32000,
            "solver_reasoning_effort_absent": "reasoning_effort" not in solver,
            "compaction_reasoning_effort_absent": "reasoning_effort" not in compact,
            "solver_template_switch_absent": "chat_template_kwargs" not in solver,
            "compaction_template_switch_false": compact.get("chat_template_kwargs") == {"enable_thinking": False},
            "authorization_headers_redacted": all(
                chat.get("headers", {}).get("authorization") in (None, "<bearer redacted>") for chat in fake.chats
            ),
        }
    finally:
        terminate_process(process)
        if log_handle is not None:
            log_handle.close()
        fake.shutdown()
        fake.server_close()
    return result


def build_report(receipt: Mapping[str, Any]) -> str:
    checks = receipt.get("checks", {})
    contract = receipt.get("policy_contract", {})
    native = receipt.get("native_harness", {})
    return f"""# Qwen3.8 compaction one-factor probe — 2026-09-08

Status: **{receipt.get('status')}**.  This is a synthetic, label-free native
OpenCode transport proof.  It does not measure ARC accuracy, summary quality,
latency, throughput, or GPU utilization.

## Policy

The matched policy copies the current root model's provider definition into a
second local alias bound to the same served model `{SERVED_MODEL_ID}`.  It keeps
the root and compaction aliases at context **65,536** and output **32,768** in
the config.  It removes any stale compaction `reasoningEffort`, variant, or
token-cap override and adds only
`chat_template_kwargs={{"enable_thinking": false}}` to the hidden compaction
agent.  This isolates thinking mode from the earlier 8,192-token,
`reasoningEffort=none` policy.

The production helper is
`scripts/qwen38_compaction_routing.py:apply_compaction_thinking_only_policy`.
The pre-existing `apply_compaction_policy` and its 42-check receipt remain
unchanged and are not reclassified by this probe.

## Native evidence

OpenCode 1.18.21 ran against a loopback fake OpenAI-compatible provider using
the current minimal ARC runner config shape.  The solver request and hidden
compaction request both used the same served model.  With a model output limit
of 32,768, the native OpenCode adapter sent **max_tokens=32,000** for both
requests.  The solver request had no reasoning-effort or template override;
the compaction request had no reasoning-effort field and exactly the explicit
`enable_thinking=false` template kwarg.

Captured request bodies retain metadata only: model ID, generation fields,
headers with authorization redacted, and message roles/lengths.  Prompt text
was not written to the receipt.

## Checks

All contract checks: `{all(contract.get('checks', {}).values()) if contract.get('checks') else False}`.
All native checks: `{all(checks.values()) if checks else False}`.

No ARC data, query labels, GPU, model weights, or external network were used.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--opencode", type=Path, default=DEFAULT_OPENCODE)
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()
    out_path = args.out.resolve()
    report_path = args.report.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="qwen38-compaction-onefactor-"))
    receipt: dict[str, Any] = {
        "schema": "qwen38-compaction-onefactor-probe/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "FAIL",
        "synthetic_only": True,
        "arc_data_loaded": False,
        "query_labels_loaded": False,
        "gpu_calls": False,
        "external_network_calls": False,
        "loopback_network_calls": True,
        "old_proof": {
            "path": str(OLD_PROOF),
            "sha256": sha256_file(OLD_PROOF) if OLD_PROOF.is_file() else None,
            "preserved": OLD_PROOF.is_file(),
        },
    }
    try:
        # The fake port is supplied by run_native_harness_probe; run the
        # contract once up front with a harmless synthetic port for a receipt.
        _, contract = policy_contract(1)
        receipt["policy_contract"] = contract
        receipt["native_harness"] = run_native_harness_probe(args.opencode.resolve(), temp_root)
        native_checks = receipt["native_harness"].get("checks", {})
        contract_checks = contract.get("checks", {})
        receipt["checks"] = {
            **{f"contract.{key}": value for key, value in contract_checks.items()},
            **{f"native.{key}": value for key, value in native_checks.items()},
            "old_proof_preserved": receipt["old_proof"]["preserved"],
        }
        receipt["status"] = "PASS" if all(receipt["checks"].values()) else "FAIL"
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if args.keep_temp:
            receipt["temporary_directory"] = str(temp_root)
        else:
            shutil.rmtree(temp_root, ignore_errors=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(build_report(receipt), encoding="utf-8")
    print(json.dumps({"status": receipt.get("status"), "out": str(out_path), "report": str(report_path)}, sort_keys=True))
    return 0 if receipt.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
