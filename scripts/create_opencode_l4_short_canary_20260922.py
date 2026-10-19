#!/usr/bin/env python3
"""Build a short, private four-L4 smoke for the repaired attention and server."""

import ast
import hashlib
import json

from create_opencode_l4_speed_benchmark_20260922 import (
    ASSET_OVERRIDES,
    BASE,
    HELPERS,
    ROOT,
    _rewrite_asset_helper,
)


OUT = ROOT / "notebooks/opencode-l4-short-canary-20260922.ipynb"
ENSEMBLE = ROOT / "notebooks/arc2026-nvarc-opencode-l4-readable-20260922.ipynb"
MAX_SECONDS = 1320


def _function_source(source: str, name: str) -> str:
    matches = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {name}, found {len(matches)}")
    return ast.get_source_segment(source, matches[0])


def build_notebook() -> dict:
    base = json.loads(BASE.read_text())
    base_source = "".join(base["cells"][1]["source"])
    base_tree = ast.parse(base_source)
    constants = next(
        ast.literal_eval(node.value)
        for node in base_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CONSTANTS" for target in node.targets)
    )
    meta = constants["METADATA"]
    helpers = "\n\n".join(_function_source(base_source, name) for name in HELPERS)
    helpers = helpers.replace(
        '"--no-index", "--no-deps",',
        '"--no-index", "--no-deps", "--no-compile",',
    )
    helpers = _rewrite_asset_helper(helpers)

    ensemble = json.loads(ENSEMBLE.read_text())
    shim_source = "".join(ensemble["cells"][2]["source"])
    attention = _function_source(shim_source, "_fallback_flash_attn_func")
    serving_source = (ROOT / "scripts/opencode_l4_speed_benchmark.py").read_text()
    serving = "\n\n".join(
        _function_source(serving_source, name)
        for name in (
            "BenchmarkDeadline",
            "_disarm_deadline",
            "_deadline_handler",
            "_arm_deadline",
            "_deadline_checkpoint",
            "api",
            "stop_servers",
            "start_arm",
            "stream_completion",
            "make_prompts",
        )
    )
    # This runtime flag exists in the pinned vLLM wheel. It avoids an offline
    # TRT-LLM probe while retaining the production TP4/MTP2 serving topology.
    before = '"--language-model-only", "--enable-prefix-caching", "--no-enable-log-requests",'
    after = (
        '"--language-model-only", "--enable-prefix-caching", "--no-enable-log-requests",'
        ' "--attention-config", json.dumps({"use_trtllm_attention": False}),'
    )
    if serving.count(before) != 1:
        raise RuntimeError("could not locate unique vLLM command insertion point")
    serving = serving.replace(before, after, 1)
    setup = f'''import hashlib, json, os, signal, shutil, subprocess, sys, tarfile, time
import urllib.request, urllib.error
from pathlib import Path

RUN_ID = "opencode_l4_short_canary_20260922"
WORK = Path("/kaggle/working") / RUN_ID
WORK.mkdir(parents=True, exist_ok=True)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() not in {{"", "0", "false", "no", "off"}}:
    raise RuntimeError("The diagnostic refuses a hidden competition rerun")
STARTED = time.time()
MAX_SECONDS = {MAX_SECONDS}
STATE = {{"run_id": RUN_ID, "status": "starting", "started_unix": STARTED,
         "max_seconds": MAX_SECONDS, "query_labels_read": False,
         "competition_submission_created": False}}
print(json.dumps({{"event": "code_cell_started", "started_unix": STARTED,
                  "max_seconds": MAX_SECONDS}}), flush=True)
'''
    main = '''
PROCESSES = []
DEADLINE_RESERVE_SECONDS = 45.0
_DEADLINE_PREVIOUS_HANDLER = None
_DEADLINE_ARMED = False


def save(stage):
    STATE["stage"] = stage
    STATE["elapsed_seconds"] = now() - STARTED
    write_json("CANARY_RECEIPT.json", STATE)


def attention_canary():
    global torch, _F
    import torch
    import torch.nn.functional as _F

    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError("the four-L4 CUDA attention canary has no four-GPU CUDA runtime")
    device = "cuda:0"
    q = torch.zeros((1, 1, 2, 4), device=device)
    k = torch.zeros((1, 4, 1, 4), device=device)
    v = torch.tensor([0.0, 2.0, 4.0, 6.0], device=device).reshape(1, 4, 1, 1).expand(1, 4, 1, 4)
    full = _fallback_flash_attn_func(q, k, v, causal=True)
    window = _fallback_flash_attn_func(q, k, v, causal=True, window_size=(1, 0))
    torch.cuda.synchronize()
    if not torch.allclose(full, torch.full_like(full, 3.0), atol=1e-5):
        raise RuntimeError(f"cached causal attention mismatch: {full.cpu().tolist()}")
    if not torch.allclose(window, torch.full_like(window, 5.0), atol=1e-5):
        raise RuntimeError(f"cached window attention mismatch: {window.cpu().tolist()}")
    STATE["attention_canary"] = {"cached_causal_mean": float(full.mean()),
                                  "cached_window_mean": float(window.mean()),
                                  "cuda_device": torch.cuda.get_device_name(0)}
    save("attention_passed")


def main():
    _arm_deadline()
    try:
        enforce_four_l4()
        save("gpu_verified")
        attention_canary()
        prepare_runtime()
        save("runtime_verified")
        model_root, site, _ = prepare_assets()
        save("assets_ready")
        arm = {"name": "tp4_mtp2_single_request", "tp": 4, "replicas": 1,
               "mtp": 2, "batch": 8192}
        ports, info = start_arm(arm, model_root, site)
        STATE["server"] = info
        save("server_ready")
        prompt = make_prompts(ports[0], 2048, 1)[0]
        result = stream_completion(ports[0], prompt, max_tokens=32)
        STATE["single_request"] = result
        if result["usage"]["completion_tokens"] != 32:
            raise RuntimeError("the single request did not produce 32 tokens")
        STATE["status"] = "success"
        save("request_passed")
    except BenchmarkDeadline as exc:
        STATE.update(status="deadline_expired", error=repr(exc))
    except BaseException as exc:
        import traceback
        STATE.update(status="error", error=repr(exc), traceback=traceback.format_exc())
    finally:
        _disarm_deadline()
        stop_servers()
        STATE["wall_seconds"] = now() - STARTED
        for log in WORK.glob("tp4_mtp2_single_request_replica*.log"):
            STATE["server_log_tail"] = log.read_text(errors="replace")[-12000:]
        save("final")
        print(json.dumps(STATE, indent=2, sort_keys=True), flush=True)


main()
'''
    code = (
        setup
        + "META = "
        + repr(meta)
        + "\n\n"
        + helpers
        + "\n\n"
        + ASSET_OVERRIDES
        + "\n\n"
        + serving
        + "\n\n"
        + attention
        + "\n\n"
        + main
    )
    compile(code, str(OUT), "exec")
    base["cells"] = [
        {
            "cell_type": "markdown",
            "id": "short-l4-canary-description",
            "metadata": {},
            "source": [
                "# Short four-L4 OpenCode / NVARC attention canary\n",
                "Private offline diagnostic only. It checks the repaired cached-attention "
                "fallback on an L4, verifies the existing attached binaries, wheelhouse "
                "and NVFP4 model, then starts one TP4/MTP2 server and requests 32 tokens. "
                "The code-cell wall budget is 22 minutes; no competition labels are read "
                "and no submission is produced. Receipts are written after every phase.\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "short-l4-canary-execution",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": code.splitlines(keepends=True),
        },
    ]
    base["metadata"] = {
        "kernelspec": base["metadata"]["kernelspec"],
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaL4", "isInternetEnabled": False},
        "canary": {
            "base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
            "ensemble_sha256": hashlib.sha256(ENSEMBLE.read_bytes()).hexdigest(),
            "max_code_cell_seconds": MAX_SECONDS,
        },
    }
    return base


if __name__ == "__main__":
    OUT.write_text(json.dumps(build_notebook(), indent=1) + "\n")
    print(OUT)
