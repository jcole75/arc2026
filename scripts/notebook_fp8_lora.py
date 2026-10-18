"""C28: offline FP8 + LoRA serving and a visible-only, bounded L4 speed probe.

Only this profile changes the frozen NVFP4 loader. No GPU imports at build time.
"""
from __future__ import annotations

import ast
import re

MODEL_DATASET = "saltb0x/qwen3-8-27b-fp8"
MODEL_CONFIG_SHA256 = "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc"
MODEL_INDEX_SHA256 = "f0838c766951bdfe76d6afbdb2771a8f67aaa2231dedb3d33cebd817729843a2"
C1F_DATASET = "jcole75/arc2-c1f-r16-adapter"
C1F_CONFIG_SHA256 = "8eb1abd19b4e2e10db98511916497edf7482b0f0c7ddc671ea4a20ef28575e87"
BASE_MODEL_NAME = "qwen38-fp8-l4-tp4-context262144"
ADAPTER_NAME = "arc"
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
CANARY_SLUG = "arc2026-fp8-lora-l4-speed-canary-20261018"
CANDIDATE_SLUG = "arc2026-n16-fp8-c1f-nvarclong-nvslot2-v030-20261018"
# Kaggle API listing, matched against the official GH200 snapshot on 2026-10-17 CT.
WEIGHT_BYTES = {
    f"layers-{i}.safetensors": ((372313744 if i < 10 else 372313760) if i % 4 == 3
                              else (383865448 if i < 10 else 383865472))
    for i in range(64)
}
WEIGHT_BYTES.update({"mtp.safetensors": 477202224, "outside.safetensors": 6007102112})


def validate_options(options):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", options.adapter_dataset):
        raise ValueError("adapter_dataset must be an owner/slug")
    if type(options.adapter_rank) is not int or options.adapter_rank not in {1, 8, 16, 32, 64, 128, 256, 320, 512}:
        raise ValueError("adapter_rank must be a supported vLLM LoRA rank")
    if type(options.speed_canary) is not bool:
        raise ValueError("speed_canary must be a boolean")
    if options.adapter_dataset == C1F_DATASET and options.adapter_rank != 16:
        raise ValueError("the C1f dataset requires --adapter-rank 16")
    if options.speed_canary and (not options.no_nvarc or options.streams != 16 or options.tier != 32
                                or options.fp8_kv or options.task_order != "smallest"):
        raise ValueError("--speed-canary requires --no-nvarc --streams 16 --tier 32, auto KV and smallest order")


MODEL_CHECK = r'''
    config = json.loads(model_config.read_text())
    quant = config.get("quantization_config", {})
    if (quant.get("quant_method") != "fp8" or quant.get("fmt") != "e4m3"
            or quant.get("weight_block_size") != [128, 128]):
        raise RuntimeError("expected the official e4m3 block-FP8 checkpoint")
    if not index_path.is_file() or digest(index_path) != SETTINGS["fp8_index_sha256"]:
        raise RuntimeError("FP8 model index hash mismatch")
    expected = SETTINGS["fp8_weight_bytes"]
    if set(weight_names) != set(expected):
        raise RuntimeError("FP8 index must cover layers 0..63, outside and MTP shards")
    if any((model_root / name).stat().st_size != count for name, count in expected.items()):
        raise RuntimeError("FP8 model shard size mismatch")
    adapter_dataset = find_input(SETTINGS["adapter_dataset"])
    adapter_config = first_named(adapter_dataset, "adapter_config.json")
    adapter_root = adapter_config.parent
    weights = adapter_root / "adapter_model.safetensors"
    adapter = json.loads(adapter_config.read_text())
    if (adapter.get("peft_type") != "LORA" or type(adapter.get("r")) is not int
            or adapter["r"] != SETTINGS["adapter_rank"] or adapter.get("bias", "none") != "none"
            or adapter.get("modules_to_save") or adapter.get("use_dora")):
        raise RuntimeError("adapter configuration is incompatible with the selected LoRA rank/features")
    if not weights.is_file() or weights.stat().st_size < 9:
        raise RuntimeError("adapter_model.safetensors is missing or empty")
    if SETTINGS.get("adapter_config_sha256") and digest(adapter_config) != SETTINGS["adapter_config_sha256"]:
        raise RuntimeError("C1f adapter config hash mismatch")
    if SETTINGS.get("adapter_weight_bytes") and weights.stat().st_size != SETTINGS["adapter_weight_bytes"]:
        raise RuntimeError("C1f adapter weight size mismatch")
    # This is provenance only. Never resolve or load the BF16 training path.
    STATE["adapter"] = {"dataset": SETTINGS["adapter_dataset"], "root": str(adapter_root),
        "name": SETTINGS["served_model_name"], "rank": adapter["r"],
        "config_sha256": digest(adapter_config), "weights_sha256": digest(weights),
        "weights_bytes": weights.stat().st_size,
        "training_base_path_ignored": adapter.get("base_model_name_or_path")}
    STATE["model"]["quantization_config"] = {key: quant[key] for key in
        ("quant_method", "fmt", "weight_block_size", "activation_scheme")}
    write_json("LORA_ASSET_IDENTITY.json", STATE["adapter"])
'''

RUNTIME_HELPERS = r'''
def _fp8_verify_models(models):
    rows = models.get("data", [])
    by_id = {row.get("id"): row for row in rows}
    base, adapter = SETTINGS["base_served_model_name"], SETTINGS["served_model_name"]
    if len(rows) != 2 or set(by_id) != {base, adapter}:
        raise RuntimeError("FP8 server must advertise exactly the base and arc adapter")
    row = by_id[adapter]
    if row.get("parent") != base or row.get("root") != STATE["adapter"]["root"]:
        raise RuntimeError("served LoRA parent/path differs from the verified adapter mount")
    receipt = {**STATE["adapter"], "registered": True, "base_model": base,
               "model_response": row, "observed_unix": now()}
    STATE["lora_loaded"] = receipt
    write_json("LORA_LOADED.json", receipt)


def _fp8_metric_values(payload):
    import re
    values = {}
    for line in payload.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r'([^ {]+)(?:\{[^\n]*\})?\s+([\d.eE+\-]+)(?:\s+\d+)?', line)
        if match:
            name, value = match.groups()
            if name in {"vllm:generation_tokens_total", "vllm:num_preemptions_total",
                        "vllm:num_requests_running", "vllm:num_requests_waiting",
                        "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
                        "vllm:request_success_total", "vllm:spec_decode_num_draft_tokens_total",
                        "vllm:spec_decode_num_accepted_tokens_total"}:
                values[name] = values.get(name, 0.0) + float(value)
    return values


def _fp8_observe(phase):
    row = {"observed_unix": now(), "phase": phase}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/metrics", timeout=3) as response:
            row["metrics"] = _fp8_metric_values(response.read().decode())
    except (OSError, ValueError) as exc:
        row["metrics_error"] = type(exc).__name__
    observations = STATE.setdefault("fp8_observations", [])
    previous = observations[-1] if observations else {}
    elapsed = row["observed_unix"] - previous.get("observed_unix", row["observed_unix"])
    name = "vllm:generation_tokens_total"
    if elapsed > 0 and name in row.get("metrics", {}) and name in previous.get("metrics", {}):
        row["generation_tok_s"] = (row["metrics"][name] - previous["metrics"][name]) / elapsed
    observations.append(row)
    with (WORK / "FP8_METRICS.jsonl").open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print("FP8_LORA_METRICS " + json.dumps(row, sort_keys=True), flush=True)
    return row


def _fp8_log_receipts():
    import re
    log = WORK / "vllm_server.log"
    lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
    keys = ("Selected ", "FP8", "fp8", "LoRA adapter", "GPU KV cache size", "Maximum concurrency",
            "SpecDecoding metrics", "Preempt", "preempt")
    selected = [line for line in lines if any(key in line for key in keys)]
    receipt = {"lines": selected, "server_log_sha256": digest(log) if log.is_file() else None,
               "lora_load_logged": any("Loaded new LoRA adapter" in line and "'arc'" in line for line in lines),
               "fp8_kernel_logged": any("Selected " in line and "FP8" in line.upper() for line in lines),
               "kv_pool_logged": any("GPU KV cache size" in line for line in lines),
               "error_lines": [line for line in lines if re.search(r"\bERROR\b", line) or "Traceback (most recent call last)" in line]}
    write_json("FP8_SERVER_RECEIPTS.json", receipt)
    return receipt


def _fp8_speed_summary(observations, phase, logs, records):
    # Ten-second samples; require 30 min of full-n16, post-warmup generation.
    # A slow 5-minute window cannot be hidden by a fast warmup or a short burst.
    start = phase.get("started_unix", 0)
    windows = {}
    errors = []
    for previous, row in zip(observations, observations[1:]):
        if row.get("phase") != "direct" or previous.get("phase") != "direct":
            continue
        if row.get("metrics_error"):
            errors.append(row["metrics_error"])
        a, b = previous.get("metrics", {}), row.get("metrics", {})
        dt = row["observed_unix"] - previous["observed_unix"]
        if previous["observed_unix"] < start + 300 or not 0 < dt <= 30:
            continue
        if min(a.get("vllm:num_requests_running", 0), b.get("vllm:num_requests_running", 0)) < 16:
            continue
        name = "vllm:generation_tokens_total"
        if name not in a or name not in b or b[name] < a[name]:
            errors.append("missing or reset generation counter")
            continue
        key = int((row["observed_unix"] - start - 300) // 300)
        bucket = windows.setdefault(key, {"seconds": 0.0, "tokens": 0.0})
        bucket["seconds"] += dt
        bucket["tokens"] += b[name] - a[name]
    rates = [{"window": key, **value, "tok_s": value["tokens"] / value["seconds"]}
             for key, value in sorted(windows.items()) if value["seconds"] >= 240]
    seconds = sum(row["seconds"] for row in rates)
    tokens = sum(row["tokens"] for row in rates)
    errors += [str(row["error"]) for row in records if row.get("error")]
    errors += logs["error_lines"]
    elapsed = phase.get("finished_unix", start) - start
    metrics = [row.get("metrics", {}) for row in observations if row.get("phase") == "direct"]
    preemptions = [row["vllm:num_preemptions_total"] for row in metrics if "vllm:num_preemptions_total" in row]
    checks = {
        "n16_configured": SETTINGS["direct_concurrency"] == SETTINGS["max_num_seqs"] == 16,
        "approximately_one_hour": 3300 <= elapsed <= 3630,
        "sustained_full_n16_seconds": seconds >= 1800,
        "sustained_generation_tok_s": bool(rates) and min(row["tok_s"] for row in rates) >= 330,
        "zero_errors": not errors and not STATE.get("error") and not STATE.get("canary_acceptance_error") and phase.get("returncode") == 0,
        "lora_receipts_present": bool(STATE.get("lora_loaded", {}).get("registered"))
            and logs["lora_load_logged"] and STATE.get("server", {}).get("model_admission", {}).get("response_model") == "arc",
        "fp8_kernel_and_kv_pool_receipts": logs["fp8_kernel_logged"] and logs["kv_pool_logged"],
        "mtp2_accepts_tokens": SETTINGS["mtp_tokens"] == 2 and any(
            row.get("vllm:spec_decode_num_accepted_tokens_total", 0) > 0 for row in metrics),
    }
    return {"status": "GO" if all(checks.values()) else "NO_GO", "checks": checks,
            "scope": "visible placeholder throughput only; no accuracy or competition score",
            "configured_seconds": 3600, "elapsed_seconds": elapsed,
            "sustained_seconds": seconds, "sustained_tok_s": tokens / seconds if seconds else None,
            "five_minute_windows": rates, "preemptions": max(preemptions) - min(preemptions) if preemptions else None,
            "errors": errors, "automatic_submission": False}


def _finish_fp8_speed_canary():
    logs = _fp8_log_receipts()
    records_path = WORK / "direct" / "records.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()] if records_path.is_file() else []
    summary = _fp8_speed_summary(STATE.get("fp8_observations", []), STATE.get("phases", {}).get("competition", {}), logs, records)
    summary["integration_acceptance"] = STATE.get("canary_acceptance")
    write_json("FP8_SPEED_CANARY.json", summary)
    print("FP8_SPEED_CANARY " + json.dumps(summary, sort_keys=True), flush=True)
    return summary
'''

EARLY_FALLBACK = r'''
def _write_fp8_early_fallback():
    import hashlib
    working = Path("/kaggle/working")
    working.mkdir(parents=True, exist_ok=True)
    path = _competition_file(hidden_rerun())
    challenges = _load_challenges(path)
    payload = {key: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
               for key, task in challenges.items()}
    if not _valid_submission(payload, challenges):
        raise RuntimeError("FP8 early fallback is not a complete submission")
    temporary = working / "submission.json.tmp"
    temporary.write_text(json.dumps(payload) + "\n")
    temporary.replace(working / "submission.json")
    receipt = {"status": "complete_zero_grid_fallback", "task_count": len(challenges),
               "test_outputs": sum(len(task["test"]) for task in challenges.values()),
               "written_unix": time.time(), "before_any_model": True, "query_labels_read": False,
               "challenge_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (working / "FP8_EARLY_FALLBACK.json").write_text(json.dumps(receipt) + "\n")
    print("FP8 EARLY COMPLETE FALLBACK:", json.dumps(receipt), flush=True)
    return receipt


FP8_EARLY_FALLBACK_RECEIPT = _write_fp8_early_fallback()
'''

CANARY_PANEL = r'''
def _prepare_direct_panel(started, working=Path("/kaggle/working"), roots=None):
    if hidden_rerun():
        raise RuntimeError("speed canary is visible-only and must never be submitted")
    for key in ("ARC_INLINE_PUBLIC_VALIDATION", "ARC_INLINE_PRIMARY_TASK_IDS", "ARC_INLINE_PRIMARY_STOP", "ARC_INLINE_CHALLENGES"):
        os.environ.pop(key, None)
    roots = roots or [Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
                      Path("/kaggle/input/arc-prize-2026-arc-agi-2")]
    path = next((root / "arc-agi_test_challenges.json" for root in roots
                 if (root / "arc-agi_test_challenges.json").is_file()), None)
    if path is None:
        raise FileNotFoundError("speed canary requires the visible placeholder test challenges")
    tasks = json.loads(path.read_text())
    panel = {key: {"train": task["train"], "test": [{"input": row["input"]} for row in task["test"]]}
             for key, task in tasks.items()}
    if len(panel) < 16:
        raise RuntimeError("visible placeholder panel needs at least 16 task chains for n16")
    directory = working / "inline_acceptance"
    directory.mkdir(parents=True, exist_ok=True)
    challenge_path = directory / "visible_placeholder_challenges.json"
    _atomic_json(challenge_path, panel)
    info = {"enabled": True, "kind": "fp8_lora_speed_canary", "started_unix": started,
            "max_seconds": 6000, "task_ids": sorted(panel), "challenge_path": str(challenge_path),
            "source": str(path), "solutions_path": str(directory / "NO_CANARY_SOLUTIONS"),
            "scope": "visible placeholder speed canary only; no labels or accuracy claims"}
    _atomic_json(directory / "PLAN.json", info)
    return info
'''


def _replace_function(text, name, new, builder):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return builder._replace_node(text, node, new.strip())


def convert(notebook, options, builder):
    settings = builder.literal(notebook, "SETTINGS")
    settings.update(llm="fp8-lora", model_dataset=MODEL_DATASET, model_config_sha256=MODEL_CONFIG_SHA256,
                    fp8_index_sha256=MODEL_INDEX_SHA256, fp8_weight_bytes=WEIGHT_BYTES,
                    adapter_dataset=options.adapter_dataset, adapter_rank=options.adapter_rank,
                    base_served_model_name=BASE_MODEL_NAME, served_model_name=ADAPTER_NAME,
                    speed_canary=options.speed_canary)
    if options.adapter_dataset == C1F_DATASET:
        settings.update(adapter_config_sha256=C1F_CONFIG_SHA256, adapter_weight_bytes=435268528)
    settings["run_id"] += "_fp8_lora_r" + str(options.adapter_rank) + ("_speed_canary" if options.speed_canary else "")
    if options.speed_canary:
        settings.update(visible_max_seconds=6000, direct_visible_max_tokens=settings["direct_max_tokens"],
                        direct_visible_reasoning_effort=settings["direct_reasoning_effort"])
    builder._set_literal(notebook, "SETTINGS", settings)
    cells = notebook["cells"]
    runtime = builder.source(cells[35])
    runtime = builder._replace_once(runtime, 'raise RuntimeError("NVFP4 model config hash mismatch")',
                                   'raise RuntimeError("FP8 model config hash mismatch")')
    runtime = runtime.replace('"NVFP4 model shards missing: "', '"FP8 model shards missing: "')
    runtime = builder._replace_once(runtime, '    wheel_dataset = find_input(META["wheel_dataset"])',
                                   MODEL_CHECK + '\n    wheel_dataset = find_input(META["wheel_dataset"])')
    runtime = builder._replace_once(runtime, '"--served-model-name", MODEL_ID, "--quantization", "compressed-tensors",',
        '"--served-model-name", SETTINGS["base_served_model_name"],\n'
        '        "--enable-lora", "--max-lora-rank", str(SETTINGS["adapter_rank"]),\n'
        '        "--lora-modules", MODEL_ID + "=" + STATE["adapter"]["root"],')
    runtime = builder._replace_once(runtime, '    if ids != [MODEL_ID]:\n        raise RuntimeError(f"unexpected served model identity: {ids!r}")',
                                   '    _fp8_verify_models(models)')
    runtime = builder._replace_once(runtime, '    write_json("SERVER_READY.json", STATE["server"])',
                                   '    write_json("SERVER_READY.json", STATE["server"])\n    _fp8_log_receipts()')
    runtime = builder._replace_once(runtime, '    last_bank = 0.0', '    last_bank = last_metric = 0.0')
    direct_node = next(n for n in ast.parse(runtime).body if isinstance(n, ast.FunctionDef) and n.name == "run_direct_phase")
    direct = ast.get_source_segment(runtime, direct_node)
    direct = builder._replace_once(direct,
        '    while RUNNER.poll() is None and now() < deadline and not STOP_EVENT.is_set():\n',
        '    while RUNNER.poll() is None and now() < deadline and not STOP_EVENT.is_set():\n'
        '        if now() - last_metric >= 10:\n            _fp8_observe("direct")\n            last_metric = now()\n')
    runtime = builder._replace_node(runtime, direct_node, direct)
    runtime = builder._replace_once(runtime, '    phase["finished_unix"] = now()\n    filled, replaced = bank()',
                                   '    phase["finished_unix"] = now()\n    _fp8_observe("direct")\n    filled, replaced = bank()')
    # Helpers must exist before main() runs; do not change the shared direct solver.
    runtime = builder._replace_once(runtime, 'def main():', RUNTIME_HELPERS + '\n\ndef main():')
    if options.speed_canary:
        early = builder.source(cells[1])
        early = _replace_function(early, "_prepare_direct_panel", CANARY_PANEL, builder)
        early = builder._replace_once(early, '42300.0 if HIDDEN_RERUN else 3000)', '42300.0 if HIDDEN_RERUN else 6000)')
        builder.set_source(cells[1], early)
        # Exercise the submission's xhigh, long-output chain policy on visible inputs.
        start, end = runtime.index('def run_direct_phase('), runtime.index('def _fp8_verify_models(')
        direct = runtime[start:end].replace('if HIDDEN_RERUN else', 'if HIDDEN_RERUN or SETTINGS.get("speed_canary") else')
        runtime = runtime[:start] + direct + runtime[end:]
        runtime = builder._replace_once(runtime, '        budget = max(1, int(phase_deadline - now()))',
                                       '        budget = min(3600, max(1, int(phase_deadline - now())))')
        # End-of-budget incompleteness is reported by the existing eight checks.
        # Always write the speed decision even if those integration checks fail.
        runtime = builder._replace_once(runtime, '    finish_inline_acceptance(INLINE_VALIDATION_INFO, STATE, WORK)',
            '    report_path = ROOT_SUBMISSION.parent / "INLINE_ACCEPTANCE.json"\n'
            '    report_path.unlink(missing_ok=True)\n'
            '    try:\n        STATE["canary_acceptance"] = finish_inline_acceptance(INLINE_VALIDATION_INFO, STATE, WORK)\n'
            '    except RuntimeError as exc:\n'
            '        report = json.loads(report_path.read_text()) if report_path.is_file() else {}\n'
            '        STATE["canary_acceptance"] = report\n'
            '        failed = {key for key, passed in report.get("checks", {}).items() if not passed}\n'
            '        if len(report.get("checks", {})) != 8 or failed != {"direct_inference_completed"}:\n'
            '            STATE["canary_acceptance_error"] = str(exc)\n            raise\n'
            '        print("CANARY EXPECTED BUDGET INCOMPLETENESS:", sorted(failed), flush=True)\n'
            '    finally:\n        _finish_fp8_speed_canary()')
        builder.set_source(cells[0], '# C28 FP8 + C1f LoRA: visible-only L4 speed canary\n\n'
            'Never submit this notebook. NVARC is skipped. After server startup, the direct harness runs '
            'for up to 3600 seconds on all visible placeholder inputs, with n16, xhigh, auto KV, '
            '32 GB host tier, smallest-first task chains and second guesses. Ten-second metrics '
            'and adapter/kernel/KV receipts support the 330 tok/s sustained go rule.\n')
    elif not options.no_nvarc:
        early = builder.source(cells[1])
        early += '\n\nHIDDEN_RERUN = hidden_rerun()\n\n' + '\n\n'.join(builder.direct_only._function(runtime, name) for name in
            ("_competition_file", "_load_challenges", "_valid_grid", "_valid_submission")) + EARLY_FALLBACK
        builder.set_source(cells[1], early)
        builder.set_source(cells[0], '# C28 FP8 + LoRA: NVARC ensemble\n\n'
            'FP8 base quantization is auto-detected. Every direct request names the arc adapter. '
            'A complete fallback is published before any model starts. The eight ensemble acceptance '
            'checks and the frozen direct solver remain in place. NVARC settings: '
            f'{options.nvarc_seconds_per_key} seconds/key, {8 * (options.nvarc_train_permute if options.nvarc_seconds_per_key >= 1200 else 1)} training augmentations, '
            f'{8 * options.nvarc_inference_permute} inference views, {8 * options.nvarc_rescore_permute} rescore views, '
            f'{options.nvarc_dfs_timeout:g}-second DFS cap.\n')
    else:
        builder.set_source(cells[0], '# C28 FP8 + LoRA: direct-only integration notebook\n\n'
            'NVARC is skipped. A complete fallback precedes model startup, and every direct request '
            'uses the arc adapter. The existing eight direct acceptance checks remain active.\n')
    builder.set_source(cells[35], runtime)
    notebook["metadata"]["c28"] = {"profile": "fp8-lora", "speed_canary": options.speed_canary,
                                    "physical_l4_validation": "pending", "automatic_submission": False}


def check_contract(notebook, builder):
    settings = builder.literal(notebook, "SETTINGS")
    runtime = builder.source(notebook["cells"][35])
    if settings["model_dataset"] != MODEL_DATASET or settings["served_model_name"] != ADAPTER_NAME:
        raise ValueError("FP8 LoRA model/client identity changed")
    if '"--quantization"' in runtime or '"--lora-modules", MODEL_ID + "="' not in runtime:
        raise ValueError("FP8 must auto-detect quantization and register the adapter")
    if '_fp8_verify_models(models)' not in runtime or '"LORA_ASSET_IDENTITY.json"' not in runtime:
        raise ValueError("FP8 LoRA registration/asset receipts are missing")
    if settings["speed_canary"]:
        early = builder.source(notebook["cells"][1])
        if 'raise RuntimeError("speed canary is visible-only' not in early:
            raise ValueError("speed canary hidden-rerun guard is missing")
    elif not settings.get("no_nvarc") and 'FP8_EARLY_FALLBACK_RECEIPT = _write_fp8_early_fallback()' not in builder.source(notebook["cells"][1]):
        raise ValueError("FP8 submission candidate lacks its pre-model fallback")
