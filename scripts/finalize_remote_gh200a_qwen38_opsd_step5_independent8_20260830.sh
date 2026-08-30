#!/usr/bin/env bash
set -Eeuo pipefail

# Independent, immutable finalizer for the queued BF16 control versus the
# selected OPSD step-5 LoRA. The agent never receives solution labels: the
# solution file is supplied only to the independent scorer below.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opsd-step5-independent8-20260830
eval_out=$repo/eval_out
control_root=$eval_out/qwen38_opsd_step5_independent8_control_bf16_c8_gh200a_20260830
lora_root=$eval_out/qwen38_opsd_step5_independent8_lora_step5_bf16_c8_gh200a_20260830
plan=$bundle/docs/experiments/qwen38_opsd_step5_independent8_bf16_c8_plan_20260830.json
panel=$bundle/docs/experiments/qwen38_opsd_step5_independent8_panel_20260830.json
settings=$bundle/docs/experiments/qwen38_opsd_step5_independent8_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
scorer=$bundle/scripts/independent_rescore_opencode_records.py
sandbox_audit=$bundle/scripts/audit_opencode_sandbox_run.py
static_audit=$bundle/scripts/audit_arc2_skill_v2_code.py
runtime_tool=$bundle/src/modules/arc_tools.py
archive=$eval_out/qwen38_opsd_step5_independent8_ab_archive_gh200a_20260830
# GH200A has no writable /media mount; publish dashboards under the immutable
# remote archive tree. The controller collector can mirror them to Sites.
dashboard_dir=$eval_out/arc-sandbox-c30-dashboard
control_dashboard=$dashboard_dir/grouped-gh200a-opsd-step5-independent8-control-bf16-c8-20260830.html
lora_dashboard=$dashboard_dir/grouped-gh200a-opsd-step5-independent8-lora-step5-bf16-c8-20260830.html
status=$eval_out/qwen38_opsd_step5_independent8_ab.status
failed=$eval_out/qwen38_opsd_step5_independent8_ab.AUDIT_FAILED
complete=$eval_out/qwen38_opsd_step5_independent8_ab.COMPLETE
adapter=$eval_out/qwen38_opsd_selected_adapter_seed20260830_20260830/step_5
expected_panel_sha=440ebe4a7a234afad3cc362aec3ab6e07db4df3ee2d84f690ad9352df6a9ae4b
expected_plan_sha=7657000b45b6b37a39346ffab2ed5b64d8bddd1f315f6b32288b00de50e63606
expected_settings_sha=1f7e9b5dc04191cd171b6ab7077f72e3fbb3c20c833b39a15733741887a88166
expected_challenges_sha=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
expected_solutions_sha=ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58
expected_adapter_sha=faac1d17509a13df218773d5beb792397c09b48d35f011c5f14c6df7911d3f3e
expected_adapter_config_sha=4bccf0f95637ce15e6cf3089907251ff4d39765ec019dee9c13ad6c3ac49b30f
staging=

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
on_err() {
  local rc=$?
  printf 'status=failed\nreason=independent_audit_failed\nrc=%s\nfailed_at=%s\n' "$rc" "$(date -Is)" >"$status" 2>/dev/null || true
  printf '%s\n' "$(date -Is)" >"$failed" 2>/dev/null || true
  exit "$rc"
}
trap on_err ERR

cd "$repo"
[[ ! -e "$archive" ]] || { say "immutable archive already exists" >&2; exit 12; }
[[ -s "$control_root/final.records.json" && -s "$lora_root/final.records.json" ]]
[[ -s "$plan" && -s "$panel" && -s "$settings" && -s "$challenges" && -s "$solutions" ]]
[[ -s "$scorer" && -s "$sandbox_audit" && -s "$static_audit" && -s "$runtime_tool" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$settings" | awk '{print $1}')" == "$expected_settings_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ -s "$adapter/adapter_model.safetensors" && "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == "$expected_adapter_sha" ]]
[[ -s "$adapter/adapter_config.json" && "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == "$expected_adapter_config_sha" ]]

python3 "$scorer" --records "$control_root/final.records.json" --solutions "$solutions" --output "$control_root/independent_score.json"
python3 "$scorer" --records "$lora_root/final.records.json" --solutions "$solutions" --output "$lora_root/independent_score.json"
python3 "$sandbox_audit" --records "$control_root/final.records.json" --challenges "$challenges" --scratch-root "$control_root/scratch" --runtime-tool "$runtime_tool" --output "$control_root/sandbox_audit.json"
python3 "$sandbox_audit" --records "$lora_root/final.records.json" --challenges "$challenges" --scratch-root "$lora_root/scratch" --runtime-tool "$runtime_tool" --output "$lora_root/sandbox_audit.json"
python3 "$static_audit" --records "$control_root/final.records.json" --challenges "$challenges" --panel-manifest "$panel" --output "$control_root/static_protocol_audit.json"
python3 "$static_audit" --records "$lora_root/final.records.json" --challenges "$challenges" --panel-manifest "$panel" --output "$lora_root/static_protocol_audit.json"

python3 - "$plan" "$panel" "$settings" "$challenges" "$solutions" "$control_root" "$lora_root" "$eval_out" "$dashboard_dir" "$expected_panel_sha" "$expected_plan_sha" "$expected_settings_sha" "$expected_challenges_sha" "$expected_solutions_sha" "$expected_adapter_sha" "$expected_adapter_config_sha" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

(plan_path, panel_path, settings_path, challenges_path, solutions_path,
 control_path, lora_path, eval_out_path, dashboard_path, panel_sha, plan_sha,
 settings_sha, challenges_sha, solutions_sha, adapter_sha, config_sha) = map(Path, sys.argv[1:])
load = lambda p: json.loads(p.read_text(encoding="utf-8"))
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan, panel, settings, challenges = map(load, (plan_path, panel_path, settings_path, challenges_path))
for path, wanted in ((panel_path, panel_sha), (plan_path, plan_sha),
                     (settings_path, settings_sha), (challenges_path, challenges_sha),
                     (solutions_path, solutions_sha)):
    if digest(path) != str(wanted):
        raise SystemExit(f"hash drift: {path}")

ids = ["4c416de3", "581f7754", "62593bfd", "7666fa5d",
       "78332cb0", "7b0280bc", "7b3084d4", "9385bd28"]
if panel.get("dev_task_ids") != ids or len(set(ids)) != 8:
    raise SystemExit("independent8 panel changed")
if any(task_id not in challenges for task_id in ids):
    raise SystemExit("panel task missing from frozen challenges")
if panel.get("selection_used_solution_labels") is not False or panel.get("selection_used_opsd_dev8_labels") is not False:
    raise SystemExit("label-unsafe panel provenance")
if panel.get("overlap_with_opsd_dev8_tasks") != []:
    raise SystemExit("panel overlaps OPSD dev8")
if sum(len((challenges[task_id].get("test") or [])) for task_id in ids) != 12:
    raise SystemExit("panel query count changed")
if int(panel.get("task_count", -1)) != 8 or int(panel.get("query_count", -1)) != 12:
    raise SystemExit("panel counts changed")
if (plan.get("panel") or {}).get("manifest_sha256") != str(panel_sha) or (plan.get("panel") or {}).get("task_ids") != ids:
    raise SystemExit("plan panel provenance changed")
if (plan.get("panel") or {}).get("query_count") != 12:
    raise SystemExit("plan query count changed")
if (plan.get("matched_runtime") or {}).get("settings_sha256") != str(settings_sha):
    raise SystemExit("plan settings provenance changed")
selected = plan.get("selected_adapter") or {}
if selected.get("source_adapter_sha256") != str(adapter_sha) or selected.get("source_config_sha256") != str(config_sha):
    raise SystemExit("selected adapter provenance changed")
if (settings.get("vllm") or {}).get("max_num_seqs") != 8 or (settings.get("vllm") or {}).get("max_model_len") != 65536:
    raise SystemExit("serving topology changed")
if (settings.get("opencode_runner") or {}).get("structured_synthesis_prompt") is not True:
    raise SystemExit("structured prompt is not pinned")

def metric_values(path):
    patterns = {
        "prompt_tokens": re.compile(r"^vllm:request_prompt_tokens_sum(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
        "completion_tokens": re.compile(r"^vllm:request_generation_tokens_sum(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
    }
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        for key, pattern in patterns.items():
            match = pattern.match(line.strip())
            if match:
                out[key] = out.get(key, 0.0) + float(match.group(1))
    return out

def metric_delta(root):
    start, end = metric_values(root / "metrics_start.prom"), metric_values(root / "metrics_end.prom")
    if not start or not end:
        return {"known": False, "prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
    prompt = max(0.0, end.get("prompt_tokens", 0.0) - start.get("prompt_tokens", 0.0))
    completion = max(0.0, end.get("completion_tokens", 0.0) - start.get("completion_tokens", 0.0))
    return {"known": True, "prompt_tokens": int(prompt), "completion_tokens": int(completion), "total_tokens": int(prompt + completion)}

def usage_totals(payload):
    prompt = completion = total = 0.0
    found = False
    def add(node):
        nonlocal prompt, completion, total, found
        if not isinstance(node, dict):
            return
        found = True
        for key in ("prompt_tokens", "input_tokens", "prompt_token_count"):
            if isinstance(node.get(key), (int, float)):
                prompt += float(node[key]); break
        for key in ("completion_tokens", "output_tokens", "completion_token_count"):
            if isinstance(node.get(key), (int, float)):
                completion += float(node[key]); break
        if isinstance(node.get("total_tokens"), (int, float)):
            total += float(node["total_tokens"])
    def walk(node):
        if isinstance(node, dict):
            for key, child in node.items():
                add(child) if key == "usage" else walk(child)
        elif isinstance(node, list):
            for child in node: walk(child)
    walk(payload)
    if total <= 0 and prompt + completion > 0:
        total = prompt + completion
    return {"prompt_tokens": int(prompt) if found else None,
            "completion_tokens": int(completion) if found else None,
            "total_tokens": int(total) if found and total > 0 else None,
            "records_usage_found": found}

def validate_metadata(metadata, model_id):
    expected = {
        "model_id": model_id, "opencode_variant": "xhigh",
        "progressive_repair_opencode_variant": "xhigh",
        "context_size": 65536, "output_limit": 32768, "stage_timeout": 1800.0,
        "max_unmodified_solver_steps": 10, "precommit_timeout": 1.0,
        "recovery_timeout": 1.0, "final_candidate_timeout": 1.0,
        "structured_synthesis_prompt": True, "detailed_training_feedback": True,
        "no_write_rescue_timeout": 0.0, "stop_on_training_pass": True,
        "single_code_only": True, "code_only_phase2_prompt": True,
        "prompt_only_test_inputs": True, "sandboxed": True,
        "sandbox_network_mode": "isolated", "concurrency": 8,
        "airv_mode": "single", "job_order": "visible-sjf",
        "base_urls": ["http://127.0.0.1:8000"],
    }
    for key, wanted in expected.items():
        if metadata.get(key) != wanted:
            raise SystemExit(f"{model_id}: metadata {key} differs")
    if metadata.get("arc2_agent_skill_version") != "arc2-executable-induction-v1":
        raise SystemExit(f"{model_id}: skill version differs")
    if metadata.get("arc2_agent_skill_sha256") != "1882495ccff818371b0bf5af1b8e6d7243a47de4f7bc33f6675b2a27f1c2110b":
        raise SystemExit(f"{model_id}: skill hash differs")
    if metadata.get("task_panel") != {
        "protocol": "arc2-label-free-paired-panels-v2", "panel": "dev",
        "manifest_sha256": str(panel_sha), "challenge_sha256": str(challenges_sha),
        "task_ids": ids,
    }:
        raise SystemExit(f"{model_id}: task-panel provenance differs")

def load_arm(root, model_id):
    payload = load(root / "final.records.json")
    score = load(root / "independent_score.json")
    sandbox = load(root / "sandbox_audit.json")
    static = load(root / "static_protocol_audit.json")
    records = payload.get("records") or []
    if payload.get("protocol") != "nvarc-primary-task-grouped-opencode-fallback-v5-airv":
        raise SystemExit(f"{model_id}: protocol differs")
    observed = sorted({str(row.get("task_id")) for row in records if isinstance(row, dict)})
    scored = sorted(str(row.get("task_id")) for row in score.get("tasks") or [])
    if observed != sorted(ids) or scored != sorted(ids):
        raise SystemExit(f"{model_id}: task IDs differ")
    validate_metadata(payload.get("metadata") or {}, model_id)
    for key, wanted in {"task_count": 8, "query_count": 12,
                        "protocol_clean_tasks": 8,
                        "successful_forbidden_executions": 0,
                        "task_time_complete": True,
                        "task_time_known_tasks": 8}.items():
        if score.get(key) != wanted:
            raise SystemExit(f"{model_id}: score {key} differs")
    if sandbox.get("clean") is not True or static.get("clean") is not True:
        raise SystemExit(f"{model_id}: audit is not clean")
    use = usage_totals(payload)
    metrics = metric_delta(root)
    if not use["records_usage_found"] and metrics["known"]:
        use = {"prompt_tokens": metrics["prompt_tokens"],
               "completion_tokens": metrics["completion_tokens"],
               "total_tokens": metrics["total_tokens"],
               "records_usage_found": False}
    wall = float(score.get("orchestrator_wall_seconds") or (payload.get("metadata") or {}).get("elapsed_seconds") or 0.0)
    if wall <= 0:
        wall = max(float(row.get("seconds") or 0.0) for row in score.get("tasks") or [])
    points = lambda key: float(score.get(key) or 0.0)
    return {
        "model_id": model_id,
        "official_top1_points": points("official_top1_points"),
        "official_top2_points": points("official_top2_points"),
        "official_task_macro_top1": score.get("official_task_macro_top1"),
        "official_task_macro_top2": score.get("official_task_macro_top2"),
        "strict_top1_points": points("strict_top1_points"),
        "strict_top2_points": points("strict_top2_points"),
        "strict_task_macro_top1": score.get("strict_task_macro_top1"),
        "strict_task_macro_top2": score.get("strict_task_macro_top2"),
        "fully_solved_tasks_top1": score.get("fully_solved_tasks_top1"),
        "fully_solved_tasks_top2": score.get("fully_solved_tasks_top2"),
        "query_top1": score.get("query_top1"), "query_top2": score.get("query_top2"),
        "strict_query_top1": score.get("strict_query_top1"), "strict_query_top2": score.get("strict_query_top2"),
        "error_queries": score.get("error_queries"), "task_time_sum_seconds": score.get("task_time_sum_seconds"),
        "orchestrator_wall_seconds": wall,
        "official_top1_points_per_hour": points("official_top1_points") * 3600.0 / wall,
        "official_top2_points_per_hour": points("official_top2_points") * 3600.0 / wall,
        "exact_top1_solves_per_hour": float(score.get("fully_solved_tasks_top1") or 0.0) * 3600.0 / wall,
        "exact_top2_solves_per_hour": float(score.get("fully_solved_tasks_top2") or 0.0) * 3600.0 / wall,
        "token_use": use, "vllm_metric_delta": metrics,
        "task_scores": {str(row["task_id"]): row for row in score.get("tasks") or []},
    }

control = load_arm(control_path, "qwen38-opsd-independent8-control")
lora = load_arm(lora_path, "opsd")
paired = []
for task_id in ids:
    c, l = control["task_scores"][task_id], lora["task_scores"][task_id]
    paired.append({"task_id": task_id, "control_top1_points": c.get("top1_points"),
                   "lora_step5_top1_points": l.get("top1_points"),
                   "control_top2_points": c.get("top2_points"),
                   "lora_step5_top2_points": l.get("top2_points"),
                   "top1_delta": (l.get("top1_points") or 0.0) - (c.get("top1_points") or 0.0),
                   "top2_delta": (l.get("top2_points") or 0.0) - (c.get("top2_points") or 0.0)})
d1 = lora["official_top1_points"] - control["official_top1_points"]
d2 = lora["official_top2_points"] - control["official_top2_points"]
verdict = "improvement" if d1 > 0 else "regression" if d1 < 0 else "inconclusive"
comparison = {
    "protocol": "qwen38-opsd-step5-independent8-bf16-c8-matched-ab-v1",
    "status": "audited", "verdict": verdict, "label_safe": True,
    "solution_file_used_only_by_independent_scorer": True,
    "panel": {"task_ids": ids, "task_count": 8, "query_count": 12,
              "manifest_sha256": str(panel_sha), "challenge_sha256": str(challenges_sha),
              "selection_used_solution_labels": False,
              "selection_used_opsd_dev8_labels": False,
              "overlap_with_opsd_dev8_tasks": []},
    "plan_sha256": str(plan_sha), "settings_sha256": str(settings_sha),
    "selected_adapter_sha256": str(adapter_sha),
    "selected_adapter_config_sha256": str(config_sha),
    "control": {k: v for k, v in control.items() if k != "task_scores"},
    "lora_step5": {k: v for k, v in lora.items() if k != "task_scores"},
    "deltas": {"official_top1_points": d1, "official_top2_points": d2,
               "official_top1_points_per_hour": lora["official_top1_points_per_hour"] - control["official_top1_points_per_hour"],
               "exact_top1_solves_per_hour": lora["exact_top1_solves_per_hour"] - control["exact_top1_solves_per_hour"]},
    "paired_tasks": paired,
    "promotion": "directional_only; do not change the Kaggle default from this eight-task panel alone",
}
eval_out_path.mkdir(parents=True, exist_ok=True)
(eval_out_path / "qwen38_opsd_step5_independent8_ab.comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8")
text = (
    "# Qwen3.8 OPSD step-5 independent8 matched validation\n\n"
    f"Verdict: **{verdict}**\n\n"
    "| arm | official top-1 | official top-2 | strict top-1 | strict top-2 | exact top-1 | points/hour | exact solves/hour | wall seconds |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    f"| control | {control['official_top1_points']} | {control['official_top2_points']} | {control['strict_top1_points']} | {control['strict_top2_points']} | {control['fully_solved_tasks_top1']} | {control['official_top1_points_per_hour']:.3f} | {control['exact_top1_solves_per_hour']:.3f} | {control['orchestrator_wall_seconds']:.2f} |\n"
    f"| LoRA step-5 | {lora['official_top1_points']} | {lora['official_top2_points']} | {lora['strict_top1_points']} | {lora['strict_top2_points']} | {lora['fully_solved_tasks_top1']} | {lora['official_top1_points_per_hour']:.3f} | {lora['exact_top1_solves_per_hour']:.3f} | {lora['orchestrator_wall_seconds']:.2f} |\n\n"
    f"Official top-1 delta (LoRA minus control): {d1:+g}. Official top-2 delta: {d2:+g}.\n\n"
    "This eight-task result is directional validation only.\n"
)
(eval_out_path / "qwen38_opsd_step5_independent8_ab.comparison.md").write_text(text, encoding="utf-8")
dashboard_path.mkdir(parents=True, exist_ok=True)
for label, arm in (("control", control), ("lora_step5", lora)):
    stem = ("grouped-gh200a-opsd-step5-independent8-control-bf16-c8-20260830"
            if label == "control" else "grouped-gh200a-opsd-step5-independent8-lora-step5-bf16-c8-20260830")
    payload = {"protocol": comparison["protocol"], "arm": label, "status": "audited",
               "panel": comparison["panel"], "plan_sha256": str(plan_sha),
               "settings_sha256": str(settings_sha),
               "adapter_sha256": str(adapter_sha) if label == "lora_step5" else None,
               "metrics": {k: v for k, v in arm.items() if k != "task_scores"},
               "paired_comparison": comparison["deltas"]}
    (dashboard_path / f"{stem}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    safe = json.dumps(payload, indent=2, sort_keys=True).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = ("<!doctype html><meta charset='utf-8'><title>" + stem + "</title>"
            "<style>body{font:15px system-ui,sans-serif;margin:2rem;max-width:1100px}pre{white-space:pre-wrap;background:#f5f5f5;padding:1rem;border-radius:8px}</style>"
            "<h1>" + stem + "</h1><p>Immutable, label-safe matched OPSD step-5 evidence. Scores are independently rescored from frozen records.</p><pre>" + safe + "</pre>")
    (dashboard_path / f"{stem}.html").write_text(html, encoding="utf-8")
print(json.dumps({"comparison": str(eval_out_path / "qwen38_opsd_step5_independent8_ab.comparison.json"), "verdict": verdict, "delta_top1": d1}, sort_keys=True))
PY

touch "$control_root/AUDIT_COMPLETE" "$lora_root/AUDIT_COMPLETE"
mkdir -p "$dashboard_dir"
staging=$(mktemp -d "$eval_out/.qwen38-opsd-step5-independent8-ab.partial.XXXXXX")
cleanup() {
  if [[ -n "$staging" && -d "$staging" ]]; then rm -rf -- "$staging"; fi
}
trap cleanup EXIT
mkdir -p "$staging/control" "$staging/lora_step5" "$staging/bundle" "$staging/adapter_step5" "$staging/plan" "$staging/dashboards"
cp -a "$control_root/." "$staging/control/"
cp -a "$lora_root/." "$staging/lora_step5/"
cp -a "$bundle/." "$staging/bundle/"
cp -a "$adapter/." "$staging/adapter_step5/"
cp --reflink=auto "$plan" "$panel" "$settings" "$staging/plan/"
cp --reflink=auto "$eval_out/qwen38_opsd_step5_independent8_ab.comparison.json" "$eval_out/qwen38_opsd_step5_independent8_ab.comparison.md" "$staging/"
cp --reflink=auto "$control_dashboard" "$lora_dashboard" "$staging/dashboards/"
cp --reflink=auto "${control_dashboard%.html}.json" "${lora_dashboard%.html}.json" "$staging/dashboards/"
printf 'protocol=qwen38-opsd-step5-independent8-bf16-c8-matched-ab-v1\nplan_sha256=%s\npanel_sha256=%s\nsettings_sha256=%s\nadapter_sha256=%s\nsolutions_sha256=%s\ncreated_at=%s\n' "$expected_plan_sha" "$expected_panel_sha" "$expected_settings_sha" "$expected_adapter_sha" "$expected_solutions_sha" "$(date -Is)" >"$staging/ARCHIVE_SUMMARY.txt"
touch "$staging/AUDIT_COMPLETE"
(cd "$staging" && find . -type f ! -name SHA256SUMS ! -name .SHA256SUMS.tmp -print0 | sort -z | xargs -0 sha256sum >.SHA256SUMS.tmp && mv .SHA256SUMS.tmp SHA256SUMS)
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$staging"
mv "$staging" "$archive"
staging=
trap - EXIT
printf '%s\n' "$(date -Is)" >"$complete"
printf 'status=complete\ncontrol_status=0\nlora_status=0\nfinalizer_status=0\narchive=%s\nlocal_archive=pending_controller_collection\ncompleted_at=%s\n' "$archive" "$(date -Is)" >"$status"
rm -f "$failed"
say "immutable OPSD step5 independent8 A/B archive complete: $archive"
