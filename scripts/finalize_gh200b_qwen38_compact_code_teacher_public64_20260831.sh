#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_compact_code_teacher_public64_c8_gh200b_retry2_20260831
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-compact-code-teacher-public64-retry2-20260831
archive=/media/jcole75/8T/arc2026-runs/qwen38_compact_code_teacher_public64_c8_gh200b_retry2_20260831
challenges=$repo/data/arc-agi-2_training_challenges.json
solutions=$repo/data/arc-agi-2_training_solutions.json
holdout_challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
pilot=$repo/work/teacher_corpora/opencode_verified_public_arc2_pilot_20260831
prior_archive=/media/jcole75/8T/arc2026-runs/qwen38_wikiskill_public_validation8_ab_gh200b_20260830
scorer=$prior_archive/independent_rescore_opencode_records.py
sandbox_auditor=$prior_archive/audit_opencode_sandbox_run.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]
for required in "$challenges" "$solutions" "$holdout_challenges" "$pilot/receipt.json" "$scorer" "$sandbox_auditor"; do
  [[ -s "$required" ]]
done

say 'waiting for public64 compact-code teacher generation'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/GENERATION_COMPLETE'"; then
    terminal=complete
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    terminal=failed
    break
  fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-compact-code-public64-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle" "$work/scripts" "$work/src/modules"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
cmp --silent "$repo/src/modules/arc_tools.py" "$work/frozen_bundle/src/modules/arc_tools.py"
cp --reflink=auto "$work/frozen_bundle/src/modules/arc_tools.py" "$work/src/modules/arc_tools.py"
cp --reflink=auto "$scorer" "$sandbox_auditor" "$work/"
cp --reflink=auto \
  scripts/build_verified_opencode_teacher_corpus.py \
  scripts/finalize_gh200b_qwen38_compact_code_teacher_public64_20260831.sh \
  "$work/scripts/"
python3 - "$work/scripts/build_verified_opencode_teacher_corpus.py" "$work/src/modules/arc_tools.py" <<'PY'
from pathlib import Path
import sys

builder = Path(sys.argv[1]).resolve()
runtime = Path(sys.argv[2]).resolve()
assert builder.parents[1] / "src/modules/arc_tools.py" == runtime
assert runtime.is_file()
PY
printf '%s\n' "$terminal" >"$work/REMOTE_TERMINAL_STATUS"

if [[ -s "$work/run/final.records.json" ]]; then
  python3 "$work/independent_rescore_opencode_records.py" \
    --records "$work/run/final.records.json" \
    --solutions "$solutions" \
    --output "$work/independent_public_score.json"
  set +e
  python3 "$work/audit_opencode_sandbox_run.py" \
    --records "$work/run/final.records.json" \
    --challenges "$challenges" \
    --scratch-root "$work/run/scratch" \
    --runtime-tool "$work/frozen_bundle/src/modules/arc_tools.py" \
    --output "$work/sandbox_audit.json"
  sandbox_rc=$?
  set -e
  printf '%s\n' "$sandbox_rc" >"$work/sandbox_audit_exit.txt"

  python3 "$work/scripts/build_verified_opencode_teacher_corpus.py" \
    --records /media/jcole75/8T/arc2026-runs/qwen38_wikiskill_public_validation8_ab_gh200b_20260830/control/run/records.json \
    --records /media/jcole75/8T/arc2026-runs/qwen38_wikiskill_public_validation8_ab_gh200b_20260830/treatment/run/records.json \
    --records /media/jcole75/8T/arc2026-runs/qwen38_opsd_selected_lora_gate_step5_dev8_gh200b_20260829/records.json \
    --records "$work/run/final.records.json" \
    --challenges "$challenges" \
    --solutions "$solutions" \
    --forbidden-holdout-challenges "$holdout_challenges" \
    --output-dir "$work/verified_corpus" \
    >"$work/corpus_builder_stdout.json"

  python3 - "$work" "$pilot/receipt.json" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
pilot = json.loads(Path(sys.argv[2]).read_text())
score = json.loads((root / "independent_public_score.json").read_text())
audit = json.loads((root / "sandbox_audit.json").read_text())
corpus = json.loads((root / "verified_corpus/receipt.json").read_text())
records = json.loads((root / "run/final.records.json").read_text())
metadata = records.get("metadata") or {}
wall = float(score["orchestrator_wall_seconds"] or metadata.get("elapsed_seconds") or 0.0)
exact = int(score["fully_solved_tasks_top2"])
rate = exact / (wall / 3600.0) if wall > 0 else 0.0
pilot_ids = set(pilot["selected_task_ids"])
merged_ids = set(corpus["selected_task_ids"])
new_ids = sorted(merged_ids - pilot_ids)
gate = (
    exact >= 32
    and rate >= 12.0
    and score["successful_forbidden_executions"] == 0
    and audit["clean"]
)
summary = {
    "status": "complete" if (root / "run/GENERATION_COMPLETE").exists() else "partial_failed",
    "panel_role": "ease_weighted_public_training_teacher_generation_not_unbiased_evaluation",
    "attempted_tasks": score["task_count"],
    "query_count": score["query_count"],
    "official_top1_points": score["official_top1_points"],
    "official_top2_points": score["official_top2_points"],
    "strict_top1_points": score["strict_top1_points"],
    "strict_top2_points": score["strict_top2_points"],
    "exact_top1_tasks": score["fully_solved_tasks_top1"],
    "exact_top2_tasks": exact,
    "query_top1_hits": score["query_top1"],
    "query_top2_hits": score["query_top2"],
    "error_queries": score["error_queries"],
    "wall_seconds": wall,
    "exact_top2_tasks_per_accelerator_hour": rate,
    "sandbox_clean": audit["clean"],
    "successful_forbidden_executions": score["successful_forbidden_executions"],
    "pilot_selected_tasks": len(pilot_ids),
    "merged_selected_tasks": len(merged_ids),
    "new_verified_teacher_tasks": len(new_ids),
    "new_verified_teacher_task_ids": new_ids,
    "promote_compact_27b_sft": gate,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
PY
else
  printf '{"status":"failed_without_records","promote_compact_27b_sft":false}\n' >"$work/summary.json"
fi

touch "$work/AUDIT_COMPLETE"
manifest=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
stage=
say "immutable public64 compact-code archive complete: $archive"
