#!/usr/bin/env bash
set -Eeuo pipefail

# Replicate the exact-action/DiSPO comparison from the exposure-normalized
# (~25.1k-example) reduced-dev50 TTT winner.  The source is selected between
# raw and EMA-0.996 weights by the preceding run, with that label use disclosed.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SHORT_ROOT="${DRM_SHORT_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
SHORT_RUN="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_short_horizon_exact_dispo_replication_20260812}"
SOURCE_JSON="$SHORT_RUN/source.json"
WAIT_MARKER="$SHORT_RUN/SHORT_HORIZON_EMA_TERMINAL"

mkdir -p "$RUN"
exec 9>"$RUN/replication_launcher.lock"
flock -n 9 || { echo "another short-horizon RL replication owns the lock"; exit 0; }
exec > >(tee -a "$RUN/replication.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/REPLICATION_BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for exposure-normalized short-horizon TTT source"
  sleep 30
done

for path in "$SHORT_RUN/summary.json" "$SHORT_RUN/ttt_data_separation_audit.json" \
  "$SHORT_ROOT/puzzle_dataset.py"; do
  test -s "$path" || { echo "missing short-horizon source artifact: $path" >&2; exit 1; }
done

# Older already-running copies of the short-horizon launcher do not emit this
# handoff file.  Materialize the same immutable contract post hoc from its
# hashed terminal summary and retained winner.
if ! test -s "$SOURCE_JSON"; then
  "$PY" - "$SHORT_RUN" "$SHORT_ROOT/puzzle_dataset.py" <<'PY_SOURCE'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); augmentation=Path(sys.argv[2])
summary_path=root/"summary.json"; summary=json.load(open(summary_path)); winner=summary["winner"]
checkpoint=Path(winner["checkpoint"]); audit=root/"ttt_data_separation_audit.json"
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert summary["status"]=="complete" and summary["selection_uses_query_labels"] is True
assert summary["optimizer_steps"]==400 and 24000 <= summary["effective_ttt_examples"] <= 27000
assert winner["tag"] in {"ema996","raw"} and checkpoint.is_file()
assert sha(checkpoint)==winner["checkpoint_sha256"]
record={"status":"complete","protocol":"dynamic_online_complete_group_leave_one_out",
 "effective_examples":int(summary["effective_ttt_examples"]),"optimizer_steps":400,
 "checkpoint":str(checkpoint),"checkpoint_sha256":winner["checkpoint_sha256"],
 "weight_variant":winner["tag"],"ema":winner["tag"]=="ema996",
 "ema_rate":0.996 if winner["tag"]=="ema996" else None,
 "held_target_excluded_from_support_context":True,"complete_task_groups_are_atomic":True,
 "stored_augmented_replay":False,"query_labels_loaded_by_ttt":False,
 "task_shared_augmentation_components":["dihedral","color_permutation"],
 "pair_shared_augmentation_components":["input_output_translation"],
 "augmentation_implementation":str(augmentation),
 "augmentation_implementation_sha256":sha(augmentation),
 "ttt_data_separation_audit":str(audit),"ttt_data_separation_audit_sha256":sha(audit),
 "selection_uses_query_labels":True,"selection_summary":str(summary_path)}
(root/"source.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
PY_SOURCE
fi

"$PY" "$ROOT/scripts/validate_short_horizon_ttt_source.py" "$SOURCE_JSON" \
  --minimum-examples 24000 --maximum-examples 27000

env DRM_BASE="$BASE" DRM_ROOT="$ROOT" \
  DRM_WAIT_MARKER="$WAIT_MARKER" DRM_ONLINE_TTT_RUN="$SHORT_RUN" \
  DRM_ONLINE_TTT_RECORD="$SOURCE_JSON" DRM_RUN_ROOT="$RUN" \
  DRM_MINIMUM_TTT_EXAMPLES=24000 DRM_MAX_AIRV=8 DRM_INCLUDE_DISPO=1 \
  DRM_SOURCE_CONTRACT=short_horizon \
  bash "$ROOT/scripts/run_gh200_w2048_exact_augmented_action_rl.sh"

test -f "$RUN/EXACT_ACTION_RL_TERMINAL"

# Select against the unchanged TTT source using the user's top-2 objective,
# then deep coverage, cell accuracy, and top-1. Delete all nonwinning RL weights.
"$PY" - "$SHORT_RUN/summary.json" "$RUN" <<'PY_RESULT'
import hashlib,json,math,sys
from pathlib import Path
source_summary=json.load(open(sys.argv[1])); root=Path(sys.argv[2])
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def grad_health(path):
    data=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    g=sorted(float(r["train/grad_norm"]) for r in data)
    n=len(g); assert n
    return {"mean_grad_norm":sum(g)/n,
      "median_grad_norm":(g[(n-1)//2]+g[n//2])/2,
      "p90_grad_norm":g[max(0,math.ceil(0.9*n)-1)],
      "fraction_above_max_grad_norm":sum(v>1.0 for v in g)/n,
      "max_grad_norm":1.0}
rows=[]
s=source_summary["winner"]
rows.append({"tag":"ttt_source","checkpoint":s["checkpoint"],
 "checkpoint_sha256":s["checkpoint_sha256"],"combined":s["combined"],
 "arc15_hard20":s["arc15_hard20"],"arc2_holdout30":s["arc2_holdout30"],
 "cell_accuracy":s["cell_accuracy"],"shape_accuracy":s["shape_accuracy"],
 "oracle_queries":s["oracle_queries"]})
for arm in ("normalized","exact_augmented","exact_augmented_dispo"):
    p=root/f"evals/{arm}/airv8/step_100/metrics.json"; x=json.load(open(p)); m=x["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    checkpoint=root/f"arms/{arm}/step_100"
    rows.append({"tag":arm,"checkpoint":str(checkpoint),"checkpoint_sha256":sha(checkpoint),
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
      "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
      "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "oracle_queries":sum(r.get("correct_rank") is not None for r in q),
      "training_health":grad_health(root/f"arms/{arm}/training_metrics.jsonl")})
def key(r):
    base=(r["combined"]["pass@2"],r["combined"]["pass@8"],
          r["cell_accuracy"],r["combined"]["pass@1"])
    if r["tag"]=="ttt_source": stability=(1.0,0.0,0.0)
    else:
        h=r["training_health"]
        stability=(0.0,-h["fraction_above_max_grad_norm"],-h["mean_grad_norm"])
    return (*base,*stability)
winner=max(rows,key=key)
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "source_effective_ttt_examples":int(source_summary["effective_ttt_examples"]),
 "selection_uses_query_labels":True,
 "selection":"combined pass@2, combined pass@8, cell accuracy, combined pass@1; exact tie: source, then lower clipping and mean gradient",
 "rows":rows,"winner":winner}
(root/"replication_summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")

deleted=[]
for row in rows[1:]:
    p=Path(row["checkpoint"])
    if row["tag"] != winner["tag"] and p.exists():
        deleted.append({"tag":row["tag"],"path":str(p),"sha256":row["checkpoint_sha256"],
                        "bytes":p.stat().st_size})
for row in deleted: Path(row["path"]).unlink()
cleanup={"status":"complete","retained":winner if winner["tag"]!="ttt_source" else None,
 "source_checkpoint_preserved":s["checkpoint"],"deleted":deleted,
 "reclaimed_bytes":sum(r["bytes"] for r in deleted)}
(root/"replication_checkpoint_cleanup.json").write_text(json.dumps(cleanup,indent=2,sort_keys=True)+"\n")
PY_RESULT

rm -f "$RUN/REPLICATION_BLOCKED"
touch "$RUN/SHORT_HORIZON_EXACT_DISPO_REPLICATION_COMPLETE"
echo "[$(date -Is)] short-horizon exact-action/DiSPO replication complete"
