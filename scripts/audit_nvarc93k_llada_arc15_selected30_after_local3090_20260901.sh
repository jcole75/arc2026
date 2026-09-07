#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
unit=arc-local3090-nvarc93k-arc15-hard51-80-after-current-20260901.service
nvarc=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard51_80_local3090_20260901
llada=/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard51_80_selected30_ttt16_source_20260901
challenge=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
audit=$repo/scripts/audit_nvarc93k_llada_positive3_gate.py
archive=/media/jcole75/8T/arc2026-runs/nvarc93k_plus_llada_arc15_hard51_80_selected30_complement_audit_20260901
stage=${archive}.partial
task_ids=$(printf 'task_%s,' $(seq 51 80))
task_ids=${task_ids%,}

while systemctl --user is-active --quiet "$unit"; do
  sleep 30
done

[[ ! -e "$archive" && ! -e "$stage" ]]
[[ -f "$nvarc/QUALITY_EVIDENCE_COMPLETE" && -f "$nvarc/SHA256SUMS" ]]
[[ "$(jq -r '.status' "$nvarc/SOURCE_AUDIT.json")" == complete_with_standard_fallbacks ]]
[[ "$(jq -r '.quality_evidence' "$nvarc/SOURCE_AUDIT.json")" == true ]]
[[ -f "$llada/AUDIT_COMPLETE" && -f "$llada/SHA256SUMS" ]]
[[ "$(sha256sum "$llada/SHA256SUMS" | cut -d' ' -f1)" == 6e9c31b0598ba96e514f4be8457051433bdf6f35a832f182a55bf4ef8a28be3c ]]
(cd "$nvarc" && sha256sum -c --quiet SHA256SUMS)
(cd "$llada" && sha256sum -c --quiet SHA256SUMS)

mkdir -p "$stage"
for policy in hard-missing fixed-second fixed-second-llada2; do
  python3 "$audit" \
    --nvarc-run "$nvarc" \
    --llada-archive "$llada" \
    --llada-run-subdir run \
    --challenges "$challenge" \
    --solutions "$solutions" \
    --task-ids "$task_ids" \
    --llada-step 16 \
    --merge-policy "$policy" \
    --allow-canonical-default-missing \
    --output-dir "$stage/$policy"
done

python3 - "$stage" "$nvarc" "$llada" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

stage = Path(sys.argv[1])
nvarc = Path(sys.argv[2])
llada = Path(sys.argv[3])
policies = ("hard-missing", "fixed-second", "fixed-second-llada2")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def subset(rows, task_ids):
    selected = [row for row in rows if row["task_id"] in task_ids]
    return {
        "official_top1_points": sum(row["top1_points"] for row in selected),
        "official_top2_points": sum(row["top2_points"] for row in selected),
        "exact_top1": sum(bool(row["exact_top1"]) for row in selected),
        "exact_top2": sum(bool(row["exact_top2"]) for row in selected),
        "query_hits_top1": sum(row["query_hits_top1"] for row in selected),
        "query_hits_top2": sum(row["query_hits_top2"] for row in selected),
        "query_count": sum(row["query_count"] for row in selected),
        "task_count": len(selected),
    }

dev_ids = {f"task_{value}" for value in range(51, 61)}
confirm_ids = {f"task_{value}" for value in range(61, 81)}
arms = {}
for policy in policies:
    report = json.loads((stage / policy / "report.json").read_text())
    baseline_dev = subset(report["baseline"]["tasks"], dev_ids)
    baseline_confirm = subset(report["baseline"]["tasks"], confirm_ids)
    merged_dev = subset(report["merged"]["tasks"], dev_ids)
    merged_confirm = subset(report["merged"]["tasks"], confirm_ids)
    arms[policy] = {
        "full30": {
            "baseline": subset(report["baseline"]["tasks"], dev_ids | confirm_ids),
            "merged": subset(report["merged"]["tasks"], dev_ids | confirm_ids),
            "gained_query_keys": report["gained_query_keys"],
            "lost_query_keys": report["lost_query_keys"],
        },
        "selection_dev10": {
            "baseline": baseline_dev,
            "merged": merged_dev,
            "delta_top2": merged_dev["official_top2_points"] - baseline_dev["official_top2_points"],
        },
        "untouched_confirm20": {
            "baseline": baseline_confirm,
            "merged": merged_confirm,
            "delta_top2": merged_confirm["official_top2_points"] - baseline_confirm["official_top2_points"],
        },
        "protocol_clean": not report["forbidden_changes"],
    }

eligible = [
    policy for policy, row in arms.items()
    if row["protocol_clean"]
    and row["untouched_confirm20"]["delta_top2"] > 0
    and not [key for key in row["full30"]["lost_query_keys"] if key.startswith(tuple(f"task_{n}_" for n in range(61, 81)))]
]
decision = {
    "schema_version": "nvarc93k-llada-arc15-selected30-complement-audit-v1",
    "status": "complete",
    "panel_role": {
        "task_51_60": "LLaDA setting-selection development panel",
        "task_61_80": "untouched confirmation panel used for promotion",
        "full30": "descriptive only; not an unbiased promotion panel",
    },
    "generation_used_test_labels": False,
    "routing_used_test_labels": False,
    "offline_scorer_used_test_labels": True,
    "arms": arms,
    "promotion": {
        "eligible_policies": eligible,
        "approved": bool(eligible),
        "rule": "strictly positive official top2 delta on untouched confirm20, no lost confirm query, protocol clean",
    },
    "sources": {
        "nvarc_sha256sums_sha256": sha256(nvarc / "SHA256SUMS"),
        "llada_sha256sums_sha256": sha256(llada / "SHA256SUMS"),
    },
}
(stage / "COMPLEMENT_DECISION.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
print(json.dumps(decision["promotion"], sort_keys=True))
PY

install -d "$stage/provenance"
install -m 0444 "$0" "$audit" "$stage/provenance/"
python3 - "$stage" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = []
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}:
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n")
PY
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
sha256sum "$stage/SHA256SUMS" >"$stage/AUDIT_COMPLETE"
mv "$stage" "$archive"
chmod -R a-w "$archive"
