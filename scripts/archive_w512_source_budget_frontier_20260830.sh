#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
source_root=$repo/eval_out/w512_candidate_verifier_source_budget_frontier_20260830
policy_archive=/media/jcole75/8T/arc2026-runs/w512_candidate_verifier_expanded_policy_gate_v1_20260830
archive=/media/jcole75/8T/arc2026-runs/w512_candidate_verifier_source_budget_frontier_v1_20260830
plan=$repo/docs/experiments/w512_candidate_verifier_source_budget_frontier_plan_20260830.json
analyzer=$repo/scripts/analyze_w512_source_budget_frontier.py
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

[[ ! -e "$archive" ]] || { echo "archive already exists: $archive" >&2; exit 2; }
[[ -s "$source_root/frontier.json" ]]
[[ -s "$plan" && -s "$analyzer" && -s "$solutions" ]]

stage=$(mktemp -d /media/jcole75/8T/arc2026-runs/.w512-source-budget-frontier.XXXXXX)
cleanup() { rm -rf -- "$stage"; }
trap cleanup EXIT

cp -- "$source_root/frontier.json" "$stage/frontier.json"
cp -- "$plan" "$stage/plan.json"
cp -- "$analyzer" "$stage/analyze_w512_source_budget_frontier.py"

python3 - "$stage" "$policy_archive" "$solutions" <<'PY'
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


stage = Path(sys.argv[1])
policy = Path(sys.argv[2])
solutions = Path(sys.argv[3])
plan = json.loads((stage / "plan.json").read_text())
frontier = json.loads((stage / "frontier.json").read_text())

inputs = {
    "candidate_bank": policy / "candidate_bank.json",
    "rankings": policy / "merged_rankings.json",
    "receipt": policy / "merged_receipt.json",
    "split": policy / "paired_split.json",
}
expected = plan["inputs"]
for key, path in inputs.items():
    actual = digest(path)
    required = expected[f"{key}_sha256"]
    if actual != required:
        raise SystemExit(f"{key} drift: {actual} != {required}")

if frontier["confirmation_labels_used_for_selection"] is not False:
    raise SystemExit("confirmation labels were used for selection")
if frontier["rankings_frozen_before_frontier_scoring"] is not True:
    raise SystemExit("rankings were not frozen before scoring")
if frontier["selection_panel"] != "dev15":
    raise SystemExit("frontier was not selected on dev15")

expected_rows = {
    "0": ([], 15.166666666666666, 13, 24),
    "1": (["gh200b_pre24k"], 19.166666666666668, 17, 32),
    "2": (["gh200b_pre24k", "gh200b_pre32k"], 20.166666666666668, 18, 33),
    "3": (
        ["a_phase2_32k", "gh200b_pre24k", "gh200b_pre32k"],
        20.166666666666668,
        18,
        33,
    ),
}
summary_rows = []
for budget, (sources, points, exact, hits) in expected_rows.items():
    row = frontier["by_budget"][budget]["selected_on_dev15"]
    metric = row["panels"]["full30"]["hybrid_top2"]
    if row["extra_sources"] != sources:
        raise SystemExit(f"budget {budget} source mismatch")
    if abs(metric["official_points"] - points) > 1e-12:
        raise SystemExit(f"budget {budget} point mismatch")
    if metric["fully_solved_tasks"] != exact or metric["query_hits"] != hits:
        raise SystemExit(f"budget {budget} coverage mismatch")
    summary_rows.append(
        {
            "extra_source_budget": int(budget),
            "selected_sources": sources,
            "dev15": row["panels"]["dev15"]["hybrid_top2"],
            "confirm15": row["panels"]["confirm15"]["hybrid_top2"],
            "full30": metric,
            "full30_candidate_oracle": row["panels"]["full30"]["candidate_oracle"],
        }
    )

receipt = {
    "format_version": 1,
    "protocol": "w512-source-budget-frontier-terminal-audit-v1",
    "status": "complete",
    "selection_panel": "dev15",
    "confirmation_labels_used_for_selection": False,
    "rankings_frozen_before_solution_scoring": True,
    "frontier_sha256": digest(stage / "frontier.json"),
    "plan_sha256": digest(stage / "plan.json"),
    "analyzer_sha256": digest(stage / "analyze_w512_source_budget_frontier.py"),
    "solutions_sha256": digest(solutions),
    "input_artifacts": {key: {"path": str(path), "sha256": digest(path)} for key, path in inputs.items()},
    "selected_rows": summary_rows,
    "decision": "One complementary pre24K source retains four of the five promoted verifier points; adding pre32K retains the full five-point gain.",
    "deployment_warning": "Source count is only a first cost proxy; L4 generation wall time and verifier runtime remain promotion gates.",
}
(stage / "audit_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")

lines = [
    "# W512 conjoint verifier source-budget frontier",
    "",
    "Selection used dev15 only; confirm15 was opened only for reporting after each source subset had been selected.",
    "",
    "| Extra sources | Selected sources | Dev points | Confirm points | Full30 points | Exact tasks | Query hits |",
    "|---:|---|---:|---:|---:|---:|---:|",
]
for row in summary_rows:
    lines.append(
        f"| {row['extra_source_budget']} | {', '.join(row['selected_sources']) or 'none'} "
        f"| {row['dev15']['official_points']:.4f}/15 "
        f"| {row['confirm15']['official_points']:.4f}/15 "
        f"| {row['full30']['official_points']:.4f}/30 "
        f"| {row['full30']['fully_solved_tasks']}/30 "
        f"| {row['full30']['query_hits']}/50 |"
    )
lines += [
    "",
    "The single-source result retains a +4.0 point gain over the preserved primary. The two-source result retains the complete +5.0 point promoted verifier gain.",
    "This does not prove Kaggle feasibility: the complementary sources must still be generated within the 12-hour L4 budget.",
]
(stage / "README.md").write_text("\n".join(lines) + "\n")
(stage / "AUDIT_COMPLETE").write_text("w512-source-budget-frontier-terminal-audit-v1\n")
PY

(
  cd "$stage"
  find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c SHA256SUMS
)
chmod -R a-w "$stage"
mv -- "$stage" "$archive"
trap - EXIT
printf '%s\n' "$archive"
