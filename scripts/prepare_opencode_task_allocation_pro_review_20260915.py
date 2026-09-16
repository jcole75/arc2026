#!/usr/bin/env python3
"""Build a sealed GPT-6 Pro packet for task-selection experiment planning."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/experiments/pro_reviews/20260915_task_allocation_adjudication"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs")
INPUTS = {
    "three_seed_result.json": ROOT / "docs/experiments/opencode_visible_sjf_three_seed_terminal_20260914.json",
    "three_seed_decision.md": ROOT / "docs/experiments/opencode_visible_sjf_three_seed_decision_20260914.md",
    "research_to_experiment.md": ROOT / "docs/experiments/opencode_admission_order_research_20260914.md",
    "dev21_censored_outcomes.json": ARCHIVE / "opencode_harness_c15_dev21_censored_outcomes_20260914_v1.json",
    "label_free_orders.json": ARCHIVE / "opencode_harness_selection_public30_admission_orders_seed20260914_v1.json",
    "label_free_features.json": ARCHIVE / "opencode_harness_selection_public30_visible_features_20260913.json",
}


PROMPT = """# GPT-6 Pro task-selection and compute-allocation adjudication

Act as a skeptical experiment designer for our fixed-model OpenCode/RLM ARC-2 solver. This is an offline development review. No query outcome or task ID may become a live solver feature. Separate facts from mechanism hypotheses and do not treat censored or unstarted tasks as failures.

Current objective: maximize official top-2 correct test outputs per startup-through-cleanup charged hour. The competition runner has more tasks than concurrent slots and continuously admits replacements. We cannot finish all tasks, so admission order and per-task compute allocation may matter. The current active solver policy is independently being replicated; do not recommend changing its frozen runs.

Observed prospective admission-order evidence on one exposed public30 panel, three paired seeds, one charged hour per arm:

- Challenge order: 28/129 correct top-2 outputs across three runs, 9.33/hour.
- Ascending visible grid-cell count: 29/129, 9.67/hour, a +3.6% aggregate difference.
- Seed deltas for size minus challenge: +2, 0, -1 outputs.
- Fully solved tasks across runs: 20 size versus 16 challenge, but output-weighted score is primary.
- Size reached the paired control's terminal output count at least 20% earlier on two seeds, but never reached it on the third.
- Size-order first waves were not more accurate: 7/22, 6/22, 5 outputs versus challenge 8/24, 7/24, 5.
- Returned-task visible-size/runtime Spearman correlations across six arms ranged from -0.21 to +0.12 and are conditioned on selection/censoring.
- The task-cluster bootstrap conditional on these seeds is [-4.67,+5.00] outputs/run; it is not seed uncertainty.
- A task-disjoint selector-eligible table has only 21 tasks. Historical runs returned 10/21 and 7/21, leaving 11 and 14 censored; only 3-4 observed completed failures per run. No selector has been fitted.

The attached packet includes the sealed three-seed receipt, decision note, primary-paper applicability note, label-free feature/order receipts, and the censored outcome table. The current strongest rescue policy differs from the older solver used in the SJF comparison, so any new selection policy must be retested prospectively after the solver policy is frozen. Query labels remain host-only retrospective outcomes.

Please decide:

1. Should we reject visible-size SJF, retain it only as a weak prior, or spend another paired run on it? State the decision-changing evidence.
2. What is the single highest-information, low-cost next selection/compute-allocation experiment after the rescue replication selects a solver baseline? Compare at least: challenge order; seeded random sensitivity; a coarse exploration-preserving visible-feature schedule; a cheap early training-progress probe; and per-task time allocation/timeout policies.
3. Specify the smallest prospective 30-task continuous-admission treatment/control design, frozen features, seed/order schedule, score-time endpoint, censoring report, and falsifier. It must preserve all 43 outputs in the denominator and charge screening/probe costs.
4. State what data volume and task-disjoint validation would justify a learned selector. Propose an incremental data-collection design that does not require thousands of full solver runs and does not use evaluated query labels online.
5. Identify any inferential or implementation mistake in the current analysis that would change the next action. Cite exact attached files/fields.

Return a short ranked decision memo. For every proposed mechanism, give alternatives, the smallest intervention, its falsifier, expected charged-time implication, and leakage/censoring risks. Do not promote from the exposed panel and do not calculate an oracle routing policy from task outcomes.
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    missing = [str(path) for path in INPUTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    OUT.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name, source in INPUTS.items():
        destination = OUT / name
        shutil.copyfile(source, destination)
        copied[name] = {
            "source": str(source),
            "sha256": sha(destination),
            "bytes": destination.stat().st_size,
        }
    prompt = OUT / "prompt.md"
    prompt.write_text(PROMPT)
    manifest = {
        "schema": "opencode-task-allocation-pro-review-packet-v1",
        "status": "prepared_not_submitted",
        "created_unix": time.time(),
        "requested_model": "GPT-6 Pro",
        "prompt_sha256": sha(prompt),
        "files": copied,
        "query_labels_deployed": False,
        "limit": "Offline exposed-development review; no current partial rescue-replication outcomes included.",
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    zip_path = OUT / "task_allocation_review_packet.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.iterdir()):
            if path.name != zip_path.name:
                archive.write(path, path.name)
    print(json.dumps({"directory": str(OUT), "zip": str(zip_path), "zip_sha256": sha(zip_path)}, indent=2))


if __name__ == "__main__":
    main()
