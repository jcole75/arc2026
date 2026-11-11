"""Convert ARC-AGI-2 per-task JSONs into Kaggle-bundled format that NVARC's
notebook expects.

Source: arc2/data/arc-agi-2/data/{evaluation,training}/*.json (one task per file)
Output: arc2/data/_kaggle_input/arc-prize-2025/
          arc-agi_evaluation_challenges.json   (test inputs only, outputs stripped)
          arc-agi_evaluation_solutions.json    (true outputs, used for local scoring)
          arc-agi_test_challenges.json         (alias of evaluation_challenges,
                                                  matches the rerun-mode path)

Bundled format (all three files): {task_id: <body>} where:
  challenges body = {"train": [{"input","output"}, ...], "test": [{"input"}, ...]}
  solutions  body = [output_grid, ...] (one per test pair)

Run:  python3 -m arc2.runner.build_eval_bundle
"""
from __future__ import annotations

import json
from pathlib import Path

ARC2_ROOT = Path(__file__).resolve().parent.parent
SRC = ARC2_ROOT / "data" / "arc-agi-2" / "data"
DST = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025"


def _bundle(split: str) -> tuple[dict, dict]:
    """Returns (challenges, solutions) — Kaggle-format bundles."""
    folder = SRC / split
    if not folder.exists():
        raise FileNotFoundError(f"Missing split: {folder}")
    challenges, solutions = {}, {}
    for p in sorted(folder.glob("*.json")):
        task = json.loads(p.read_text())
        train_pairs = [{"input": pair["input"], "output": pair["output"]} for pair in task["train"]]
        test_inputs = [{"input": pair["input"]} for pair in task["test"]]
        test_outputs = [pair["output"] for pair in task["test"]]
        challenges[p.stem] = {"train": train_pairs, "test": test_inputs}
        solutions[p.stem] = test_outputs
    return challenges, solutions


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    eval_chal, eval_sol = _bundle("evaluation")
    train_chal, train_sol = _bundle("training")

    (DST / "arc-agi_evaluation_challenges.json").write_text(json.dumps(eval_chal))
    (DST / "arc-agi_evaluation_solutions.json").write_text(json.dumps(eval_sol))
    # NVARC's rerun-mode path — point it at evaluation by default; flip to train if you want.
    (DST / "arc-agi_test_challenges.json").write_text(json.dumps(eval_chal))
    (DST / "arc-agi_training_challenges.json").write_text(json.dumps(train_chal))
    (DST / "arc-agi_training_solutions.json").write_text(json.dumps(train_sol))

    print(f"wrote → {DST}")
    print(f"  evaluation: {len(eval_chal)} tasks  / {sum(len(v) for v in eval_sol.values())} test inputs")
    print(f"  training  : {len(train_chal)} tasks / {sum(len(v) for v in train_sol.values())} test inputs")


if __name__ == "__main__":
    main()
