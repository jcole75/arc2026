"""Aggregate inference outputs into a Kaggle submission and score against truth.

Reads bz2-pickled per-augmentation candidate dumps from
arc2/data/_kaggle_inference_outputs/ (produced by local_starter), runs NVARC's
voting algorithms (score_full_probmul_3, score_kgmon), writes a submission.json,
and computes mean accuracy on whichever tasks were actually solved (to support
partial-eval smoke runs).

Usage:
  python3 -m arc2.runner.score_outputs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ARC2_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = ARC2_ROOT / "runner"
EVAL_PATH = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_challenges.json"
SOL_PATH  = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_solutions.json"
OUT_DIR   = ARC2_ROOT / "data" / "_kaggle_inference_outputs"
SUB_PATH  = ARC2_ROOT / "data" / "_kaggle_input" / "submission.json"


def main() -> None:
    sys.path.insert(0, str(RUNNER_DIR))
    from arc_loader import ArcDataset
    from arc_decoder import ArcDecoder, score_full_probmul_3, score_kgmon

    if not OUT_DIR.exists() or not any(OUT_DIR.iterdir()):
        raise SystemExit(f"No inference outputs at {OUT_DIR}. Run local_starter first.")

    dataset = ArcDataset.from_file(str(EVAL_PATH))
    dataset = dataset.load_replies(str(SOL_PATH))
    split = dataset.split_multi_replies()

    decoder = ArcDecoder(split, n_guesses=2)
    decoder.load_decoded_results(str(OUT_DIR))

    # Restrict to tasks we actually have outputs for (smoke runs).
    solved_basekeys = set(decoder.decoded_results.keys())
    solved_task_ids = sorted({bk.split("_")[0] for bk in solved_basekeys})
    print(f"[score] tasks with outputs: {len(solved_task_ids)} → {solved_task_ids}")

    for algo_name, algo in [("score_kgmon", score_kgmon),
                            ("score_full_probmul_3", score_full_probmul_3)]:
        results = decoder.run_selection_algo(selection_algorithm=algo)
        submission = dataset.get_submission(results)

        score = 0.0
        denom = 0
        for tid in solved_task_ids:
            for i, true_grid in enumerate(dataset.replies[tid]):
                denom += 1
                tgt = submission[tid][i]
                for k in ("attempt_1", "attempt_2"):
                    if tgt[k] == true_grid:
                        score += 1
                        break
        acc = score / max(1, denom)
        print(f"[score] {algo_name:>22}: {score:.0f}/{denom} = {acc*100:.2f}% over {len(solved_task_ids)} tasks")

        # Save the submission for the last (probmul3) algo — it's NVARC's primary.
        SUB_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUB_PATH.write_text(json.dumps(submission))
    print(f"[score] submission → {SUB_PATH}")


if __name__ == "__main__":
    main()
