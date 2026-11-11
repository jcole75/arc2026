<!--
Author: Claude Opus 5.5 Max
Date: 15-October-2026
PURPOSE: What human judgement ARC-Explainer holds about ARC puzzles, where the prepared copy is, and whether
it helps the ARC-2 entry. The Boss asked on 15-Oct for his human feedback on AI explanations and any human
explanations of ARC-2 puzzles, found and made ready.
SRP/DRY check: Pass - the puller is arc2/synth/explainer_human.py; the entry's plan stays in
2026-10-11-arc2-status-and-plan.md, which this only adds a line of evidence to.
-->

# ARC-Explainer's human feedback, and what it's worth to ARC-2

## The answer first

**It's on file, but it won't move the ARC-2 score this season.** The site has a few hundred human votes on
model explanations and no human-written explanations of ARC-2 puzzles. NVIDIA already described every ARC-2
puzzle for its own pipeline and released about a hundred thousand puzzles built from those descriptions.

## What exists (checked against the live site, 15-Oct-2026)

- **Votes on model explanations.** Each vote marks a model's explanation of a puzzle helpful or not, usually with
  a comment. 338 votes cover 330 explanations. 68 of the votes were cast automatically from "both bad" comparison
  votes; 270 were typed by a person, and 29 of those run past a couple of lines. On the ARC-2 practice
  (evaluation) puzzles, people typed 44 comments across 20 puzzles. 17 run past a line or two, and the best are
  real corrections, such as
  "it connects matching emojis along rows, columns and diagonals, not columns only."
- **Human-written solutions.** The site's solutions feature holds 4 entries. One says "testing", and three are
  pasted model outputs. **There are no human explanations of ARC-2 puzzles in ARC-Explainer.**
- Totals reconcile with the site's own count (342 = 338 votes + 4 solutions). The explanations table has no human
  author among its 251 model names.
- Other human ARC data checked and ruled out: ARC Prize's ARC-2 human testing set (solve times and right or wrong,
  no words), Human ARC (a play app), and H-ARC (ARC-1 puzzles only).

## Where the prepared copy is

`/Volumes/Samsung 9100 SSD/kaggle/arc2-refs/arc-explainer-human/`:
- `arc_explainer_human.jsonl`: one row per judged explanation. Each row has the puzzle, the model, its rule
  description, strategy and hints, whether its predicted grid was right, the helpful and not-helpful counts, and
  the comments. It also has one row per human solution. Each row lists which ARC-1/ARC-2 sets hold its puzzle.
- `summary.json`, plus the raw downloads (`feedback_all_raw.json`, `explanations/`, `solutions/`).
- Re-pull any time: `python3 -m arc2.synth.explainer_human --puzzles ~/GitHub/arc-explainer/data --out <that folder>`.

## Why it doesn't help the entry now

- **At test time it can't be used.** The hidden puzzles have no explanations, human or otherwise.
- **As training data it's tiny.** Only about fifty ARC-2 explanations were judged helpful and also predicted the
  right grid, all of them on ARC-2 training puzzles that NVIDIA's descriptions already cover.
- **On the practice puzzles it would leak.** Those are our tuning set; the same reason the status plan keeps
  cristianoc's verified programs out of prompts.
- **As seed descriptions for NVIDIA-style puzzle mixing it adds nothing new.** NVIDIA's pipeline already described
  every ARC-2 puzzle, and its synthetic puzzles built from them are already under `arc2-refs/`.

## What it's good for

- **A small check set for rule descriptions.** About a hundred explanations on ARC-2 puzzles were voted wrong,
  many with a person saying why. If the hybrid ever has Qwen write a rule before answering, these show the
  mistakes people catch, such as wrong grid size, a rule broken in its own answer, or a pattern read too narrowly.
- **After the deadline**, as human preference labels for a judge model, once there is time to train one.
