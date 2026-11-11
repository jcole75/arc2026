# ARC-2 research loop

An unattended loop that tests ideas for the ARC-2 entry on the Mac Mini, judges each against a rule
written before it ran, and proposes the next. Why this line: `../docs/2026-10-06-arc2-direction.md`.

- `queue.json` — pre-registered experiments (hypothesis, arguments, decision rule, status).
- `cycle.sh` — one cycle, run every two hours by launchd `ai.bubba.arc2-arena`. Mechanics are plain
  shell and Python; the only model call is Sonnet 5.5 judging finished runs (`judge_prompt.md`).
- `exp_run.sh` — starts one experiment detached; `summarize.py` — tallies a finished one.
- `results/` — per-experiment lines and summaries; `ledger.jsonl` — verdicts; `STATUS.md` — latest note.
- Model: `qwen/qwen3.8-27b` in LM Studio as `arc2-qwen27`. Farm Guardian's image enrichment is paused for
  it (Boss, 6-Oct-2026, "don't worry about putting them back").
- Stop: `touch arc2/arena/HOLD` in the worktree `.claude/worktrees/arc2-arena`. Log: `~/arc2-arena-runtime/cycle.log`.
- Submissions are not made by this loop. One Kaggle entry a day is allowed; a candidate notebook from this
  line (the hybrid, direction doc E3) is built by a person-led session.
