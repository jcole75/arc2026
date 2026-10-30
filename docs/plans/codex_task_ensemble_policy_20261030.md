# Codex task (10-30): best way to spend the Kaggle token budget across attempts for the Flash-Next entry

You are an independent analyst for Team ARC Mutants' ARC Prize 2026 (ARC-AGI-2) Kaggle entry. Another analyst (Claude) is
doing the same analysis separately; work from the data, not from any conclusions you find in the docs, and say where your
reading differs from what the docs claim.

## The decision

The final entry is a Kaggle notebook on 4x NVIDIA L4 (24 GB each), 12 h, offline. It serves one model: Qwen3.8-Flash-Next
pruned to 256 experts (keep256_reap mask + skip-4), sampling temperature 0.6, top_p 1.0, top_k 20, 64k-token cap, about 98k
context. Each test output gets two submitted grids (`attempt_1`, `attempt_2`); an output is correct if either matches exactly.
The client is `flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py` (the entry's `direct_arm.py`). Read its argparse flags:
these are the levers we can still change by tomorrow (Sat 10-31): number of independent attempts per output
(`--full-passes`, `--tail-max-tries`, `--tail-priority finish`), same-conversation follow-up / second guess
(`--second-guess`, `--followup-on-agree`), voting over attempts (`--vote-slots`, `--extra-on-disagree`), the cap and
`--min-useful-tokens`, and the order in which work is scheduled (first answer for every output before any second attempt).

**The binding constraint is the token budget per output, not accuracy at unlimited budget.** The hidden test is about 240
tasks, an estimated ~344 test outputs (public eval: 120 tasks, 172 outputs). Our research estimate is that the 12-h run
generates roughly 45k–86k completion tokens per hidden output (FN at about 350–750 tok/s on 4x L4). A box run that scored
113/172 spent ~162k tokens per output, which Kaggle cannot afford. Evaluate every policy as a curve: expected outputs
correct vs tokens per output, over roughly 25k–170k per output, and say which policy wins at 45k, 60k, 85k and 120k.

Question: **given this budget, what attempt/ensemble policy maximises the expected 2-attempt score, and by how much over
the current entry policy (arm A below, Son's finish scheduler)?** Include policies that are not yet flags if the data show a
clear win, and say what code change each needs.

## Data (read-only; never modify anything under /media)

Records are JSON lines, one per model request: `task`, `test_index`, `attempt`, `chain_step` (0 = main answer, 1 =
same-conversation follow-up), `finish` (stop / length / no_room), `usage.completion_tokens`, `parsed`, `grid` (the answer or
null), `seconds`, `seed`. Truth: `data/arc-agi-2_evaluation_solutions.json` (`sol[task][test_index]`). `scripts/farm_box_score.py`
and `scripts/farm_scorer.py` show how we score runs. Some records lack `usage`; treat that as 0 tokens and say how many.

1. **Full public eval (172 outputs), one RTX PRO 6000 box each, keep256_reap + skip-4, temp 0.6 + top_p 1.0, 7-h window:**
   `/media/jcole75/8T/arc2026-runs/h2h_tp1/{a,b,c}/acc/int8dense_fp8kv/direct/v_{A,B,C}/records.jsonl`. A = Son's finish
   scheduler, up to 3 tries (scored 113/172 on 27.9M tokens). B = vote slots + extra attempts on disagreement + follow-up after
   agreement, up to 8 tries (104). C = single answer per attempt, vote (107). The variant args are in
   `flashnext_vllm/jobs/fnx_acc/farm/h_variants_h2h_{a,b,c}.json`. Each arm is one run, so the arms share no randomness.
2. **Holdout28 (28 public-eval tasks, 47 outputs), keep256, temp 0.6, 4 independent first-pass seeds:**
   `/media/jcole75/8T/arc2026-runs/h28_k256_t06/acc/int8dense_fp8kv/direct/v_H{1..4}/records.jsonl` (mask
   keep256_reapsum_tau, no skip-4, top_p 0.95). Same outputs at temp 1.0: `h28_base_k256`.
3. **Holdout28, keep256_reap + skip-4, temp 0.6 + top_p 1.0, Son's finish scheduler with 3 full passes:**
   `/media/jcole75/8T/arc2026-runs/runs_20261030/box_x3h28-k256/acc/*/direct/v_A/records.jsonl` (26/47 on 8.0M tokens).
4. **Temperature/top_p farm runs on eval172 (4 boxes per run, each box a different slice of outputs; most arms did not finish
   all their outputs in the window, so report coverage):** `/media/jcole75/8T/arc2026-runs/farm_{v1,c1,v2e}_20261028`,
   `farm_{c2,fixab,s1c}_20261029`, `b{1..4}/acc/*/direct/v_*/records.jsonl`. The arms that match the entry's sampling are
   `T06P1` (0.6 + top_p 1.0) in farm_s1c, and `T06`/`P06`/`NEW06`/`OLD06` (0.6, top_p 0.95). docs/experiments/idea_farm_20261028.md
   says what each arm is; the variant JSONs are in `flashnext_vllm/jobs/fnx_acc/farm/h_variants_*.json`.
5. Ignore RL checkpoints (`*rl*` dirs): they were trained on eval tasks outside holdout28.

You may combine sources only where the sampling settings match, and say when you do. Independent passes of the same output
under the same settings (sources 2, 3, 4, and A's repeated tries) let you resample policies: draw attempts in random order,
charge their real token costs, and bootstrap over outputs for confidence intervals. Account for the fact that the tokens
of a capped (`length`) attempt are spent and earn nothing.

## Deliverable

- `docs/experiments/ensemble_policy_eval_codex_20261030.md` (≤ 1,500 words): data used and excluded, the method, a table of
  expected correct (per 172 outputs) with 90 % intervals for each policy at 45k / 60k / 85k / 120k tokens per output, the
  recommended policy with its exact client flags, the expected gain over arm A's policy at the same budget, and the
  biggest risks (e.g. RTX-vs-L4 differences, holdout size).
- `scripts/ensemble_policy_eval_codex.py`: the analysis, runnable with `python3 scripts/ensemble_policy_eval_codex.py`.
- One chart PNG next to the doc: expected correct vs tokens per output, one line per policy.

## Rules

- Analysis only: no GPU jobs, no box/cloud jobs, no Kaggle pushes or submissions, no spending, no network needed.
- Write only the three files above. Do not touch anything under arc3-*, /media (read-only), kernels/, or other docs.
- Commit just those files to `dev` with message `codex: ensemble policy eval 10-30` and push: `git pull --rebase origin dev`
  first. If the push fails, leave the commit and say so.
- Finish with a 10-line summary: the recommendation, the expected gain over A with its interval, and the main caveat.
