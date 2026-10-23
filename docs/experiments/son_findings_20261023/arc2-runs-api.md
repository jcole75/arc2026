# ARC-2 runs API (2026-10-21) — hand-over

Status: built and tested locally; NOTHING pushed, deployed or uploaded. Production steps wait for Son.

## Where things are
- Site (Mark's repo): worktree `D:\codex-work\arc-explainer-arc2-runs-20261021`, branch `son/arc2-runs-api` from
  origin/main (uncommitted). node_modules is a junction to the arc2-evals worktree's.
  Server: `server/routes/teamEvals.ts` (apiVersion 2, `kind`, arms checks, `GET /api/team/arc2-evals/machine/schema`),
  `TeamEvalRepository.listRuns` (kind/arms in the index). Client: `components/teamEvals/{ArmsView.tsx,armStats.ts}`,
  `pages/team/Arc2Evals.tsx` (2nd table), `Arc2Eval.tsx` (arms view). Tests: `tests/teamEvals.test.ts`,
  `tests/teamArmStats.test.ts` (22 pass). CHANGELOG 9.156.0, plan `docs/2026-10-21-arc2-runs-api-plan.md`.
- Client + doc (Jack's repo, untracked on `dev`): `D:\codex-work\arc2026\tools\arc2runs\arc2runs.py`,
  `D:\codex-work\arc2026\docs\RUNS_API.md`.
- Son's publishers: `D:\codex-work\arc2-vllm-fnx\jobs\publish_run.py` (new: any fnx download -> speed/kernel/profile
  run), `jobs\fnx_acc_k340\publish_evals.py` (now v2 via the client).

## Live site (checked 2026-10-21 ~20:05 local)
`/api/team/arc2-evals` and the machine PUT return 404 on arc.markbarney.net: PR #471 (4f4e8d0f) is merged but NOT
deployed (Railway deploys paused). `/api/team/arc2-runs` answers 401, so the site itself is up.

## Backfill, prepared (dry runs validated)
- `arc2fnx-acc-t30-k340-int8-1021` -> `out\int8-t30-1021\publish\` (run.json + 30 traces; 12/30, 448.4 tok/s).
  Note: the complete download is `out\int8-t30-1021`, not `out\arc2fnx-acc-t30-k340-int8-1021` (no summary there).
- `arc2fnx-int8k-k340-1021b` -> `out\arc2fnx-int8k-k340-1021b\publish\run.json` (kernel). The job FAILED: on the
  resumed box `/tmp/arc2/models/lanes_keep340_keep340_tau_q8` had no `model.safetensors.index.json` (k8bench rc=1,
  all three servers died with HFValidationError). Only `gdn_in_qkvz` was benched (first attempt, before preemption).
- `arc2fnx-acc-t30-k340-int8-tb60k-1021` (budget forcing): not submitted as of 20:00.
Send after deploy: `python D:\codex-work\arc2026\tools\arc2runs\arc2runs.py --token-file
D:\codex-work\arc2-jobs-keys\arc2-eval-upload.token publish <folder or run.json>`.

## For the lever/kernel session
After a download: `python jobs/publish_run.py out/<dl> --key <client key> --cost <$> --created <UTC start>
--question ".." --verdict ".." [--baseline marlin] --dry-run`, then without --dry-run once the site is deployed.
