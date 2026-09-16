# OpenCode dashboard handoff · 2026-09-10 09:48 UTC

The active direct-RLM run is `opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_seed09_random15_20260910`. Its local `LIVE_STATUS.json` reports `running`, controller `1886123`, and two task records observed; the fixed plan is AIRV outer mode with at most two samples per task. The dashboard current route remains bound to this run while it is admitted and generating. No final host score is claimed here.

The next run is `opencode_rlm27_first_candidate_text_only_runtime_halfbudget_random15_20260910`. Its local `LIVE_STATUS.json` and `QUEUE_RECEIPT.json` report `queued`, dispatcher `1891650`, predecessor `1886123`; there is no local `STARTED` marker or admitted text-only worker yet. It must remain in the queue card until a real `STARTED`/admission receipt appears, then the current route can move to it.

The outer-AIRV and text-only host observers were restarted after the rsync allowlist fix. Seed09 nested artifacts now sync under `text/pilot/scratch/airv_views/<task>/<sample_key>/scratch_<task>/`; the local archive currently contains 17 solver files, 17 training journals, and 24 event files across two observed tasks. The sync smoke copies solver/journal/event/stdout artifacts while excluding `opencode.db` and unallowlisted secret files.

Plan hashes: seed09 `d91af512ad452e8a1ab65589a7e77ea0e298c0e3b3412304cb23b7ac0d506b33`; text-only `98af85204bf527535fd9a6328301e003bc7032426a5d894765e1e4ff977c1835`. Root owns external dispatch and final host score/email.

## 2026-09-10 09:56 UTC update

The outer-AIRV seed09 run is now terminal and historical. Its authoritative terminal marker is `1789033927.3763535`; `BUDGET_RESULT.json` reports `status=budget_censored` and `actual_elapsed_seconds=1112.81507396698`. The generator drained without manual intervention. Root has the host-score receipt and preserved the strict pre/post input hashes; this handoff does not add a new score claim.

The text-only successor `opencode_rlm27_first_candidate_text_only_runtime_halfbudget_random15_20260910` has a real `STARTED` marker at `1789033932.792657`, controller `1908660`, and `QUEUE_STATUS.json` status `running`. The dashboard current pointer is promoted to this admitted run. The completed outer-AIRV seed09 identity remains an explicit historical score-timeline entry.

## 2026-09-10 10:00 UTC update

The text-only successor reached a terminal infrastructure failure after its real start: `BUDGET_RESULT.json` reports `status=infrastructure_failure`, controller return code `1`, and elapsed `242.77511644363403` seconds. The preserved runner trace records an HTTP 400 during the text-only admission path; this attempt is not a scored result and is excluded from the score timeline.

The executable-first successor `opencode_rlm27_first_candidate_executable_first_halfbudget_random15_20260910` is now the admitted current run. Remote `STARTED` is `1789034261.1357677` with controller `1914622`; local `QUEUE_STATUS.json` is `running`, and the read-only host observer is `arc-rlm27-executable-first-host-score-20260910.service`. Its plan hash is `d8fc4022e38d8a2294f0402423ffb82d14178b75684c7069efba2ce5bac02feb`, with query labels disabled. The dashboard current pointer follows this run; outer-AIRV seed09 remains historical.

The executable-first source receipt binds the one-factor change through `solver_prompt_delta.factor=initial executable-first instruction`, source prompt hash `bff4c087964d4370005068ffb91f021ccf4ef9b3cdcc44c15a0f10e623f684b5`, and treatment prompt hash `91d4dbc70137214c80404e09732052526b29db726c88d5e4a1205f56b4cea6b1`. The inherited plan compaction description is recorded as provenance only; no live plan or frozen bundle was edited.

## 2026-09-10 10:08 UTC cleanup follow-up (future-only)

The fallback SIGTERM path currently under local review is isolated to `scripts/run_nvarc_opencode_fallback.py`. Its production handler now terminates owned OpenCode process groups with the existing two-second TERM/KILL grace and exits with `os._exit(128 + signum)` instead of raising `SystemExit` inside the `ThreadPoolExecutor` context. This avoids an unbounded executor join after the outer controller has requested shutdown; atomic prediction publication and parent-owned container cleanup remain unchanged. `tests/test_run_nvarc_sigterm_cleanup.py` exercises the actual helper in a subprocess with a stubborn executor worker, an already-atomically-published prediction, an owned process group, and an unrelated process group. The test verifies exit 143 within the bounded grace, both owned signals, preserved prediction, owned-process death, and unrelated-process survival (`1 passed`). This is a future matched-runtime candidate only; it was not copied into the active executable-first run, text-only run, or any frozen bundle.

## 2026-09-10 10:15 UTC update

The executable-first run is terminal and now retained as an explicit historical dashboard entry. Its remote `BUDGET_RESULT.json` reports `status=budget_censored`, root `STARTED=1789034261.1357677`, and startup-inclusive elapsed `993.6834216117859` seconds. The local host-final receipt at `eval_out/opencode_rlm27_first_candidate_executable_first_halfbudget_random15_20260910/HOST_FINAL_SCORE.json` is present with the full random15 denominator, `official_top1_points=1`, `official_top2_points=1`, and three completed task records. The historical route preserves its executable-first variant and task artifacts after the current pointer changes.

The corrected text-only v2 run `opencode_rlm27_first_candidate_text_only_runtime_v2_halfbudget_random15_20260910` has a real `STARTED` marker at `1789035269.429569`, controller `1933645`, and remote `QUEUE_STATUS.json` status `running`. The dashboard current route is promoted to this admitted run. Its frozen plan hash is `d44a0d9340fc5a26069925b5dc08bfef9c69136ea6fa0d3fceb470e6f39cf99d`, bundle manifest hash is `b37584cfaf034adb62124b51e3e844ef38e416de8fcd4c7daf3daf35389c539e`, and `metadata_revision=text-only-preflight-repair-v2`; the dashboard variant remains explicitly “dedicated text-only server.” The earlier v1 text-only HTTP-400 attempt remains provenance-only and is not promoted or scored.

## 2026-09-10 10:32 UTC update

The corrected text-only v2 run is terminal with authoritative marker `1789036262.55639`; its `BUDGET_RESULT.json` reports `status=budget_censored`, startup-inclusive elapsed `993.398056268692` seconds, and the host-final receipt reports official-equivalent top-1/top-2 `2/15` with two completed tasks. It is retained as the explicit historical `rlm27-text-only-v2-final` route.

The current dashboard pointer is now the queued successor `opencode_rlm27_commit_only_rescue_halfbudget_random15_20260910`, which has a real `STARTED` marker at `1789036268.4152927`, controller `1957579`, and `QUEUE_STATUS.json` status `running`. Its plan hash is `61df9728522b2c7eb1976229ddda225b877f353646ce9e1be3642c6ad0402dd4`, bundle manifest hash is `c5104270f30a4cae4c7a1824698d283e19ec258244fe0f716921729a11583bc2`, and the read-only observer variant is explicitly “commit-only rescue.” The v2 predecessor remains visible in the historical timeline and task route; no score is inferred for the new run before its own host-final receipt.

## 2026-09-10 10:52 UTC update

The commit-only run is terminal with authoritative marker `1789037262.346752`; its `BUDGET_RESULT.json` reports startup-inclusive elapsed `994.051985502243` seconds, and the host-final receipt reports `1/15` official-equivalent top-1/top-2 with three completed task records. It is retained as the explicit historical `rlm27-commit-only-final` series and `rlm27commitonly` task route.

The executable-first initial-training-repair successor `opencode_rlm27_first_candidate_executable_first_training_repair_halfbudget_random15_20260910` has real remote `STARTED=1789037273.1987777`, controller `1981196`, and `QUEUE_STATUS.json` status `running`. Its plan hash is `0521eb9d045b918ed63788d8f0a81ef1107a48881026038998df57b36f70e75f`, bundle manifest hash is `207cb1fd0bdbc602d42cf69af1543fb3ebb8454cb1cd8990e35fe68bc2cd2a8f`, and the actual argv receipt hash is `b1e13140b4518d0fbcd4559af0d44717e19e63c0ed3798c078701bd7e31be559`. The dashboard current route and observer now follow this run; it remains score-unavailable until its own host-final receipt.
