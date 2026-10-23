# arc2-jobs: --on-demand and --prefer-us (22-23 Oct, deployed, client pushed)

Live since ~19:56 UTC 22-Oct: dispatcher revision arc2-jobs-dispatch-00004-xn5 (deployed first), API arc2-jobs-api-00003-g64;
dispatcher fix for late refusals deployed 23-Oct (below). Service commits: arc2-jobs 599d3e6 and a6cd222 (main, on
Son's PC only; snapshot in arc2026 tools/arc2jobs/server/). Client + JACK-handoff 4c: arc2026 dev 71f70c9a (pushed
23-Oct, on top of Jack's 84bed734, which had added the same two flags).

Service source: `D:\codex-work\arc2-jobs` (git, branch main, no remote). Client copy: `D:\codex-work\arc2026\tools\arc2jobs\boxjobs.py`
(kept identical to `arc2-jobs/client/boxjobs.py`). Docs: `arc2026/JACK-handoff.md` section 4c and section 7, `arc2-jobs/README.md`.

- on_demand: VM gets `provisioningModel: STANDARD`; still has maxRunDuration + DELETE and automaticRestart off, so a host-maintenance
  stop relaunches as a new attempt with /kaggle/working put back. Billed at `on_demand_price_per_vm_hour` (l4x4 $4.00,
  rtx6000x1 $4.50, rtx6000x4 $18.00: us-central1 list prices).
- Cap: config `max_on_demand_vms` (default 1), service-wide (all users and box types). Extra on-demand jobs QUEUE with
  waiting "on-demand boxes: 1 at a time for the whole team ..."; Spot jobs are never held up. `python admin.py on-demand --max N`.
- prefer_us: zone tiers US (both lists) -> Canada -> Europe/Asia, each tier only after every zone before it said no. Default
  ordering is unchanged. It matters for l4x4 relaunches: after losing us-west4-c the default tries Canada first, prefer_us goes back to us-east4-a.
  It changes nothing for rtx6000x* (primary zones are all US).
- `jobs.with_defaults()` fills keys that are new in DEFAULT_CONFIG into the live config.json (live values win), so no admin step is needed after deploying.
- `/v1/me` now lists `options`; the client refuses --on-demand/--prefer-us before uploading if the service doesn't list them.
- Tests: 33 pass (`D:/codex-work/venvs/arc2jobs/Scripts/python.exe -m pytest tests -q`). Dry run on the live config: OK.
- Quota: regular NVIDIA_L4_GPUS is 16 in each US region, 0 in use, so on-demand l4x4 has room.

Deploy order when Son OKs it: `bash deploy.sh dispatch` first, then `bash deploy.sh api`. With the API first, an on-demand
job could be launched as Spot by the old dispatcher.

## 23-Oct: Jack's first on-demand job never ran (diagnosis and fix)

- `fnxacc-036` (l4x4, on-demand, prefer-us, submitted 01:48Z): 13 attempts in 1.5 h, no code ran. Audit logs: every
  on-demand g2-standard-48 create in 13 US zones ended in ZONE_RESOURCE_POOL_EXHAUSTED. On-demand is not a capacity
  guarantee: on-demand 4x L4 was out in the US that night (only a reservation guarantees capacity).
- Our bug made it worse: Compute reported those refusals 2-7 minutes after the create, past insert()'s 150 s wait.
  So each one was recorded as an unknown launch: "never came up" after 8 minutes, or billed once while PROVISIONING
  and then "stopped without DONE" ($1.21 billed for nothing). And the zones never counted as tried, so it cycled US
  zones and never fell back to Canada/Europe.
- Fix (arc2-jobs a6cd222, dispatcher revision arc2-jobs-dispatch-00005-pzw, deployed 23-Oct): an unknown create keeps its operation name; the next
  check reads it, and a late "no" counts as the zone refusing (unbilled; the zone joins the sweep; the next zone is
  tried in the same check). Billing starts at the first check that sees the box past PROVISIONING/STAGING.
- RTX: works, but Spot capacity is tight. 6 of Jack's rtx6000x1 jobs finished, 5 of them after 1 or more preemptions; the one
  rtx6000x4 job needed 17 attempts (78 of 80 creates refused, almost all within 150 s, so not this bug).
- Still possible after the fix: no on-demand 4x L4 anywhere for hours. The job then waits, with its launch_errors
  in `status`, at no cost.
