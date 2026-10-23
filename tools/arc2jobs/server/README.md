# arc2-jobs

The ARC-2 team's box-job service. You upload a folder and name an `.ipynb`, `.py` or `.sh` in it. It runs on one
Spot **4x L4** box (`g2-standard-48`) in Kaggle's GPU image, the same hardware the competition scores on.

This service is separate from ARC-3's `arc3-jobs` (Son's order, 20-Oct-2026). Everything here is new code, and it
has its own bucket, service accounts, Cloud Run services and VM image. The only thing the two share is the GCP
project `cellensml`, so they draw on the same regional L4 quota.

## Pieces

| Path | What |
|---|---|
| `service/main.py` | Flask app. `ROLE=api` is the public API (key auth; every lookup scoped to the caller). `ROLE=dispatch` serves `/internal/tick` |
| `service/dispatch.py` | The 2-minute check: settle boxes, bill, delete strays and twins, launch waiting jobs |
| `service/jobs.py` | Names, bucket layout, validation, cost, default config |
| `service/gce.py`, `service/store.py` | Compute Engine REST calls, and GCS (`MemStore` for tests) |
| `vm/box-startup.sh` | What each box runs: driver/docker check, inputs, restore, container, 5-minute sync, time limit, `DONE.json` |
| `vm/box_agent.py` | Standard-library file mover for the box (exact object names only, no listing) |
| `client/boxjobs.py` | The user client (needs only `requests`) |
| `admin.py` | Users, keys, caps, pause: run by Son with his gcloud login |
| `gcp_setup.cmd`, `deploy.sh` | One-time GCP setup (Son runs it) and deploy |
| `image/build-startup.sh` | Builds the box image (docker + Kaggle's image pre-pulled): boots in ~23 s instead of ~8 min |

## How a job runs

1. `submit-box` uploads the folder in 24 MiB parts; each part's sha256 is checked. The job goes on the queue.
2. Each check launches waiting jobs in order, within the caps: boxes overall, per user, and a daily spend cap
   per New York day. Each job tries up to 4 zones per check, sweeping US and Canada first, then Europe/Asia. A zone
   that just lost a box goes last. A job with `prefer_us` (`--prefer-us`) sweeps every US zone before Canada, on each
   launch and relaunch.
2b. A job with `on_demand` (`--on-demand`) gets a standard VM instead of Spot, billed at the profile's
   `on_demand_price_per_vm_hour`. At most `max_on_demand_vms` (default 1; `python admin.py on-demand --max N`) run at
   once across all users and box types. Further on-demand jobs wait in the queue; Spot jobs are not held up.
   Settings newer than the live `config/config.json` come from `jobs.DEFAULT_CONFIG` until set there.
3. The box runs as its user's own service account, which can read that user's uploads and write that user's
   jobs, nothing else. It also gets a storage-only scope. The container has no network unless the job asks for
   it. With network on, the metadata server and private ranges are still blocked.
4. `/kaggle/working` is copied to the bucket every 5 minutes and at the end. After a Spot preemption, the next
   box starts with it put back.
5. `DONE.json` ends the attempt. The user's own non-zero exit still counts as done. A setup failure is retried
   twice. A box that disappears without `DONE.json` counts as preempted.

## Tests

    D:/codex-work/venvs/arc2jobs/Scripts/python.exe -m pytest tests -q

The end-to-end test drives the real `boxjobs.py` client against the API in-process and runs the real agent
against an in-memory bucket. It covers a preemption with outputs put back, and checks the download byte for byte.
A second test runs the agent's HTTP code against a local stand-in for GCS, including resumable uploads.

## Setup and deploy (each GCP step needs Son's OK)

1. Son runs `.\gcp_setup.cmd`. It creates the bucket and accounts and grants their access.
2. `python admin.py init`, then `python admin.py add-user son --cap 200 --max-vms 8` and
   `python admin.py add-user jack --cap 100 --max-vms 4`. Keys go to `D:\codex-work\arc2-jobs-keys\` and are never
   printed.
3. `bash deploy.sh`, then Son runs the one `run.invoker` grant it prints.
4. Smoke test: one box, `nvidia-smi`, `--hours 0.1`.
