# arc2-jobs service (snapshot)

The box-job service behind `tools/arc2jobs/boxjobs.py`: Cloud Run `arc2-jobs-api` and `arc2-jobs-dispatch` in GCP
project `cellensml`. This folder is a copy of Son's repo `D:\codex-work\arc2-jobs` at commit `a6cd222` (23-Oct-2026).
That repo, not this copy, is what `deploy.sh` deploys, so send changes to Son.

- Start with [README.md](README.md). Placement and VM creation: `service/dispatch.py`; job rules and box profiles:
  `service/jobs.py`; the API: `service/main.py`.
- `client/boxjobs.py` is the same file as `tools/arc2jobs/boxjobs.py`.
- Tests (no GCP needed): `pip install -r service/requirements.txt pytest`, then `python -m pytest tests -q` in this folder.
