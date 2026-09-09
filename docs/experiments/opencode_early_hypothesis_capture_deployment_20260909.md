# Early-hypothesis checkpoint capture

Both queued importfix1 early-hypothesis arms now have registered host capture watchers and observers configured with `--early-capture-config`. The watchers wait for an explicit STARTED marker, scan all 15 tasks uniformly, save immutable candidates, and drain after TERMINAL. The observer scores separately on the host. No GPU settings, generation prompts, or queue order changed.

Deployment evidence: [DEPLOYMENT_RECEIPT.json](/media/jcole75/8T/arc2026-runs/opencode_early_hypothesis_host_candidates_20260909_importfix1/DEPLOYMENT_RECEIPT.json).

At installation both process handles and observer units were live; both captures reported `waiting_for_started`, zero scans, and no errors. This proves instrumentation readiness, not completed inference or accuracy. Compare startup-inclusive score curves after these arms run; do not substitute final score for early availability.
