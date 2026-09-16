# Registered capture sandbox repair

The budgeted candidate capture had seven infrastructure rejections before
model queries.  Bubblewrap failed while creating its isolated network
namespace with:

```text
bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted
```

The failure depends on the parent service's AppArmor context.  The capture
service must run with `AppArmorProfile=chatgpt`; the existing Bubblewrap
`--unshare-net` isolation remains enabled.  Running the capture from a plain
user systemd service with an empty/unconfined profile is insufficient.

Before starting a future capture, run the CPU-only checker in the same user
service context:

```bash
systemd-run --user --wait --collect \
  --unit=arc-capture-sandbox-canary-20260909 \
  --property=AppArmorProfile=chatgpt \
  /usr/bin/python3 /home/jcole75/arc2026/scripts/check_opencode_capture_sandbox_context_20260909.py \
  --output /media/jcole75/8T/arc2026-runs/<new-run>/capture-sandbox-canary.json
```

The checker first requires the calling process to report the `chatgpt`
profile, then invokes the worker's real Bubblewrap command builder with a
synthetic Python child and verifies the success marker.  It supplies no ARC
inputs, labels, solutions, model endpoint, or GPU request.  A nonzero exit or
`"status": "failed"` blocks the future capture.  Apply the same property to
the capture service itself, for example:

```bash
systemd-run --user --unit=<new-capture-unit> --collect \
  --property=AppArmorProfile=chatgpt \
  /usr/bin/python3 /home/jcole75/arc2026/scripts/capture_registered_arc_candidates_20260909.py \
  --config /media/jcole75/8T/arc2026-runs/<new-run>/capture/CONFIG.json
```

New host submission and worker failure receipts now explicitly carry
`query_labels_or_solutions_loaded: false` alongside
`scoring_performed: false`.  This satisfies the downstream label-safety
loader without rewriting any immutable receipt from an earlier execution.
