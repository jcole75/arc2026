# Qwen3.8-27B medium/tool-first 12K production proxy

## Question

Can the submitted Kaggle policy trade some per-task depth for enough additional
coverage to improve official solves per hour without collapsing total solves?

The final L4 test showed that `xhigh` consumed the available generation window
before its first solver edit on three of three checkpointed tasks.  This proxy
therefore tests the exact policy response used by Kaggle submission `55868045`:
medium reasoning, a tool-first solver instruction, a 12,288-token response cap,
32,768-token agent context, six concurrent tasks, and a 1,800-second stage cap.

## Frozen matched protocol

- Host: GH200B, served `Qwen3.8-27B-NVFP4` model `qwen38-nvfp4`.
- Suite: the frozen 15-task / 25-query half of ARC-2 holdout30 used by the
  current 30K/32K comparisons.
- Candidate path: one Phase-2 code solver; independent precommit disabled.
- Reasoning variants: `medium` for the initial and repair agents.
- `solver_tool_first=true`, `context_size=32768`, `output_limit=12288`.
- `stage_timeout=1800`, `concurrency=6`, `job_order=visible-sjf`.
- `prompt_only_test_inputs=true`; the model may run only the training verifier.
- Bubblewrap sandbox with isolated networking and host-side test execution only.
- Kaggle source contract:
  `f41280aec91118ecfb79f4704b072788f74d70056efde73ab3280bd520c9e621`.

The launcher is
`scripts/launch_gh200_qwen38_medium_toolfirst12k_production_proxy_holdout15_20260829.sh`
with SHA-256
`b9a4170136ebfaa8e06cf7e28e556b7023b7e03c7b9862bfda10eaf1318855af`.

## Queue and artifacts

The remote queue service is
`arc-gh200b-medium-toolfirst12k-production-proxy-after-timeout-tail-20260829.service`.
It waits for the already-authorized B 30K Phase-2-only 3,000-second timeout
tail, verifies that no evaluator or trainer is active, then launches the proxy.
It does not stop or alter active work.

Remote root:
`/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_medium_toolfirst12k_c6_holdout15_production_proxy_gh200b_20260829`.

Live dashboard stem:
`/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-medium-toolfirst12k-c6-holdout15-production-proxy-20260829`.

The terminal finalizer independently rescans all 15 tasks / 25 queries,
requires 15 protocol-clean tasks and zero successful forbidden executions,
audits the sandbox workspaces, archives the full scratch tree, and writes
`SHA256SUMS` plus `AUDIT_COMPLETE`.

## Interpretation rule

This is a quality and solves-per-hour proxy, not an L4 hardware throughput
measurement: GH200 NVFP4 and Kaggle L4 FP8 have different token rates.  Compare
official task-macro points first, strict points separately, exact tasks, wall
time, and solves per hour.  Promote only if it improves the speed/coverage
frontier or preserves enough quality to justify its much larger projected
Kaggle task coverage.  A lower loss, parse rate, or training-fit rate alone is
not a promotion signal.
