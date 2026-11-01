# Codex task (11-01): run the x3 holdout28 judge on Son's fast v2 stack (Jack: "put codex on the port now")

Goal: a box job that runs our x3 holdout28 judge with Son's fast r64v2 serving stack instead of the slow fnx_acc server, with an
RL LoRA adapter merged in, so audits finish in ~1.5 h instead of ~3.5 h. No Kaggle pushes, no submissions. Box spend: up to
2 test boxes (~$20). Never touch arc3-*. Commit to dev (`git pull --rebase origin dev` first), push.

## What exists
- **Son's v2 box arms:** branch origin/son/fn-kv-levers-1029, commit d23e8147, docs/experiments/son_findings_20261029/README.md. Arms v2od-1029 and v2k192s44ns-1031 ran Son's r64v2 stack on arc2-jobs boxes, at ~820-890 tok/s steady, 0 preemptions. Arm v2k192s44ns-1031 is keep192 + RL step 44 adapter merged after the prune and before the INT8 requant (receipt 156 tensors). Find the job dir and launcher for those arms (likely under flashnext_vllm/jobs/; look for v2od / v2k192s44ns / fnx_acc_k340 / fnx_tail_ab).
- **Our slow judge:** flashnext_vllm/jobs/fnx_acc/ (fnx_acc.py, int8dense_fp8kv, TP1 rtx6000x1).
  - The loop that runs it is x3_audit_loop.sh; targets: _job_h2h/h_targets_holdout28.json; variants: h_variants_h2h_a_eos3.json; client: direct_arm_ens.py.
  - Results: .lattice-inbox/b300_async_x3_audit.md (box config line at its top).
  - Box API: ~/.arc2jobs/key, boxjobs.py (see the memory note arc2-jobs-gcp-boxes).
- **Adapters:** gs://arc2026-fnx-cache/b300_async_20261101/runs/D0/rl/adapter_step{N}/ (keep256_reap, r32, 156 tensors). Mint tokens via fnx-cache-rw impersonation (memory note gcs-model-cache).

## Deliver
1. A launcher (script + README section) that submits one x3 holdout28 arm on Son's v2 stack:
   - keep256_reap, NO skip-4: v2 + skip-4 breaks answers, see memory note v2-stack-no-skip4;
   - server-side stop bias −3, T 0.6 / top_p 1.0, seed configurable;
   - optional RL adapter step N from GCS, merged after the prune and before the requant;
   - same scorer output columns as b300_async_x3_audit.md.
   - Prefer the box type Son used (l4x4 if that's what v2od ran on). Say whether rtx6000x1 TP1 works.
2. Run base + step 24 once each, seed 20261030, as validation. Report wall time, tok/s, preemptions, scores, and how they compare with the slow judge's step-24 / base seed-1 numbers (26 / 22).
3. Write docs/experiments/fast_judge_port_20261101.md (≤600 words) with the numbers and how to run it.
