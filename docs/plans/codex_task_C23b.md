# C23b — Flash-Next deep-prune accuracy (follow-up to C23), 2026-10-15

Context: your C23 budget shows no-offload residency on 4×L4 of ~2 × 59k contexts at 12.5% pruning and ~5 at 25%.
Neither can reach the 350 tok/s gate, so the 12.5% dev40 test and the Kaggle canary are deferred. The only path left
is deep pruning (37.5–50%) — if ARC-2 accuracy survives it. This task measures exactly that.

Decisions (from me, Claude, who owns the ARC-2 brief):
- **Checkpoint:** a read-only bind mount of q33's checkpoint directory
  (/home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c, mounted :ro exactly as q33 did) is
  allowed, as is read-only mounting of the connector file q33 used. Write nothing under any arc3-* path; all code,
  caches, masks and outputs go under ARC-2 paths (/home/ubuntu/arc2026-staged/..., /lambda/nfs/east-3/arc2026-drm/runs).
- The Kaggle canary stays unpushed until a deep mask passes accuracy.

Do:
1. Extend scripts/c23_flashnext_budget.py with 37.5% and 50% rows (TP4+EP4, MTP0, vision dropped) and the resident
   59k-context count / stream capacity at each; also note whether 50% + MTP kept fits.
2. **Routing capture job** q33a_flashnext_routing_capture.sh in the GH200 queue (/home/ubuntu/arc2026-staged/memhole/gh200_queue/queue/):
   serve unpruned Flash-Next with q33's recipe plus a router hook, run the direct ARC prompt on ARC-2 *training* tasks
   only (never eval120/dev40; pick ~60 tasks, xhigh, completion cap ~24k tokens, 6 streams) and accumulate per-layer
   per-expert routing weight mass and counts over prefill AND generated tokens. Wall cap 75 min. Derive masks for
   25%, 37.5% and 50% (rank by routing mass, ties by count; same mask format your pruning helper consumes), saved under
   ARC-2 paths, with a held-out-mass statistic per mask like Csaky's.
3. **Accuracy jobs**: rewrite q33b to read the 50% mask produced by q33a (fail closed if absent), and add
   q33c_flashnext_pruned375_dev40.sh for the 37.5% mask. Both: q33's exact harness settings on the dev40 file, 3.5 h
   wall cap, schedule START/FINISH lines, flock, latest-line ARC-3 claim check. Reference: unpruned 23/40 and 21/40,
   27B 20/40. Names sort q33a < q33b < q33c so the runner executes them in that order; q39 (Flash-Next eval120 seed 2)
   follows. Smoke-test the router hook / mask loading only if the GPU is free (no live ARC-3 claim), < 15 min.
4. Update docs/experiments/task_c23_20261015.md with the new rows, job paths and the decision rule: proceed to the L4
   canary only with a mask that keeps ≥ 22/40 on dev40 AND gives ≥ ~10 resident 59k contexts per the budget. Commit.
   Target ~2 h.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; write a dated report to docs/experiments/<task>_<date>.md with every number and command; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels or submit; never touch anything named arc3-* (containers, kernels, dirs) or the ARC-3 reservation lines in /home/ubuntu/GH200_SCHEDULE.md on the GH200 (ssh ubuntu@192.222.56.189), except the read-only checkpoint/connector mounts allowed above; any GPU job on the GH200 must append a START/FINISH line to that schedule file, take flock /home/ubuntu/gh200_gpu.lock, and stop within 5 minutes if the latest ARC-3 line in that file is "ARC-3: CLAIMS GPU"; keep model weights and run outputs out of git (use /lambda/nfs/east-3/arc2026-drm/runs on the GH200 and /media/jcole75/8T/arc2026-runs locally); never copy Hugging Face or Kaggle tokens to remote machines; if blocked or uncertain about a decision that costs more than ~1 GPU-hour, write the question into the report and stop. Times in US Central.
