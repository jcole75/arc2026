# Teacher/proposal overlap experiment

This experiment addresses an implementation bottleneck identified after the trained-teacher graph comparisons: the always-on teacher branch bypasses the proposal A projection overlap already used by the base-only runtime.

An isolated, manifest-bound copy changes only `nano_vllm_uno/layers/linear.py`. Proposal A is launched on the existing shared CUDA stream before base plus teacher computation. The main stream waits before proposal B accumulates into the completed base-plus-teacher output. Teacher adapter buffers, scaling, arithmetic ordering, masks and weights remain unchanged. CPU and TP>1 paths preserve the original implementation. No in-place changes were made to the frozen baseline source.

The six support/context/color variants run in a single teacher-adapted batch. Widths 1 and 4 receive one full unmeasured warmup each and two measured repetitions in order 1,4,4,1. Graph hit/miss counters and complete output arrays are captured. Root independently compares outputs both within this run and against the unmodified source batch run. Cross-run timing comparisons are exploratory; the paired width comparison is measured within each resident engine. No query labels are read.

Run: `/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_proposal_overlap_probe_20260909`.
Source manifest and exact patch: `SOURCE_MANIFEST.json`, `SOURCE_PATCH.diff` in that run directory.
Script: `scripts/run_nvarc_uno_teacher_proposal_overlap_probe_20260909.py`.
Systemd unit: `arc-nvarc-uno-teacher-proposal-overlap-probe-20260909.service`.

This remains a generation component experiment on three distinct teacher outputs, not a public ARC score, actual DFS equivalence result, multi-task adapter serving or end-to-end L4 measurement. A gain here alone cannot meet the research goal.

## Result and decision

Completed with all 24 measured outputs exactly matching the unmodified teacher batch reference through 598-token EOS. Every measured graph call hit. Within-run AR/width4 ratio: 1.133611x. Width4 took 24.280800s total for two batches, versus 23.954272s in the unmodified source run (ratio 0.986552x). This is no observed improvement; the small cross-run slowdown is not statistically established. **Do not promote the overlap patch.** Retain unmodified width4 for the actual DFS correctness test. Source and receipts are preserved; no production source was changed.
