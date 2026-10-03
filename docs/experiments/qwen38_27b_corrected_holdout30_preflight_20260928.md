# Qwen3.8-27B compact TTT: corrected holdout30 preflight

The earlier 500/128/32 run is a one-task systems measurement. Its first stage
was 500 microbatch-one supervised leave-one-out updates from 92 public ARC-2
training tasks, selected to fit 384 tokens. The second stage adapted on 128
augmentations of the same three demonstrations of `0520fde7`; it preserved
AdamW optimizer moments across the boundary. It did not evaluate per-task TTT
on a panel and should not be cited as a holdout30 quality result.

The fixed ARC-2 holdout30 panel is
`docs/experiments/arc2_holdout30_label_free_panels_v1.json`, with 30 tasks and
50 queries. The challenge SHA-256 was verified against the panel manifest.
No query solutions were loaded during this preflight.

## CPU checks

- The saved 77-token map covers every unaugmented leave-one-out training row
  and query prompt. A complete 128-row/32-view augmented length preflight
  found a 4,717-token maximum training sequence and 4,804-token maximum query
  prompt. The old 1,024-token context was inadequate for 28/30 training tasks
  and all 30 inference tasks.
- The panel has 3,840 TTT updates and 1,600 query views at the requested
  128/32 budgets. Matched before/after AIRV32 controls would require another
  1,600 query views.
- Of the 94 visible training outputs, 88 exceed the old 128-token output cap.
  Median output length is 341 tokens; maximum is 1,801 tokens. A panel run
  needs a materially larger label-free generation cap, such as 2,048 tokens.
- Length receipt:
  `/media/jcole75/8T/arc2026-runs/qwen27-pt500-ttt128-airv32-20260928/holdout30_cpu_preflight.json`.

## RTX 3090 capacity probe

A separate, unsaved one-row backward pass and one-token query prefill used
only visible challenge data for task `16b78196`. The original inference server
was restored and verified after the probe.

| Measurement | Result |
|---|---:|
| Model load | 389.78 s |
| Backward pass on 4,717 tokens | 49.28 s |
| Training peak allocated / reserved | 21.682 / 21.828 GiB |
| Prefill on 4,804 tokens | 7.87 s |
| Prefill peak allocated / reserved | 18.820 / 21.828 GiB |

The probe establishes that the longest visible training row fits, with limited
GPU headroom. It does not establish that 2,048-token decoding always fits or
that every long-context gradient stays finite. Probe receipt:
`/media/jcole75/8T/arc2026-runs/qwen27-pt500-ttt128-airv32-20260928/holdout30-capacity/probe.json`.

The two measured training points (roughly 3.6 s at 300 tokens and 49.3 s at
4,717 tokens) imply about 23 hours for 3,840 updates using the panel's median
task lengths. At the original run's 4.28 generated tokens/s, 1,600 views of
341 output tokens would add about 35 hours of decoding before prompt prefill;
matched controls would roughly double inference. These are coarse projections,
not completed panel results, and show why the earlier 50-minute estimate cannot
be applied to this panel.

The existing local `nvarc_augmented_rebuilt_v2_balanced` manifest records
exclusion of all 30 holdout task IDs and 144 exact pair hashes. Its `train`
split is a large Arrow dataset of augmented puzzle messages. The user chose
fresh pretraining. A seeded sample of 500 distinct puzzle roots was prepared
from all ten corpus components, with a 4,096-token sequence cap and no
holdout answers. It has a median 2,485-token sequence, 1.20 million sequence
tokens total, and retains the same 77 native Qwen token rows. Frozen rows:
`/media/jcole75/8T/arc2026-runs/qwen27-nvarc-pretrain500-holdout30-20260928/prepare-v1`.
The requested follow-on budget was reduced to 32 TTT updates per task and
AIRV8 using the eight D4 geometric views. Across the fixed holdout30 panel,
that would be 960 TTT updates and 400 query views. It has **not** run.

## Aborted pretraining and host incident, 2026-09-28

The fresh NVARC pretraining job started at 18:35 CDT and completed only 18 of
500 optimizer steps. Its terminal receipt is `run-v1/run.json` with
`status: failed`; no adapter checkpoint or `COMPLETE` marker was written.
At 18:48:10 CDT, the kernel logged NVIDIA Xid 79, “GPU has fallen off the
bus,” followed by Xid 154 requesting a node reboot. PyTorch then raised
`CUDA error: unspecified launch failure` during backward. The host booted
again at 18:49 CDT. The training job and prior inference service are both
inactive after reboot; no GPU compute process remains. This occurred during
the training load, but the log does not by itself distinguish GPU hardware,
power, PCIe, driver, or other underlying causes. Recorded peak allocated VRAM
was 21.11 GiB; the kernel log did not report a system OOM in the incident
window. The experiment is suspended. Do not automatically restart pretraining,
TTT, or AIRV from this run.

## Isolated linear-kernel probe also aborted, 2026-09-28

The official Qwen3.5 documentation identifies `fla` and `causal_conv1d` as
the DeltaNet fast-path dependencies. They were absent from the project venv.
Versions `fla-core==0.5.2` and `causal-conv1d==1.7.0` were installed only in
an overlay under `/media/jcole75/8T/arc2026-cache/qwen27-kernel-probe/overlay`;
the project venv was not modified. Import checks passed. A bounded 128-token,
four-head comparison probe then reached `delta starting`, after which the host
abruptly rebooted at 19:33 CDT. There is no completed comparison receipt.
Unlike the first incident, the previous boot's journal ends at 19:32:10 without
an Xid or OOM entry, so the second reset's immediate cause is unrecorded.
Neither speed nor numerical agreement was established. No further GPU tests
or training should be launched from this experiment until the repeated host
reboots have been diagnosed outside this run.
