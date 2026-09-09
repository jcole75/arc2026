# NVARC Uno width-four speculative DFS frontier

This is a bounded preparation artifact for a width-four proposal/verifier
experiment on task `aa4ec2a5`. It is separate from the frozen serial DFS
source and makes no ARC score or throughput claim.

The source fork is
`/media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v1/source`.
It copies the root-v5 serial branch implementation and adds
`nano_vllm_uno/engine/speculative_dfs.py`. The runner-facing API is
`BranchKVRunner.forward_block()`: it COW-forks a logical prefix, reserves the
whole block, calls the real `ModelRunner._run_block`, passes a `[0,1,1,1]`
proposal mask for the clean replay seed/noise rows, and returns all position
logits. The parent page table remains unchanged.

`expand_verified_block()` scores position zero with the committed root logits
and every later position with the corresponding verifier row. It uses the
existing strict `cumulative_nll < -log(0.2)` calculation with BF16 cumulative
score rounding, banks every admitted EOS edge immediately, and materializes
every admitted non-proposal sibling with a serial COW advance. The proposal
can therefore order work, but cannot delete a teacher-admitted answer.

The CPU probe passed with these checks:

- an adversarial proposal is rejected at position 1 while multiple root and
  second-position siblings remain materialized;
- an EOS sibling is retained and all terminal beams end in token 15;
- all four verifier rows are consumed;
- the proposal mask reaches the block runner as `[0, 1, 1, 1]`;
- a four-row block writes only the child COW pages and leaves the parent KV
  tail unchanged.

The prepared plan and CPU receipt are in
`/media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v1`.
The reviewed command is:

```text
/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python /home/jcole75/arc2026/scripts/run_nvarc_uno_speculative_dfs_probe_20260909.py --run --prepared-root /media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v1
```

The GPU phase is root-owned and was not launched here. It runs only the first
frozen support prompt, uses the authentic teacher export plus the rank-8
proposal adapter, and writes a block frontier receipt. It does not continue
the returned sibling states through serial DFS, so even a clean block result
must be labelled `complete_for_block`; the full threshold search remains
unfinished. Near-threshold BF16 branches can differ from a full-prefix
implementation, so this artifact records candidate scores and ownership
receipts rather than claiming bit-exact cumulative-score equivalence.
