# NVARC Uno width-four frontier DFS v3

This is a CPU-validated preparation for a root-owned GPU correctness gate. It
extends the frozen v2 block experiment into a complete returned-frontier
search on one support-only `aa4ec2a5` prompt. The v3 source fork is isolated at
`/media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v3_full/source`;
the pinned Uno source and the v2 result are unchanged.

## What the driver does

`nano_vllm_uno/engine/speculative_dfs.py` retains the v2 semantics and adds
`speculative_threshold_search`:

* The proposal uses the clean seed plus deterministic uniform noise IDs 1..12,
  with proposal LoRA mask `[0, 1, 1, 1]` for width four.
* The adapted teacher verifies every proposal position. The root logits score
  position zero and verifier row `i-1` scores proposal position `i`.
* Every strict cumulative-NLL sibling is materialized with copy-on-write KV;
  every admitted EOS edge is banked immediately.
* A worklist consumes the continuation and every sibling. A remaining one-token
  tail calls the same serial `incremental_threshold_dfs` implementation with
  the branch's absolute prefix and cumulative score.
* Deadline, 931-token cap, and page-pool exhaustion are reported as
  inconclusive. They never become a false complete result.

The runner then executes a serial teacher-only pass followed by the width-four
frontier pass on the same resident model and adapters. It records candidate
full-token sequences, cumulative scores, candidate-set equality, exact score
equality, first difference, pass order, and page reclamation. Wall times are
descriptive only; this artifact makes no speed claim.

## Preparation and checks

Prepared root:

`/media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v3_full`

The fork manifest verifies 105 source files. The prepared plan fixes FA2,
eager execution, 32 KV pages, `decode_timing=False`, local files only, EOS ID
15, ARC IDs 0..10 plus 15, threshold `cumulative_nll < -log(0.2)`, and the
Qwen ARC cap of 931 generated tokens. Query outputs are not read.

The pinned runtime CPU checks passed:

```text
block probe: complete
frontier probe: complete
frontier/serial candidate_set_equal: true
frontier/serial scores_equal_exact: true
frontier candidate_count: 2 (toy semantic gate)
GPU launched by this preparation: false
validate-only: valid_cpu_only
```

The toy gate is only an ownership and candidate-preservation check. It is not
evidence of ARC accuracy or of a real-model speedup. The real run, if root
chooses to dispatch it, is the command stored in `COMMANDS.txt` and writes
`RESULT.json` only after both passes finish and all branch pages are reclaimed.

## Remaining gate

The GPU phase should be judged by the real receipt. A `complete` result requires
both searches to finish without deadline, cap, or resource exhaustion and to
have identical candidate membership. `complete_search_mismatch` means both
passes finished but block verification changed the candidate set; it is a
correctness failure for this proposal path. `inconclusive` means the search
did not finish and must not be scored as a pass. No ARC query labels are used,
and this support-only diagnostic is not an ARC score evaluation.

## Actual GPU result — 2026-09-09

Root dispatched the frozen bundle on the local RTX 3090. Both full searches
completed without a deadline, length cap or resource limit. Both returned
the same single 598-token completion ending in EOS.

| Pass | Search seconds | Terminal candidates | Cumulative NLL |
|---|---:|---:|---:|
| Serial teacher | 37.132 | 1 | 0.00714111328125 |
| Width-four speculative frontier | 61.865 | 1 | 0.00634765625 |

The speculative pass took 1.666 times as long. It ran
198 proposal blocks and materialized 150 alternative branches. There was
never more than one pending branch. Candidate membership matched, but exact
cumulative scores did not (absolute difference 0.00079345703125). This
passes only the one-prompt candidate membership gate. It does not establish
threshold or candidate-ranking invariance on other tasks.

This implementation is not a speed improvement. The next step is to inspect
redundant proposal, verification and alternative-branch execution before
spending on a larger GPU evaluation. Timing is one ordered pair on the
same resident model, not a randomized benchmark. No query outputs were read,
no ARC accuracy was measured and no L4 claim follows.

Result SHA-256: `e3f0c437dcde25b2bd8f91a169393e12fee737aa41388cde8f9d5bb878ce255a`.
The immutable `RESULT.json` and `ROOT_RESULT_REVIEW.json` are in the prepared
run directory above.
