# NVARC Uno width-four frontier DFS v4: verified-prefix reuse

## Why v4 exists

The frozen v3 real-model receipt is complete and candidate-safe, but slower:

| pass | wall time | proposal blocks | materialized siblings | terminal candidates |
|---|---:|---:|---:|---:|
| serial teacher DFS | 37.132 s | 0 | 0 | 1 |
| width-four frontier | 61.865 s | 198 | 150 | 1 |

The candidate sequence was identical. The frontier score differed by
`0.00079345703125` (`0.00634765625` versus serial `0.00714111328125`), so v4
does not relax the existing candidate comparison or threshold semantics.

The likely repeated work is in v3 sibling materialization. For each admitted
alternative, v3 copied the parent and replayed the already accepted proposal
prefix one token at a time before forwarding the alternative edge. With 150
siblings this can repeat up to three accepted-token forwards per sibling in a
width-four block, in addition to the alternative forward. This was inferred
from the frozen v3 source and counters; v3 did not time those subphases
separately.

## Isolated v4 change

The v4 fork is at
`/media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v4_reuse/source`.
It leaves v3 untouched.

`BranchKVRunner.advance_from_prefix` forks a logical prefix directly from the
full teacher verifier state, copies the partial KV tail when needed, and runs
only the alternative token. `expand_verified_block` uses this path for every
non-proposal sibling. The verifier state remains the owner until all siblings
are materialized, after which normal reference counting releases it. The
candidate worklist, EOS banking, strict threshold, and serial control remain
unchanged.

The next real receipt records separate timings for prefill, search, cleanup,
proposal forwards, verifier forwards, sibling materialization, serial tails,
worklist total, and page allocation/copy/reclamation. This distinguishes a
real reduction in model forwards from a page-copy or ownership cost that could
erase it. The verifier timer stops immediately after its block forward, before
sibling expansion, so the phase fields do not double-count sibling work.

## CPU and preparation gates

Prepared root:

`/media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v4_reuse`

The pinned runtime checks passed:

* block-level proposal/verifier/EOS/sibling preservation;
* real CPU-shaped verifier snapshot fork, with invalid suffix isolation;
* full toy frontier versus serial candidate membership and exact score equality;
* all branch states closed and all CPU pages reclaimed;
* `--validate-only` returned `valid_cpu_only`.

The CPU tests do not establish real-model quality or speed. Root must run the
prepared command in `COMMANDS.txt` and compare v4's candidate set with the
frozen v3 receipt. A deadline, cap, resource exhaustion, or candidate mismatch
remains inconclusive or failed; it cannot be promoted as an optimization.

No query labels are read, and no ARC score or speed claim is made by this
preparation.

## Root GPU result — 2026-09-09

Both searches completed and reclaimed all 32 KV pages. They returned the same
single 598-token completion. Exact cumulative NLL differs by
0.000701904296875; invariance near the pruning threshold is not established.

| Pass | Total search-pass seconds | Prefill seconds |
|---|---:|---:|
| Serial | 36.976 | 1.181 |
| Speculative prefix reuse | 46.286 | 0.392 |

The speculative arm is still 1.252 times as slow as
serial. Its search took 45.894s: proposal forwards 20.580s, teacher verifier
forwards 16.655s, sibling materialization 8.184s. It used 197 proposal blocks,
148 sibling forwards, reused 257 prefix tokens and made 539 KV page copies.

Compared descriptively with the previous v3 run (61.865s), prefix reuse
removed roughly 25% of the frontier pass time. That is not a randomized
paired improvement estimate. Within the new resident-model pair it still
loses to serial; draft plus verification alone already costs more than the
serial search. Do not promote it as an NVARC speedup or an ARC score result.
No query outputs were read. Larger engineering investment needs a concrete
plan to reduce proposal/verification overhead or improve real batched
throughput, rather than another single-prompt timing tweak.

Result SHA-256: `49956f075c862803f74e3246d1889369156ac83d8c8c0267fd4644704637e5f7`.
