# Incremental Uno threshold search and real-model cache isolation

Root v5 successfully reproduced the saved full-prefix search's complete 598-token candidate in 35.970685 seconds on the local RTX 3090. It evaluated 598 nodes with 597 incremental forwards, used 13 KV pages, and reclaimed all pages afterward. No deadline or 931-token cap was hit. This is an implementation milestone, not an ARC accuracy result or a speedup over standard NVARC, which already uses incremental KV caching.

The candidate's cumulative rounded NLL is 0.0071411133, versus 0.0057067871 under full-prefix recomputation. Candidate membership agrees on this highly confident single-path prompt; exact numerical probability equivalence is not established. The previous strict prefill-logit gate remains failed and must not be relabeled passed.

Before launch, root corrected the prepared prototype's GPU cache layout, enabled inference mode on child forwards, banked admitted EOS candidates before descending, bound the completed reference hash, selected the same first prompt, and froze a 32-page pool. The earlier implementation's ownership-transfer repair prevents retaining one private page per token depth. Original and superseded source forks are preserved.

Validation has three distinct scopes:

- CPU checks cover a 600-step path, sibling ownership after a long prefix, page reclamation, ARC newline admission, and multiple terminal branches.
- A CUDA copy test uses the actual flattened-slot kernel and verifies the entire resulting cache, unchanged source, and unchanged unrelated pages.
- A full-model sibling test forces prefixes `0`, `1`, and `0 -> 2`, then repeats the first child and grandchild after interleaving siblings. Parent KV bytes stay unchanged; repeated logits agree exactly; all five copy-on-write operations and final page reclamation pass. Forced prefixes are diagnostic inputs, not ARC answers.

Runs:

- `/media/jcole75/8T/arc2026-runs/nvarc_uno_dfs_incremental_aa4ec2a5_20260909_root_v5`
- `/media/jcole75/8T/arc2026-runs/nvarc_uno_real_branch_isolation_20260909`

`ROOT_RESULT_REVIEW.json` binds and independently compares full candidate arrays and the sibling-test receipt. The checkpoint, support-only teacher adapter, and first frozen prompt match the saved reference. No query labels were read. No learned diffusion proposal is active in either run. Next work adds speculative block advancement while retaining every threshold-admitted alternative and EOS candidate; it must be compared to this serial incremental implementation.


### Page-boundary branch validation

The separate real-model diagnostic `nvarc_uno_real_branch_boundary_isolation_20260909` completed with all nine checks passing. It uses a 2,560-token prefix ending exactly at a KV page boundary, then interleaves forced child and grandchild prefixes. Full parent pages remain shared and unchanged, writable child tails remain private, repeated branch logits are bit-identical, and all 32 pages are reclaimed. Two deeper partial-tail copies were exercised. This complements the prior 2,600-token partial-tail test; neither diagnostic is an ARC prediction, score, or speed result. The frozen root-v5 implementation was not changed.
