# Uno width-four speculative frontier v2

This is the frozen v2 preparation for the NVARC Qwen3-4B proposal/verifier
frontier. It is separate from the root-v5 serial DFS fork and has not been
run on a GPU.

Prepared root:
`/media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v2`

The v2 source adds a real `BranchKVRunner.fork_prefix()` and
`forward_block()` API plus `speculative_dfs.py`. The proposal path replays a
clean seed with mask `0` and noise rows with proposal mask `1`; teacher
verification runs all four positions. Every strict BF16 cumulative-NLL edge
is considered, EOS is banked immediately, and each non-proposal sibling is
materialized with an isolated COW branch. An EOS proposal is admitted exactly
once and is terminal, covered by an adversarial CPU test.

Pinned-runtime `--prepare` and `--validate-only` pass. The CPU receipt covers
wrong-proposal rejection, multiple siblings, EOS preservation, all verifier
rows, proposal mask propagation, parent KV isolation, and page reclamation.
The prepared runtime explicitly sets 32 KV pages and disables per-forward
decode timing. The GPU result is intentionally scoped to
`complete_for_block`; serial continuation through all returned branches is
still required, so there is no complete-search, ARC-score, or speed claim.

Root-owned launch command:

```text
/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python /home/jcole75/arc2026/scripts/run_nvarc_uno_speculative_dfs_probe_20260909_v2.py --run --prepared-root /media/jcole75/8T/arc2026-runs/nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v2
```


## Root GPU result

The real-model block check completed on the local RTX 3090. The learned proposal was `[4, 7, 4, 4]`; the teacher rejected position 1 and retained the alternate suffix `[4, 4]`, matching the serial incremental reference prefix. All 32 pages were reclaimed after four page copies. This establishes the proposal/verifier path and rejected-proposal fallback on the actual 4B model. It does not establish full-search coverage, exact numerical score equivalence, ARC accuracy, or speedup. Full serial-versus-speculative search remains the next experiment.

`ROOT_RESULT_REVIEW.json` binds the result and serial reference hashes. Result SHA-256: `f2315a46b39cae12c9fbf9626819f9b7a8421f55787765c5fb270d0833fca0ec`.
