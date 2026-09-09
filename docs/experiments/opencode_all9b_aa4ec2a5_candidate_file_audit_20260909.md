# `aa4ec2a5` candidate-file delivery audit

This is a training-only delivery diagnostic for the failed tail task from
`opencode_rlm_all9b_autonomous_random15_20260908`. The original remote
workspace was inspected read-only at
`/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_all9b_autonomous_random15_20260908/text/pilot/scratch/scratch_aa4ec2a5`.
The three files existed there, but the workspace was not present in the local
archive. No original file was changed.

## Source inventory and API

| file | bytes | source SHA-256 | top-level callable shape |
|---|---:|---|---|
| `solver_final.py` | 1,600 | `44f62404a0d0ccdd3d6fdee255393d003ee3514de5482f37fd361712e9b9b100` | `solve(data)`; no `transform(grid)` |
| `solver_clean.py` | 1,089 | `bbee1753fa7113e9cf8576f6d43c63d3978b0332a709068ec2abae3997045029` | top-level script; no `transform(grid)` |
| `solver_full.py` | 1,333 | `6e6036351a0931d58c06e439442e655bea4301f8ed1fe349fef3f3f8a3974c5e` | `solve_one(inp, out_ref)`; no `transform(grid)` |

None of the three files is a candidate that could have passed merely by being
renamed to `solver.py`. `solver_final.py` and `solver_clean.py` are scripts
that read the whole training payload and write `solutions_clean.json`.
`solver_full.py` requires a reference output (`out_ref`) and only evaluates
one transposed training example, so it is not a general input-only transform.

## Isolated training-only execution

I extracted only `aa4ec2a5.train` from the frozen challenge bundle and wrote a
three-pair fixture. The fixture SHA-256 is
`c5fed4d1925c344ca7641e211557359f1dd275603faa7c9e7c83180d2d312eb9`.
The test input and all non-training fields were discarded before execution.

Each script was run from a fresh 8T scratch directory with Bubblewrap,
`--unshare-net`, read-only system mounts, a writable disposable `/workspace`,
and CPU/address-space/file-size/file-descriptor limits. The resulting receipt
is `/media/jcole75/8T/arc2026-runs/opencode_all9b_aa4ec2a5_candidate_audit_20260909.W76G0b/AUDIT_RECEIPT.json`
with SHA-256
`7da832755412da4c4a0989bf08bafc1bfa440f64cdf230632a692ba5873b35f1`.

| file | exact training pairs | diagnostic result |
|---|---:|---|
| `solver_final.py` | 0/3 | generated three outputs; cell mismatches `[461, 476, 226]` |
| `solver_clean.py` | 0/3 | generated three outputs; cell mismatches `[461, 476, 226]` |
| `solver_full.py` | 0/1 checked | reported 101 mismatches for its one hard-coded example and emitted no complete output file |

These are script-level training checks because the files do not implement the
standard `transform(grid)` API. They are not an official score or promotion
result. The evidence shows that no usable general transform was saved under
an alternate filename: the files both fail the three training pairs and fail
the expected solver interface. No query inputs, query outputs, or host labels
were read or used.
