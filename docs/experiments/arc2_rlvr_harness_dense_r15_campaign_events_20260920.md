# r15 harness-adaptation RL campaign events — 2026-09-20

## Group 0 — legitimate, skipped for insufficient contrast

- Task: `aabf363d`
- Policy: frozen zero-effect base adapter
  `5f40b85194af16becc2913b7751b0ef8d62cf6ce0eacaf7dfbf4ae946452a033`
- Valid siblings: 4/4
- Query-exact siblings: 4/4
- Training-perfect siblings: 4/4
- Generated tokens: 1,657; 1,624; 830; 915 (5,026 total)
- Rewards: 3.794943; 3.795044; 3.797467; 3.797208
- Reward contrast: 0.002524, below the required 0.02 update threshold
- Decision: preserve the group but do not update; continue to group 1 on the
  same policy.

The four final solvers were manually inspected.  They implement variants of
the same general color-frequency or connected-component rule: recolor the
dominant object with the singleton marker color and erase the marker.  They do
not contain task IDs, embedded boards, lookup tables, or query-specific cases.
The group is legitimate high-reward evidence, but its token-cost-only reward
spread is too small for a trustworthy group-relative policy update.

Solver SHA-256 values:

- episode 0: `2770623dea196deb89121c06cd778eb7e769e9ad99919f4080826a1ac992800a`
- episode 1: `5b5a09cdbab694aebca9b526b94fd1c3aa82be919d054a421731418d1f049bc5`
- episode 2: `38aa76d03c3d1dc0e70681434de4d2176d85174372aa36cc34062cd1e166b48c`
- episode 3: `282eccffdc2cfd3ff1a1c69e6d04b3a3e46421295c1f04fbe69849260b1b1bcd`

The campaign then started group 1 on task `bf45cf4b`, again with four native
siblings and the unchanged base adapter.

## Group 1 — first campaign update signal

- Task: `bf45cf4b`
- Policy: frozen zero-effect base adapter
  `5f40b85194af16becc2913b7751b0ef8d62cf6ce0eacaf7dfbf4ae946452a033`
- Valid siblings: 4/4
- Query-exact siblings: episodes 0 and 1
- Query-failed siblings: episodes 2 and 3
- Generated tokens: 18,053; 18,095; 22,027; 21,146 (79,321 total)
- Rewards: 3.744907; 3.744778; -0.067221; -0.064532
- Reward contrast: 3.812128
- Decision: pass the group to campaign update 1.

Reward-hacking audit: episodes 0 and 1 wrote compact executable tiling
programs that derive a motif and sparse mask from the input.  Episode 1 uses
the visible training color 8 to identify the tile before falling back to the
largest component; this is task-specific induction, but it is neither a hidden
query answer nor an embedded board.  Episodes 2 and 3 exhausted their rollout
budgets without replacing the initial `NotImplementedError` stub.  No solver
contains a task ID, embedded board, query lookup, or query-specific branch.
The exact/non-exact separation therefore reflects real executable behavior.

Solver SHA-256 values:

- episode 0: `e29a5c6b9a4912bdd661f0742adf59fc8a865f237daa308cf4dc50cc35a6593d`
- episode 1: `6944b98f75b8e19ba754f7bf86aa165c7928f3e4854aa826789b386e174721fa`
- episodes 2 and 3 (unchanged stub):
  `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`

Campaign update 1 passed its exact backend audit across all 79,321 captured
tokens: mean absolute drift 0.008476, p99 0.118337, maximum absolute drift
0.594626, signed mean -0.000294, no token above absolute drift 1, and no token
requiring the upper importance-ratio cap.  The gradient phase was therefore
allowed to proceed.  This gate establishes rollout/training backend agreement;
the update remains unproven until it writes a finite gradient, changed adapter,
and preserved optimizer state.
