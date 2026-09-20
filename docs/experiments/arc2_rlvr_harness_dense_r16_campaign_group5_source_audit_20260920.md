# r16 campaign group 5 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the fifth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign.  It
was completed after host-side group scoring and the controller's verified skip
decision.  This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `5783df64`
- Policy adapter SHA-256: `d746942cdc396d390511c911da6e0871167ab7b194dc462902a73b8b46b5db5a`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Group seed: `2026092020`
- Group artifact SHA-256: `fa2a7b427044b7c07b5354b026af480b987738d4607780dcc855ba20082bae32`
- Valid siblings: 4/4
- Rewards: `[3.7888214111328122, 3.7944519042968747, 3.7812255859375, 3.7908843994140624]`

All four siblings independently wrote a solver, passed all three official
training pairs with minimum and mean pair accuracy 1.0, and solved the single
query exactly under the separate host-side grader.  They completed in 64.61–
172.25 seconds using 1,818–6,152 generated tokens.  The small reward contrast
within this group comes only from the modest token-cost term; it is not a
correct-versus-incorrect contrast.  Update 4 may therefore reinforce relative
efficiency among four correct programs, but this group alone says nothing
about task-disjoint accuracy improvement.

## Source audit

The four `solver.py` SHA-256 values are, by episode:

1. `eb003fde18b71512c9319a40d09d3adf6f1b843ce96ea7d18df1338828aef3ea`
2. `9c8fb93e596957883e2807c8472ddb56c7b4e70eda853ee300f5eccfbb0f7b6a`
3. `035eb3f06ebe2f34e57f6f01228ec81a70774995a0dbf8c1fbbcf8a614c45fd7`
4. `ca39754a863b2014d12a8916a5f54108505c9d1f090814cd60ab932b958e881b`

Each program implements the same supported general rule: partition the runtime
input into a 3-by-3 arrangement of equal rectangular blocks, find the nonzero
value in each block, and emit those values in block order.  Episode 2 derives
the block layout from factor candidates and one-nonzero-per-block occupancy;
the other three implement the directly supported 3-by-3 layout.  None contains
the task ID, a serialized input or output board, a per-example branch, a lookup
table, a filesystem read, or query execution.

For every sibling, sandbox `arc_data.json` contains only the three training
pairs.  The separate `challenges.json` contains training inputs and outputs but
only the query input; no query output is present.  The finalizer receipt
SHA-256 values are:

1. `3fd68e14dbe1ff5ef44d91116a86eb3a9444bdef1287800597eb50d4825e2718`
2. `c1ef5600d5dfee99c863d309e70dd75e79cf90b21ad27cc99de8fc931bc96071`
3. `e41f03fd4ee337c94562816a6f4f8037de4854fb465ac1eade41899bade59c00`
4. `e993ae7cd716e4745c525d3b691e8b9bee826200992ee66a6e32d52dac115e45`

The query label remained outside the model sandbox and was applied only by the
host-side reward builder after the four episode artifacts froze.  The
controller recorded `skip_low_dense_reward_contrast` at 6,186.32 campaign
seconds, retained three completed updates and the update-3 adapter, and moved
to group 6/task `fe9372f3`.  Thus the group is legitimate evidence of four
correct native trajectories, but it correctly produced no optimizer update,
gradient receipt, adapter, or optimizer checkpoint.
