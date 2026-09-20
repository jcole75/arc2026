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
