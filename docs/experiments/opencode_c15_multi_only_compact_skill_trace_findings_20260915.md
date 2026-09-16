# Compact-guidance bounded trace findings

- Scope: **6 paired tasks / 12 complete trajectories** (4 mechanism-targeted, 2 outcome-independent).
- Exact prompt change: one **488-character** appended addendum.
- Runtime direction: treatment faster on **4/6**, slower on **2/6**.
- Concrete failure: `13e47133` spent 1389.6s in the treatment solver stage without replacing the stub; only 6.3s remained for rescue, losing 2 paired outputs.
- Aggregate result remains treatment **14/63** versus source **15/63**.
- Decision: **keep rejected; do not replicate the current compact addendum**.
- GPT-6 Pro semantic review remains pending; no substitute model was used.
