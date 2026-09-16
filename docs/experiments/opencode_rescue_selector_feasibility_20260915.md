# Rescue task-selector feasibility

- Completed overlap: **16/30 tasks**.
- Rescue ran: **14 tasks**; outcomes versus OFF: 6 improved, 8 tied, 0 worsened.
- Rescue did not run: **2 tasks**; changed outcomes: **2** (38007db0, 58f5dbd5).
- All completed-overlap ON tasks had final training pass: **True**.

**Decision: do not fit or deploy a task selector from this pair.** Same-seed concurrent serving did not create task-level counterfactual labels, ON censored 14 tasks, and training pass has no variation in the completed overlap. Continue the preregistered arm-level replications. A selector needs repeated task-action trials or randomized checkpoint-level actions with task-disjoint validation. Query labels remained host-only.
