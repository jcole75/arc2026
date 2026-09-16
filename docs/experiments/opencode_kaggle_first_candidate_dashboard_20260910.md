# First-candidate Kaggle feasibility dashboard

The local research status endpoint now reads the root-owned
eval_out/opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910/KAGGLE_STATUS.json
receipt and exposes the private Kaggle diagnostic in the current workload list.
The existing Vast first-candidate card remains separate.

The card labels RUNNING as Kaggle API lifecycle evidence. It does not infer
that four L4 devices are active, that the model has passed admission, or that
predictions and scores exist. Those fields remain unavailable until a separate
root poll writes affirmative evidence. A stale root receipt becomes STALE and
is removed from the active workload view.

The displayed protocol is the fixed public random15 panel: 15 tasks, 23
queries, concurrency 15, and a 1,800-second startup-inclusive cap. The card
states that this is public-only diagnostic work with no competition submission.
The companion PUSH_RECEIPT.json contributes only the verified private
NvidiaL4/offline/version metadata; no provider or remote action is performed by
the dashboard observer.
