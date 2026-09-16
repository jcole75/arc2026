# Shadow allocation feature inventory

- Sealed runs: **9**.
- Distinct exposed development tasks: **60**.
- Returned task-run records: **211**.
- Explicit first-candidate boundaries: **47**; training-passing at that boundary: **17**.
- Post-action training diagnostics: **41**.
- Observed top-2 query hits among returned records: **47/315**.

The extractor separates inference-visible static and progress features, post-decision action outcomes, and query-label outcomes. A source review corrected the boundary semantics: `solver_source_initial` and `initial_solver_execution` are recorded after rescue and any first-candidate repair, so they cannot be used to decide whether to spend that repair compute.

This inventory does not justify fitting or deploying a selector. Its 211 rows reuse only 60 tasks, and stop/continue actions were not randomized at each decision boundary. The next credible dataset needs 150-200 distinct development tasks, randomized action evidence, and task-disjoint validation.
