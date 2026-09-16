# Rescue-only nonthinking pilot launch repair

The first pilot loaded the model but failed before ARC inference because the outer fallback parser did not accept `--no-write-rescue-disable-thinking`. Its 294.92-second startup is retained as infrastructure overhead and was reported by email. The native same-session test alone did not cover the complete CLI path.

The first packaging correction (`validationfix1`) then failed before STARTED: JSON reserialization changed the frozen challenge byte hash. Its input contents were equivalent, but the integrity check correctly rejected it. No GPU startup occurred for this attempt.

The running correction (`validationfix2`) preserves challenge/baseline/runtime-receipt bytes and adds only fallback CLI acceptance and metadata propagation. Actual generated argv was parsed by the real fallback parser locally and on GH200. The worker copy retained the true flag, and the default remains false. Public input validation, manifests, controller validation and native same-session configuration/restoration checks passed. Evaluator, model, seed, panel and treatment are unchanged from the intended pilot.

Current run: opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910_validationfix2. Root STARTED 1789016494.4709601; cutoff STARTED+990. Queued repeat: opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_seed09_random15_20260910_validationfix2. Root owns both dispatchers. No query labels were deployed.

The paired pilot is not yet evidence of model quality. Inspect actual captured rescue requests for enable_thinking=false, and final host-side score, before drawing a result. Model-load completion or synthetic transport tests alone do not prove successful task execution.
