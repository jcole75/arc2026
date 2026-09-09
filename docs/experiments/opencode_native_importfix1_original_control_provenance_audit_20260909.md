# Current-source original-control provenance audit

As of 2026-09-09T11:47:38.275196856Z, the authoritative 2,100.5326447486877-second
denominator is the original arm of
opencode_rlm_matched_random15_20260908. It uses the fixed random15 panel
(15 tasks, 23 query rows), Qwen3.8-27B NVFP4, concurrency 15, sampling seed
20260910, root context 65,536, output limit 32,768, and an uncapped outer run.
Its candidate gate is 6.0 top-2 points by 1,050.2663223743439 startup-inclusive
seconds.

The historical receipt is bound to:

- Plan:
  eval_out/opencode_rlm_matched_public_pairs_20260908/random15/PLAN.json
  (SHA-256 91b24c0fa9198b3cadab14dd00bd713ed139625a777a6f524f8733936fae5286)
- Executable bundle:
  eval_out/opencode_rlm_matched_public_pairs_20260908/random15/bundle_public_priority
  (SHA256SUMS SHA-256 0b211a9f43252432964d54082daa10fc2c3bd8062687ba13afc21714e4714049)
- Original argv:
  bundle_public_priority/COMMANDS.json
  (SHA-256 b724d3760d1c6f0ef6e7afcca8d6339aeceb6bb737a2a1a57f230a843b9fd1f0)
- Actual server command:
  /media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/server_command.json
  (SHA-256 0820304628b960f22af7f1e92fb4ef475091c2e39d0e1bc013b68751147e9104)
- Historical CLOCK:
  /media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/original/CLOCK.json
  (SHA-256 b16a3a94d031b0cee80ce42e9834eefac35b2510fb8927b931a1b9356f67c4cb)

The actual historical server command used 262,144 context, 40 GiB KV cache,
15 sequences, 32,768 batched tokens, MTP2, and the recorded source image
sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d.

The current original policy is implemented by
scripts/opencode_matched_eval_policy.py, in _common_argv and _original_argv.
The original policy retains a 1,200-second per-stage cap, six unmodified steps,
600-second no-write rescue with eight steps, the structured synthesis and
code-only phase-2 prompts, visible-SJF ordering, and the documented short
precommit/recovery/final guards. It does not use the RLM flags
disable-runtime-recovery, disable-direct-candidates, rlm-training-context,
no-task-timeout, stop-on-training-pass, or rlm-compaction-policy.

The 2026-09-06 full-concurrency artifact is a different historical experiment:
it used seed 20260905, a 1,380-second outer budget, and its result has 19 query
rows. Its 1,245.179-second candidate runtime and 1,388.45-second gate must not
replace the 2,100.5326447486877-second matched random15 denominator.

## Why importfix1 is not historically matched

The current native importfix1 plan correctly records historical_match_claim=false
and historical_match_status=invalid_due_to_broad_source_drift. Its current
prepared bundle has 31 manifest entries versus 27 in the historical bundle.
The common-file changes are:

- scripts/eval_opencode_precommit_reconcile_arc2.py
- scripts/opencode_matched_eval_policy.py
- scripts/run_nvarc_opencode_fallback.py
- scripts/run_rlm_vision_pair.py
- src/modules/opencode_arc_runner.py

It also adds the autonomous-artifact and compaction-continuation modules plus
the runtime receipt. The current bundle manifest is
7121b4b176d354e47cb769dbab69ccade0cdd51eeb31b99e8c90638f52e1b684 and the
current source snapshot receipt is f70c51f96f0f2fac3c8808f1f0817a1d22aeb0e55b13c996e0cbbeb30919d980.
The shared historical label 97e859... is therefore insufficient to establish
source equivalence.

The normalized serving settings are comparable: the historical actual command
and current importfix1 command differ by the run-specific port and receipt
identity, while both use the same image, 40 GiB KV cache, 15 sequences,
32,768 batched tokens, 262,144 context, and MTP2. The executable harness and
policy source are the material drift.

## Required fresh control

Prepare a new original arm from the current importfix1 source bundle, for
example run id opencode_rlm_original_control_random15_20260909_importfix1.
Reuse the current random15 challenges and empty baseline byte-for-byte, with
challenge SHA d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0,
15 tasks, 23 query rows, panel-selection seed 202609072127, and sampling seed
20260910.

Generate its argv through the current frozen runner using the original arm
(policy=original, vision=false), then hash that generated COMMANDS.json. Keep
the current source snapshot, repaired evaluator, and runner unchanged. Keep
root context/output, c15, digits encoding, deadline-seconds 0, final-buffer 0,
the same image/mount, and the normalized serving command above. Use a unique
model/capture port and record the child sampling-seed environment explicitly;
the vLLM server initialization seed and evaluator sampling seed are separate.

For an apples-to-apples current-source comparison, share any artifact-delivery
or early-runnable-hypothesis flag that the candidate uses across both arms.
The native continuation flag, native continuation plugin, and RLM compaction
policy remain treatment-only when that is the intended factor. The original
arm keeps its structured-repair policy settings and stop_on_training_pass=false.
Require an uncapped outer lifecycle, startup-inclusive CLOCK, capture drain,
natural terminal receipt, and host scoring only after terminal.

Until this fresh current-source original arm exists, the old 2,100.5326-second
run is a historical denominator only. It cannot by itself validate a
half-time claim for the importfix1 native or early-hypothesis candidate.
