Source-first review

The matched compaction policy is an intended one-factor intervention, but the displayed source does not establish that it is one at the inference boundary. Arcgentica’s effective hierarchy under this configuration is one root plus at most one child—not the parallel recursive strategy illustrated in its prompts. Neither observation establishes a performance advantage or disadvantage.

The most consequential concrete issues are the delegation-budget mismatch, cancellation suppression in _attempt, and recording resource release before cleanup. Separately, the pilot’s output counter and single-candidate return path do not establish official top-2 yield.

I distinguish source facts from runtime-impact hypotheses below. References are to the supplied filenames and functions. The complete files, their stated hashes, native OpenCode compaction implementation, Agentica request adapter, and _eval implementation have not been independently inspected. The matched-policy excerpt also ends before its compaction-agent modification and return. Small Python reproductions mentioned below test control-flow patterns, not either solver’s performance.

1. Compaction: what can be lost or preserved?
Finding 1 — Conversation memory, durable files, and executable REPL state are different preservation problems

Evidence and source fact. The displayed routing code manipulates configuration; it does not show deletion of workspace files or serialization of interpreter state. Workspace staging writes support scripts, configuration, and a README, and invokes host-fixture creation. The state ledger and native REPL are conditional features; their activation in this pair is not established by the excerpt. The marker training_context_externalized=True is not itself proof of a complete recovery interface.
Sources: qwen38_compaction_routing.py; eval_opencode_precommit_reconcile_arc2.py, workspace staging.

State or information	What the supplied source establishes	What remains unresolved for both routes
Conversation history: hypotheses, rejected rules, observations, tool results	Both arms use the surrounding OpenCode machinery; the policy selects a compaction route.	Which messages are summarized, retained verbatim, pruned, or reconstructed.
Durable source files and task resources	Scripts and README are staged; host-fixture construction is invoked. No displayed routing operation deletes them.	Whether every needed resource remains discoverable and readable after compaction.
Live Python variables, imports, functions, caches, and object identity	The routing helpers do not implement interpreter-state preservation.	Whether the same REPL worker survives, and whether its handles and namespace remain accessible.
Code appearing only in a conversation or tool invocation	No displayed mechanism guarantees that such code becomes a durable, standalone file.	Whether it survives through a transcript, live interpreter, saved file, or none of these.
Relationships between those layers	A ledger option exists.	Whether “this function passed these examples” remains bound to the correct source version and interpreter state.

Hypothesis and alternatives. A summary can preserve a transformation idea while losing the exact implementation, rejected exceptions, or evidence supporting it. Conversely, executable code may remain intact while the model forgets its filename or function name. Either can cause needless rewriting, stale edits, or repeated failed tests. The benign alternative is that native compaction already preserves sufficient instructions and stable handles, making recovery cheap.

Smallest general intervention. Only where demonstrated missing, preserve a compact handoff containing authoritative resource locations, the current executable candidate’s identity, the live-session identifier, and pointers to validation records. Prefer pointers to authoritative state over another expansive prose summary.

Falsifying experiment. At a deterministic compaction boundary, plant distinguishable canaries in conversation-only information, a file, and the REPL namespace. After each route, require recovery and a small code modification using them. Preserve equivalent initial interpreter state. Reliable, equally cheap recovery in both arms would falsify the proposed state-loss disadvantage on those tested paths.

Finding 2 — The matched-policy claim is stronger than the displayed implementation

Evidence and source fact. The visible prefix of apply_compaction_thinking_only_policy deep-copies the configuration, checks the root alias’s served-model identity, and copies the root model metadata into a second alias. Its docstring says the only generation change is enable_thinking=False, but the displayed body ends before the agent options and return.

The 8,192-token cap, reasoningEffort="none" override, and replacement variants in apply_compaction_policy belong to the other policy. Likewise, small_model and compaction.reserved=256 in build_opencode_config are not evidence that the frozen matched pair applies those settings. The production caller explicitly selects the thinking-only helper for the matched flag.
Sources: qwen38_compaction_routing.py, three configuration functions; workspace caller’s policy branch.

Hypothesis and alternatives. The unshown tail could remove pre-existing options that affect more than thinking. There is also a baseline issue: selecting default skips the policy application; it does not undo any compaction settings already present in the staged base configuration. The benign alternative is a clean base configuration and a tail that changes exactly the intended effective setting.

Smallest general intervention. Obtain a normalized diff of the fully staged, resolved configuration for both arms. Do not modify the frozen artifacts silently. If additional differences appear, a subsequent clean experiment should use identical explicit compaction routes and change only the thinking switch.

Falsifying experiment. Resolve both configurations from the same pristine input and compare effective compaction settings. Showing identical model, limits, prompts, permissions, variants, and sampling behavior apart from the intended switch would falsify the configuration-confound hypothesis.

This would isolate compaction thinking mode, not “removal of wasted reasoning.” Changes in summary content and later solver behavior would be consequences of that treatment, not automatically confounds.

Finding 3 — Configuration intent is not proof of transmitted or effective inference behavior

Evidence and source fact. The caller supplies provider_id='llama.cpp', while the configuration binds aliases to the served ID qwen38-nvfp4. That provider key alone does not establish a different inference engine. The module uses framework-facing options and nested chat_template_kwargs, but the provider adapter and final request transformation are absent. The preparation receipt explicitly leaves forwarded payloads unobserved.
Sources: workspace caller; routing helpers; pair-preparation receipt.

Hypothesis and alternatives. The template kwarg could be dropped, overridden, or combined with inherited options. The default compactor might already resolve to nonthinking behavior. Either would weaken or eliminate the intended contrast. Alternatively, the adapter could forward precisely the intended difference.

The nominal 65,536 context and 32,768 output limits also do not establish the actual compaction trigger or usable prompt budget; native reservation and overflow logic are not supplied.

Smallest general intervention. Record label-free receipts at the final inference boundary: resolved model, effective generation options, template settings, requested output limit, actual prompt length, response usage, and finish reason. Check root-solver requests as well as compactor requests.

Falsifying experiment. Replay one common pre-compaction state through both routes. Verify that the intended switch reaches the server and changes its effective template configuration, while unrelated settings match. A negative-control state that never compacts should not acquire unexplained root-request differences.

After a compaction has occurred, different solver messages are expected; demanding identical descendant transcripts would incorrectly remove the treatment’s effects.

Finding 4 — Fewer compaction tokens can still mean fewer correct outputs per hour

Evidence and source fact. No observed token counts, compaction frequency, recovery actions, or scores are supplied. The matched helper is intended to retain the root model’s limits rather than impose the legacy 8,192-token cap.
Sources: matched helper; frozen mechanism description.

Hypothesis and alternatives. Disabling thinking might reduce compactor decoding work but produce summaries that require more file rereading, repeated analysis, or repair. Longer summaries could increase later prefill costs or alter subsequent compaction frequency. Shorter summaries could instead preserve everything necessary and release shared inference capacity earlier.

Under concurrency 15, isolated compactor latency is insufficient: changed request timing can affect other tasks’ progress.

Smallest general intervention. Add observation, not a new summarization strategy. Measure compactor input/output tokens, summary length, subsequent reread and repair work, repeat compactions, queue delay, and valid-candidate production times.

Falsifying experiment. Use outcome-independent, reproducible pre-compaction states and compare equal-budget continuations. If lower compaction generation consistently produces lower total continuation cost without lost validation evidence or candidate yield, that would falsify the proposed offsetting-cost mechanism on those states. Full-panel evaluation is still needed to capture shared-server effects.

Finding 5 — Preparation matching is strong experimental scaffolding, not runtime evidence

Evidence and source fact. The preparation script is designed to reject command differences beyond paths and the compaction flag, and file differences beyond PLAN.json and SHA256SUMS. It records a prepared—not dispatched or scored—state. Its predecessor chain orders default before matched. A purpose string referring to an earlier “signal” supplies no usable outcome evidence.
Source: prepare_opencode_c15_default_compaction_pair_20260914.py.

Hypothesis and alternatives. Warm filesystem caches, startup variability, incomplete cleanup, environment differences, or server scheduling could affect the measured rate. An identical seed does not keep asynchronous trajectories synchronized after requests diverge. Alternatively, fresh isolated execution and complete accounting may make these effects negligible.

Smallest general intervention. Preserve the prepared comparison, but attach runtime identity and lifecycle receipts: actual image/model identities, effective configuration and seeds, startup milestones, work cutoff, artifact timestamps, and verified release. Treat a subsequent reversed-order pair as a replication, not a change to this frozen pair.

Falsifying experiment. Reverse or randomize arm order in a subsequent otherwise matched execution. If any apparent difference follows run order or startup conditions rather than policy, the policy explanation is weakened. Consistency across ordering would weaken that alternative, without by itself proving generalization beyond this panel.

2. Arcgentica: efficiency and failure modes under the frozen bounds
Finding 6 — The prompts advertise delegation that the configured lifetime quota cannot support

Evidence and source fact. The root itself enters self.agents. With max_num_agents=2, only one additional agent can be admitted. The initial prompt illustrates two simultaneous children, the tool docstring illustrates three, and child instructions permit further delegation. None of those patterns fits the remaining quota.

Reservation occurs through append(None) before the first await, so there is no obvious single-event-loop race allowing both children through this guard. A failed spawn can nevertheless consume a reservation, and len(agent.agents) counts reserved slots, including unsuccessful ones.
Sources: agent.py::call_agent; prompts.py; solve.py::_attempt.

Hypothesis and alternatives. Following the illustrated parallel pattern can produce a quota exception, waste reasoning on unavailable delegation, or leave the first child running after the parent receives an error. A small Python reproduction of this guard plus asyncio.gather showed the second child raising while the first continued. This is not evidence that the pilot actually takes that path.

The model might instead use one child appropriately, and the runtime might expose tool errors in a recoverable way.

Smallest general intervention. For a later treatment, add only a truthful, per-agent notice of remaining child slots. Keep the two-agent limit and all token bounds unchanged. The first frozen pilot should measure the mismatch rather than silently rewrite its prompts.

Falsifying experiment. First use scripted calls to verify admission, failure, and sibling lifetime. In model traces, count excess delegation requests, resulting repair turns, and unconsumed child results. Zero exposure to those paths would falsify the claim that this mismatch materially affects that pilot.

Finding 7 — The limits bound nominal generation, not necessarily wall time, context, or productive work

Evidence and source fact. The wrapper supplies per-invocation 32,768, per-round 16,384, and eight rounds. If Agentica implements these as cumulative generated-token limits including all relevant generation, two agents imply a nominal ceiling of 65,536 generated tokens per task, or 393,216 across six tasks. Two full-size rounds could exhaust an agent’s invocation allowance; eight rounds are not eight guaranteed opportunities.

The runner sets reasoning_effort=None; that is not an explicit enable_thinking=False. The underlying accounting and request adapter are absent. The server allows 12 sequences, but 12 possible agent reservations do not imply 12 simultaneously productive decoding requests.
Sources: agent.py::call_agent; run_pilot.py; run_remote.sh.

Hypothesis and alternatives. Reasoning may consume the budget before code execution or a typed final return. Growing REPL observations may create context pressure despite bounded completion tokens. Parent waits, CPU execution, serialization, or protocol repair may dominate elapsed time. Alternatively, compact typed objects and a compatible REPL protocol may make the bounds sufficient and economical.

Smallest general intervention. Do not increase limits first. Record per-request token accounting and termination causes, separating budget exhaustion, context rejection, parsing failure, tool execution, child wait, and successful final return. Count provider requests once rather than assuming summed agent usage cannot include overlapping accounting.

Falsifying experiment. Run a bounded compatibility smoke test through the actual adapter: typed object access, two-step persistent REPL use, one child return, and a valid FinalSolution. Then inspect pilot traces. Reliable protocol completion, consistent accounting, and low cap/context failure exposure would falsify those specific efficiency concerns—not establish competitive solve quality.

Answer to the efficiency question: the source shows useful affordances for code-centric work, but does not justify predicting that Qwen3.8 will use this interface efficiently under these limits.

Finding 8 — Mandatory connected-component analysis is a representation choice, not a generally established optimization

Evidence and source fact. INITIAL_PROMPT says the model “MUST use scipy.ndimage.label etc.” when identifying objects. It also emphasizes object manipulation and image operations.
Source: prompts.py::INITIAL_PROMPT.

Hypothesis and alternatives. This could impose unnecessary code and reasoning on tasks better expressed through direct indexing, counting, repetition, or another representation. It could also commit the solver prematurely to a poor object decomposition. The alternative is that this scaffolding makes inspection and implementation more reliable on the selected tasks.

Smallest general intervention. If pilot traces demonstrate avoidable representation work, a later single-factor prompt treatment could replace only the mandatory requirement with permission to use the simplest sufficient analysis. Do not combine that with delegation or token-budget changes.

Falsifying experiment. Compare that wording change on an outcome-independent panel, examining both candidate yield and the work preceding the first useful hypothesis. No reduction in unnecessary work, or losses that offset any savings, would falsify the proposed benefit.

Finding 9 — Successful REPL work may not survive the serialized-code boundary

Evidence and source fact. The agent returns FinalSolution; _attempt sends its transform_code string to _eval on training examples and then query inputs. The evaluator implementation is missing. After these evaluations, the shown caller does not send validation failures back to the agent for repair.
Source: solve.py::_attempt.

Hypothesis and alternatives. A function that worked in the live REPL can depend on imports, helper functions, globals, or definitions absent from the returned string. Conversely, _eval may already provide a correct independent reconstruction check, and returned code may be self-contained.

The caller’s willingness to evaluate query inputs despite training failures is not automatically a defect: rejecting every imperfect training fit could discard useful query outputs.

Smallest general intervention. Verify that candidate acceptance uses the exact serialized source in the supported execution environment. Reuse an existing correct _eval contract rather than adding duplicate validation. Preserve source identity with its validation results.

Falsifying experiment. Compare live-REPL predictions with predictions from the exact returned string in a fresh supported environment. Agreement, complete dependencies, and negligible serialization-related failure would falsify this boundary-loss hypothesis.

Finding 10 — Two agents do not supply two official candidates, and final-return-only handling can lose useful work

Evidence and source fact. The pilot fixes num_attempts=1. The root returns one FinalSolution, and _attempt evaluates one transform_code across query inputs. Child results return to the parent, not directly into a shown two-slot submission structure. No intermediate candidate checkpoint is visible.
Sources: run_pilot.py; agent.py::call_agent; solve.py::_attempt.

Hypothesis and alternatives. The run may contain multiple useful hypotheses but expose only one candidate per query. A budget or final-format failure could also lose a previously working candidate. Alternatively, each run may produce only one complete candidate, or an unshown exporter may already retain alternatives.

Smallest general intervention. First inspect whether complete, executable intermediate candidates already exist. Where they do, a later treatment could atomically retain their predictions and select at most two using a frozen, label-free rule, without adding generation. Do not manufacture “candidates” from incomplete code fragments.

Falsifying experiment. Replay genuinely complete saved candidates diagnostically, freeze a training-only selection rule, and then evaluate selected outputs host-side. If alternatives are absent, duplicate the final predictions, or add no correct outputs after their real materialization cost is charged, the retention hypothesis fails. Predictions reconstructed only after the deadline cannot be credited as timely official outputs.

3. Correctness and measurement risks that can invalidate the rate
Finding 11 — _attempt can suppress cancellation and report an interrupted attempt as an ordinary result

Evidence and source fact. _attempt returns from its finally block. A return there overrides an exception propagating through the block, including cancellation. A Python reproduction of the supplied structure returned {"error": None, "results": []} after cancellation instead of propagating cancellation.
Source: solve.py::_attempt, try/except/finally structure.

Hypothesis and alternatives. A future timeout implemented through task cancellation could fail to behave as intended, misclassify an interrupted attempt, or leave related work active. An external process supervisor might still enforce a hard resource deadline, limiting the production impact without repairing the Python contract.

Smallest general intervention. Put the normal return outside finally, explicitly propagate cancellation, and ensure spawned work is cancelled and awaited. Use a separately enforced process-level deadline as the final boundary. Any repaired comparison should apply the same runner contract to both arms and freeze new artifacts.

Falsifying experiment. Inject cancellation during spawn, inference, child wait, and evaluation. Verify cancellation reaches the caller, descendants terminate, no ordinary-success record is emitted, and resources release within the allowed margin. An external supervisor that reliably handles every such case would weaken the hypothesized accounting impact, though the source-level suppression remains real.

Finding 12 — The displayed pilot has no end-to-end deadline, and its “resource release” timestamp precedes release

Evidence and source fact. timeout_s is passed to _eval, not around the complete attempt. Neither run_pilot.py nor the displayed shell imposes an end-to-end wall deadline.

The shell records finished and writes resource_release_unix before copying artifacts and before the EXIT trap removes containers and the network. Cleanup errors are suppressed. On a failure under set -e, the status can remain "building" without a finalized charged interval.
Sources: run_pilot.py; solve.py::_attempt; run_remote.sh.

Hypothesis and alternatives. A hung REPL, request, child, or cleanup operation can consume unbounded or unrecorded time relative to the intended metric. Startup accounting may also differ between cold and cached builds. An outer supervisor could supply the missing cutoff and verified timing, but it is not shown.

Smallest general intervention. Make a host-owned lifecycle supervisor authoritative for the hard deadline, process termination, verified resource release, and final status on both success and failure. Retain runner timing as a diagnostic, not as resource-release evidence.

Falsifying experiment. Inject a stalled request, nonterminating tool, failed build, and delayed cleanup. Every case should produce a terminal accounting record and confirmed release. Measure the difference between the currently recorded finish and actual release; zero or negligible differences would weaken the magnitude concern, but not make the timestamp placement correct.

Finding 13 — The pilot’s “valid output” counter is not output validation, and bookkeeping can lose results

Evidence and source fact. The counter uses:

Python
Run
result.error is None and result.output not in {"", "[]"}

For this predicate alone, None, "{}", and ragged-grid JSON strings are counted; a Python list raises TypeError. Those are predicate tests—not evidence that _eval emits those values. Its output contract is missing.

Also, usage collection and _get_iterations run before the attempt file is written. An exception in either can prevent persistence. The attempt JSON is written non-atomically, unlike progress.json.
Sources: run_pilot.py::run; solve.py::_attempt.

Hypothesis and alternatives. The progress counter could overstate usable predictions or itself abort progress handling. Logging failures or interruption during a write could lose otherwise valid outputs. Alternatively, _eval may guarantee canonical, already-validated strings and bookkeeping may be reliable.

Smallest general intervention. Use the canonical output validator’s result, not an independent nonempty-value heuristic. Persist candidate predictions atomically before optional analytics, and keep telemetry failures distinct from prediction validity.

Falsifying experiment. Exercise malformed, empty, null, ragged, and canonical outputs; compare acceptance with the submission validator. Separately inject logging failures and interrupt writes after predictions exist. If valid artifacts remain recoverable and classifications match the canonical validator, these failure hypotheses are falsified for those paths.

4. What the first pilot should measure

The primary rate should be tied to the actual accepted outputs and actual resource interval:

R
top-2
	​

=
(t
verified release
	​

−t
charged start
	​

)/3600
officially correct outputs from timely, frozen top-2 selections
	​

.

Use the official scorer’s matching and aggregation rather than substituting training accuracy or a count of nonempty outputs. Record deadline validity separately: an overrun must not quietly become a nominal one-hour result, and late predictions must not enter the timely numerator.

The minimal useful evidence is:

Measurement	Why it matters
Charged start, readiness, work cutoff, verified release	Separates startup, solving, and cleanup without omitting overhead.
Per-task first and last valid candidate timestamps	Reveals useful work lost before final return or cutoff.
Selected candidate count and distinctness per query	Distinguishes two agents from two usable submission slots.
Inference usage and finish reasons	Separates useful execution from budget, context, and protocol failures.
Compactions, rereads, and code-repair work	Tests whether generation savings survive downstream recovery costs.
Agent reservations, successful spawns, completed calls, consumed results	Prevents len(agents) from masquerading as productive agent use.
Tool wall time, child waits, and abandoned work	Explains time not captured by model tokens per second.
Canonical validation and host-only exact scoring	Connects interface behavior to the requested endpoint.

The shown label boundary is appropriate at the call interface: Problem receives training outputs and query inputs, and query _eval calls receive None rather than query truth. Preserve that boundary through artifact inspection, candidate selection, and every follow-up experiment. The query_labels_deployed=False declaration should be checked against accessible artifacts, not used as its own proof.

5. Smallest clean next experiments
Compaction

First establish the route contract without a performance run: inspect the missing helper tail, compare fully resolved configurations, and verify the effective inference payload on a common compaction state. Include a small file/REPL/conversation recovery test.

If the contrast is genuinely only compaction thinking mode, the already-frozen pair is the appropriate minimal full-system test of that policy under its stated panel, concurrency, and clock. Do not add a ledger, change output caps, alter prompts, or change compaction thresholds simultaneously.

If the effective settings differ more broadly, construct a new route-identical pair toggling only enable_thinking. A later reversed-order replication addresses execution-order alternatives. No performance conclusion follows from the preparation source alone.

Arcgentica

Use the unchanged pilot first as a bounded compatibility and failure-exposure test, with authoritative external timing and cancellation handling. Six tasks can reveal a protocol or quota defect; they cannot support a broad efficiency claim against the differently configured public30 compaction pair.

The smallest subsequent treatment should follow an actually exposed failure:

If quota errors consume work, test only a truthful remaining-child-budget notice.

If complete alternative candidates exist but are discarded, test only label-free retention/export of up to two candidates, without extra generation.

These are alternatives, not a combined intervention. If neither failure is exposed, this packet provides no basis for selecting either optimization.

The decision-relevant distinction is between work performed, valid predictions materialized before cutoff, and correct top-2 outputs per verified startup-through-cleanup hour. The supplied source reveals several ways those quantities can diverge; it supplies no result that ranks the two mechanisms.
