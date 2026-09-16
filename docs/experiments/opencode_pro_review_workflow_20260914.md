# GPT-6 Pro review workflow

Effective September 14, 2026, at the user's request. GPT-6 Pro on the ChatGPT website replaces Luna subagents for substantive trace review, results analysis and experiment recommendations. The primary agent owns evidence validation, implementation and dispatch. Preserve active and queued runs.

## Submit a bounded review

1. Confirm ChatGPT's displayed model/effort is `6 Pro` (or an explicit equivalent GPT-6 Pro label), and save that observed label. Do not silently use a different model, an API substitute or a Luna worker. If unavailable, leave review pending while independent authorized work continues.
2. Assemble one evidence packet for the decision: goal and constraints; all matched results including negative seeds; immutable run/panel/config identities; actual prompts/tools; relevant implementation; and complete unique traces in declared ranges. Distinguish included raw content from reports and inventories. Do not upload credentials, unrelated user data or query-answer files. Retrospective score tables may be included with development exposure explicitly labeled; those must never become solver feedback or task-indexed tactics.
3. Use the ChatGPT website to submit the packet and a specific review question. Ask for findings anchored to source/range, competing explanations, cost/benefit, counterexamples, and at most two next experiments. Ask the reviewer to challenge the primary agent's interpretation. A program-level review is not a substitute for full trace review.
4. Save submitted text/files and their hashes, displayed model label, conversation URL, submission/completion times, response, included/omitted ranges, and reported token/cost data if available. Unknown cost is recorded as unknown, not zero. One coherent review per comparison or trace batch; follow up only to resolve material uncertainty.
5. Check every actionable recommendation against the original evidence and current harness. Mark each accepted, rejected or pending with a reason. A recommendation does not authorize a deployment or establish an empirical improvement. Add a frozen experiment with falsifiers before dispatch, and update the finding-to-decision ledger when results seal.

## Coverage and productive use

Automatic scripts inventory every available task/stage/request, including incomplete tails and helper calls, deduplicate exact content and preserve hashes. Semantic coverage is separate: identify precisely which unique content Pro actually received and reviewed. The review-based replacement goal supersedes the exhaustive semantic backlog. Keep every run structurally accounted for and preserve unread content with explicit coverage status; prioritize decision-relevant complete trajectories and matched counterexamples. Do not block independent GPU successors on unread routine traces. Never turn a file census into a claim of full semantic review.

Review finding template: evidence; observed frequency and denominator; mechanism vs inference; avoidable cost or unknown; general intervention; possible loss of useful behavior; falsifying experiment; primary decision; measured result; replication/confirmation. Track reviewer/primary elapsed time, duplicate findings and corrections, requests/packet size, and review tokens/cost when available. Productivity means better decisions and tested interventions, including avoiding invalid conclusions; report volume is not an outcome.

Keep sealed SQLite DB/WAL/SHM evidence immutable. Query disposable copies and preserve the source hashes. Do not run bulk remote archive transfers during timed experiments.

## First review

- Conversation: https://chatgpt.com/c/6aa7fd57-3bcc-8329-aaa5-28d7396d42ef
- Observed website selection: **6 Pro**.
- Packet: `pro_reviews/20260914_program_audit/program_review_packet.md` (73,962 bytes); source hashes in `packet_manifest.json`.
- Scope: independent program/goal review using selected audit reports, paired results and final-verifier source; **not** every raw trace.
- Requested output: audit productivity, goal changes, review protocol, at most two falsifiable next experiments, and critique of the primary agent.
- Status: first review completed; website reported **Worked for 11m**. Full visible response and primary reconciliation are saved in the packet directory. The separate downloadable attachment was not retrieved.
- Validated follow-through: a completed reasoning boundary was confirmed before cutoff; confirmation must have replacement tasks; cleanup occupancy requires distinct accounting. No solver gain is claimed.

## Review assignment refinement after the first Pro response

Use a fresh source-first review conversation for bounded raw batches, withholding previous audit narratives initially; follow with adjudication/results in the same review. Start with a small named batch (normally up to six run-task cases, including outcome-independent controls), and expand only when missing content could change the decision. The user subsequently requested a replacement goal based on the review: exhaustive semantic reading is no longer mandatory. A bounded pass still cannot justify a full-run semantic-completion claim. Track active operator time separately from Pro waiting time. Do not blindly adopt a reviewer's proposed token/job/cleanup caps or long replication schedule; verify feasibility and freeze the actual experiment first. See `pro_reviews/20260914_program_audit/primary_reconciliation.md`.
