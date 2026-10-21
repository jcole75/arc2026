# ARC 2 workbench local 3090 development screen

October 20, 2026. **The bounded-turn loop ran on the local RTX 3090 and produced
one exact query solve on two official-training development tasks.** The paired
long-call comparison was incomplete, and this run does not establish improved
held-out accuracy or solves per GPU-hour.

The implemented system now has persistent task state, batched grid/program
actions, saved hypotheses, training-only execution receipts, isolated Python,
exact chat-template token accounting, per-turn and total generation limits,
resume/rollback, and host-only query scoring after generation stops.

## Setup and protocol

- Local RTX 3090, 24 GB, driver 580.178.04, existing 280 W limit unchanged.
- Existing Qwen3.8-27B UD-Q4_K_XL GGUF and local llama.cpp-qwen38 binary;
  one stream, 32,768 context, q8_0 K/V, flash attention, MTP-2, xhigh thinking,
  temperature 0.6, seed 20261020. No model download or training.
- GPU capacity was free before admission. The run held the existing local
  `nvarc3090-sweep.lock`; unrelated CPU model builds and services were preserved.
- The server had a 2,400-second outer lifetime. It was explicitly stopped after
  the final canary; the post-stop check showed no compute processes and about
  974 MiB of desktop GPU memory. Sampled inference temperatures reached 68 C.
- All demonstrations were supplied from the first turn. Query inputs were
  prompt-only. Generated Python received training inputs in a read-only
  Bubblewrap namespace, with no repository/home, expected outputs, query inputs,
  or network. Candidate outputs were compared on the host.
- Development IDs were selected before scoring by sorting official-training
  IDs on `sha256("arc2-turn-dev-v0:" + task_id)` and taking the first two:
  `0a1d4ef5`, `0f63c0b9`. No evaluation tasks or scored-trace retrieval were used.
- One shared deterministic transformation per task. The predeclared host
  selector stopped at the first active full training pass. Queries were
  executed only for frozen, training-passing candidates. No-candidate results
  count as abstentions. Interrupted conditions are unscored.
- The owned model server was stopped and every candidate selection was frozen
  before `arc-agi-2_training_solutions.json` was opened. Query outcomes never
  returned to the model.

## Results

Times below are per-case wall times on a warm server, including failed replies,
prompt work, and verification. They exclude cold model loading. Tokens include
reasoning and actions, and include failed requests with returned usage.

| Condition | Task | Turns completed | Generated tokens | Seconds | Training exact | Query result |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Single 16K call, plain JSON | `0a1d4ef5` | 1 | 13,154 | 336.36 | 2/3 | No passing candidate |
| Up to four 4K turns, plain JSON | `0a1d4ef5` | 4 | 15,556 | 362.09 | 0/3 | No passing candidate |
| Up to four 4K turns, plain JSON | `0f63c0b9` | 3 | 11,085 | 272.39 | 4/4 | **1/1 exact, 100% query cells** |
| Single 16K control | `0f63c0b9` | 0 | Unknown interrupted usage | — | Unavailable | Unscored |
| Generic JSON-mode follow-up, 4K turns | `0a1d4ef5` | 2 before interruption | 7,458 returned usage | — | 0/3 | Unscored |
| Typed-root schema, 8K turns, 12K total | `0a1d4ef5` | 2 | 12,288 | 273.00 | 0/3 | No passing candidate |

The original 4K arm completed both development tasks and solved one query. Its
successful task needed two malformed-reply retries before the first valid
program; this is **not evidence of successful semantic program repair across
training counterexamples**. The current positive result establishes executable
candidate delivery within short turns. CPU tests separately verify persistence
and semantic revision mechanics.

The original screen was stopped for repeated delivery failures. At the actual
stop, the second short-turn case had already passed all training pairs and its
long-call control was in flight. That control and the generic-JSON follow-up
retain their full interrupted token reservations. Their unknown usage is not
reported as zero or treated as a completed quality comparison.

The synthetic live fixture passed 2/2 demonstrations in one 4K-capped turn:
1,885 generated tokens, 44.76 seconds. Qwen saved an evidence-linked hypothesis,
batched crop and recolor operations, and verified them. This is mechanism
evidence, separate from official-task results.

## Findings and implemented fixes

1. **Hard caps and exact input accounting work.** The initial live canary
   counted 72 input tokens locally and at the server; 42 generated tokens
   matched the independent server timing count. Completed requests stayed
   within their configured generation ceilings. Native reasoning caps reserve
   action space without replaying the old reasoning stream.
2. **Unconstrained action serialization is unreliable under short budgets.**
   The original 4K arm delivered only 2 accepted batches out of 7 replies.
   Four replies had JSON syntax errors and one exhausted its generation cap.
   No partial batch was executed, and failures consumed the task budget.
3. **Generic JSON mode was ineffective in this local runtime.** An empty
   `json_object` schema is ignored by the chat implementation. The follow-up
   reproduced the same malformed replies. Local source checks in
   `llama.cpp-qwen38/common/chat.cpp` corroborated the nonempty-schema gate.
4. **Constraining only action names is insufficient.** A nonempty typed schema
   forced valid JSON even against a prompt requesting plain text. On a real
   task, it still allowed invalid action arguments; the subsequent reply hit
   its token limit. This did not improve the task result.
5. **The final schema defines each action's arguments.** Unknown fields are
   excluded, Python and grid pipelines have separate shapes, and bounded
   ledger fields are explicit. A final live canary requested an invalid
   `scope` argument and received exactly `{"actions":[{"op":"verify"}]}`.
   This schema is now the smoke runner default. **The final schema has not
   yet been rerun on a real ARC task.** `--plain-actions` retains the ablation.

The host still validates every action, Python syntax, evidence index, selected
branch, and training result. JSON grammar does not establish the semantic
correctness of a transformation.

## Assessment

Advance the implementation to another small development screen using the final
action schema. Keep 8K and 16K turn ceilings as the next candidates and reserve
enough space for code. Require early, valid executable commits and record
truncation separately from rule failures. Freeze the action interface before
attempting the larger paired study in the design.

Do not promote this solver into the competition entry from this run. The
evidence is one local official-training query solve, a failed first-task pair,
an interrupted control, and several interface diagnostics. Flash-Next, native
L4 throughput/residency, task-disjoint confirmation, and production score/hour
are unmeasured.

## Artifacts and validation

Source and exact model/server requests, responses, source snapshots, journals,
token reservations, selected programs, and scoring receipts are retained under:

`/media/jcole75/8T/arc2026-runs/arc2_workbench_3090_20261020T153249Z`

- `RESULT.json`: terminal host scoring, completion status, token usage, and
  explicit unscored interrupted conditions.
- `ALL_GENERATION_FROZEN.json`: saved before opening query solutions.
- `MODEL_SERVER_STOPPED.json`: owned-server cleanup receipt.
- `CANARY.json`, `TYPED_JSON_CANARY.json`, `FULL_ACTION_SCHEMA_CANARY.json`:
  live accounting and output-constraint evidence.
- Per-condition `runtime_snapshot/`, `journal.json`, `HTTP_RECEIPTS.json`, and
  `FROZEN_SELECTION.json` where generation completed.

Validation: **27 focused tests passed**, Ruff passed, and whitespace checks
passed. Tests include actual Bubblewrap execution, host-file isolation, input
immutability, per-input namespace reset, malformed-source feedback, crash
reservations, atomic batches, prompt-only queries, and matched template/output
constraints. No competition submission or remote GPU run was made.
