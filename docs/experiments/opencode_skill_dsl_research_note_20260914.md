# ARC DSL and concept-guided search: relevance to the current harness

2026-09-14 source review while the native-continuation public30 pair runs.
These are research candidates, not active changes to that frozen pair.

Michael Hodel's [ARC DSL](https://github.com/michaelhodel/arc-dsl) supplies
generic grid/object primitives in `dsl.py`, but its `solvers.py` contains
task-specific programs for the ARC training tasks. Only the generic,
content-pinned primitive library is eligible for our label-safe solver. The
example program in its README illustrates useful composition, but it is a
known-task solution, not an example to retrieve by task ID at inference.

[Andrews' `arc-dsl-llm` study](https://arxiv.org/abs/2411.11206) argues that
renaming and explaining DSL operations makes existing solutions easier for an
LLM to interpret, and releases abstractions derived from *known* solutions.
Its paper explicitly says it did not make a serious competition entry. Its
demonstrations of commentary/tactics are therefore not evidence that adding
the library improves our ARC-2 official score or solves/hour. The reusable
interface idea is plausible; task-indexed solutions or their derived tactics
must stay out of held-out prompts unless a task-disjoint training provenance
audit permits them.

The [ConceptSearch AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/view/34259)
reports up to 30% fewer program-search iterations with concept-based scoring
than Hamming distance in its setting. This is *iterations to a correct program*,
not charged GH200 hours or ARC-2 top-2 output gain. Its
[official implementation](https://github.com/kksinghal/concept-search)
introduces an additional search/scoring loop, so it is lower priority while
our measured bottleneck is long model trajectories and limited task admission.
We should not add an extra CNN/LLM scorer without first measuring the cheap
training-only verifier signal it would displace.

Our existing exposed [generic DSL usage audit](opencode_generic_dsl_live_use_20260914.json)
found **zero actual DSL use among 11 returned task groups**. That does not
prove the primitives lack value, but it falsifies “library availability alone
improved this run.” A smaller next gate, after the current pair seals, is an
unchanged-model sandbox check on a preselected development batch: expose a
short, pinned, LLM-legible primitive index with on-demand API detail; record
actual calls/imports, compilation/training verification, added prompt tokens,
and elapsed cost. Keep query labels and any task-specific DSL solver out of
the model workspace. Only a credible usage and cost signal should earn a
full paired public30 comparison.

The first [compact primitive index](../../src/modules/arc_dsl_primitive_index.md)
is now drafted (1,391 bytes; SHA-256
`4550598bd1427de924081421b786ef30a57db7c5c891bec448f53ba5b18ee74b`).
It names grid/object operations and the tuple/list bridge without including
task-indexed programs. Local direct execution against the pinned generic
`dsl.py` verified the stated rotation, mirrors, crop, replacement, color
selection, object extraction, normalization, shift and clipping behavior.
This is **not** an inference result: no model has seen this index yet, and
the prior zero-use run remains the only DSL-use observation. The exact
`Qwen3.8-27B-NVFP4` tokenizer on the GH200 counted 367 standalone tokens for
the index versus 405 for the existing on-demand quickstart. Inline exposure
would add roughly that amount to the initial task prompt and possibly to
later context; exact incremental chat-template tokens remain unmeasured.
The existing guide costs model tokens only if opened. Prompt-token cost and
actual model discovery/import on preselected tasks remain the next local
gate before freezing a GH200 comparison. The count did not run generation.

An undispatched [index pilot preparation](opencode_dsl_index_pilot_preparation_20260914.json)
now copies the pinned generic-DSL bundle and changes only its optional prompt
hint from 265 characters to the 1,391-character index. The generated solver
argv still differs only by run-ID paths; the only code-file difference is the
evaluator's hint assignment, and its sole injection site remains after the
normal solver prompt. Manifest and bundle validation passed. This is a staged
candidate, not a run or evidence of DSL use. Before any full public30
comparison, use an outcome-independent, preselected small development batch
to check exact forwarded prompt exposure, tool reads/imports, training
verification, and startup-through-cleanup cost. A zero-use pilot would need
task-content and censoring review before concluding the interface is useless.
