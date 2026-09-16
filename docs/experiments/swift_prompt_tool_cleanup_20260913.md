# ARC prompt and tool cleanup — 2026-09-13

The new `arc_v1` profile replaces OpenCode's generic SWE system prompt with a short ARC contract. It also removes unused tool schemas, supplies the actual workspace interface, fixes silent REPL misuse, and recovers repeated observations with reasoning enabled. These are implemented changes; a score or wall-time improvement still needs the matched model run.

## Evidence behind the changes

The archived Swift control is `qwen38_swift_gh200_opencode_n30_c16_hour_20260913_v1`. It used the frozen public-evaluation disjoint30 diagnostic panel: 30 tasks, 43 query outputs, concurrency 16, rolling admission, and a one-hour clock including model startup. The comparison to the earlier NVFP4/vLLM run is a deployment comparison, not an isolated prompt comparison.

| Finding | Evidence | Implication |
|---|---|---|
| Repeated setup across tasks | 94 of 221 completed Swift tool calls were directory discovery, fixed harness-source reads, or stub reads; 79 occurred in the first two steps. | Tell the model the interface directly and remove irrelevant repository-exploration instructions. |
| Generic prompt and tools | The old first request advertised nine tools and carried 9,886 system characters. | Override `agent.build.prompt`; remove task delegation, todo, skill, glob, and grep schemas from the solver. |
| Nonthinking rescue can loop indefinitely | An earlier NVFP4 run had 208 identical grid-print inputs on one task and 134 identical directory listings on another. Feedback was present in subsequent requests. | Detect repeated results rather than relying on the model to notice them; restore reasoning in the same session. |
| REPL misuse returned empty success | Positional Python arguments were ignored; the client read empty stdin and returned a successful empty cell. | Reject positional code and empty stdin with an actionable error before starting a server. |
| Swift decode dominates elapsed time | Five responses each generated 32,000 tokens and took approximately 45–50 minutes. Together they accounted for 160,000 of 471,797 completion tokens in responses with usage. | Prompt cleanup alone cannot make GGUF serving match NVFP4/vLLM throughput. |

The 42.5% setup-call fraction is **not** a 42.5% wall-time savings estimate. Actual tool execution totaled only about 10 seconds across the Swift calls. Inference and waiting dominated. The token total is a lower bound because 41 captured requests lacked final usage. Summed concurrent request durations also must not be treated as elapsed job time.

The repeated-input audit found 1,491 duplicate tool inputs beyond the first in the NVFP4 run. Some repeated commands can be useful after state changes. The runtime guard therefore requires repeated **input and observable output**, with an unchanged saved solver; it does not classify every repeated input as waste.

## Implemented behavior

- Replace the generic SWE prompt with the ARC transformation contract and known workspace/data interfaces. The prompt stays in the system message across subsequent model calls.
- Advertise four existing tools: `bash`, `read`, `write`, and `edit`. Existing sandbox restrictions remain in force. Optional native REPL or commit tools remain available when explicitly configured.
- Supply the working directory, solver path, training-pair shapes, dictionary schema, REPL command, and verifier command directly. Do not preload every training grid: the previous full-grid preload experiment showed no reliable improvement.
- Remove empty training headings and blank requested test-output fields from the task message. Query grids remain prompt-only, and query labels remain absent from the deployed inputs.
- Provide `show_pair(i)` and `show_grid(grid)` in the persistent REPL for compact display without repeatedly writing formatting code.
- Reject ignored positional REPL arguments and empty cells explicitly.
- Detect six identical completed observations within a window of twelve, ignoring duplicate event delivery. Solver changes reset the window; changed output is a different observation; native mutation tools reset it.
- On the first detected loop, stop the owned agent stage and resume the same session with reasoning enabled and a short interface reminder. If that continuation loops again, retain the candidate and record `repeated_observation` as the runtime outcome. Do not label the task inherently unsolvable.
- Keep context, output, reasoning-effort, concurrency, training verification, and overall run-budget settings unchanged. The original frozen runs are untouched.

The profile is selected with `--arc-efficiency-profile arc_v1`. `legacy` remains available for historical controls. Resume manifests distinguish the two profiles. The new code is in `src/modules/opencode_arc_efficiency.py`, with hooks in the evaluator and sandbox runner.

## Measured prompt overhead

Measured with the Qwen3.8 tokenizer and actual OpenCode requests, including the GH200's ARM OpenCode 1.18.23 tool schemas:

| Component | Legacy | ARC profile |
|---|---:|---:|
| System text tokens | 2,147 | 436 |
| JSON tool-schema tokens | 4,761 | 2,493 |
| Combined | 6,908 | 2,929 |

This is a **57.6% reduction in these two prompt components**. It excludes task-specific grids and chat-template formatting and does not predict a corresponding reduction in total runtime.

## Validation

- Targeted regression suite: **217 passed, 1 skipped**. Covers the runner, evaluator, RLM integration, persistent REPL, and new profile/recovery behavior.
- Real local OpenCode 1.18.21 plus Bubblewrap and a synthetic HTTP endpoint: the SWE prompt was absent, exactly four tools were advertised, training data was inspected, and a solver was written and training-verified.
- The same normal smoke passed using the deployed ARM OpenCode **1.18.23 on the GH200**.
- A deliberate repeating-tool smoke passed locally and on the GH200: the guard interrupted the loop, the same session resumed with `enable_thinking=true` visible in HTTP requests, training verification succeeded, and the original configuration was restored afterward.
- These smoke tests used no GPU model calls and provide implementation evidence, not model accuracy evidence.

## Matched follow-up

`qwen38_swift_clean_gh200_opencode_n30_c16_hour_20260913_v1` is the frozen follow-up. It uses the same Swift checkpoint, llama.cpp binary, 30-task/43-output panel, seed, concurrency 16, 65,536-token context, 32,768-token output allowance, xhigh reasoning, and one-hour startup-inclusive clock as the Swift control. Only prompt/tool/interface/recovery behavior changes. It started on the GH200 at approximately 15:33 CDT after the matched base control finished. Live HTTP captures confirm the ARC system prompt, exactly four tool schemas, and unchanged request output limits. The first completed request used 3,624 prompt tokens; this single-request observation is not a score or runtime conclusion.

The dashboard exposes this as **Swift Qwen3.8-27B · ARC prompt cleanup**, with the current run table selected automatically and task details retained. Host scoring uses the fixed 43-output denominator; unfinished outputs do not disappear from the score.

The audit archive is `/media/jcole75/8T/arc2026-runs/qwen38_swift_tool_prompt_audit_20260913/`. The prepared follow-up and dispatch receipt are under `/media/jcole75/8T/arc2026-runs/qwen38_swift_clean_gh200_opencode_n30_c16_hour_20260913_v1_prepared/`. Full model HTTP captures remain on the GH200 with each run.

If the cleanup preserves accuracy and reduces time to usable saved programs, apply it to the faster NVFP4/vLLM configuration next. The serving gap remains a separate issue: the earlier vLLM configuration also used two-token MTP, whereas these GGUF controls did not use speculation.
