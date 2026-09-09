# Local 9B helper delivery diagnostic — 2026-09-08

The corrected six-call test completed through the actual persistent REPL, Landlock loopback bridge, and host relay. On the local RTX3090, Qwen3.5-9B Q4_K_M delivered one of three final answers with a 90-second helper limit and two of three without that time limit. The remaining uncapped call exhausted 8,192 output tokens while still reasoning. This is delivery evidence, not an ARC solve score or a GH200/L4 speed comparison.

| Wave | Task | Final answer | Finish | Helper seconds | Output tokens |
|---|---|---:|---|---:|---:|
| wall90 | 18286ef8 | no | wall_deadline | 90.0 | unavailable |
| wall90 | 332efdb3 | yes | stop | 88.9 | 5199 |
| wall90 | d4c90558 | no | wall_deadline | 90.0 | unavailable |
| uncapped | 18286ef8 | no | length | 122.3 | 8192 |
| uncapped | 332efdb3 | yes | stop | 67.5 | 3928 |
| uncapped | d4c90558 | yes | stop | 107.6 | 6795 |

The waves took 95.3 and 127.6 seconds respectively, including REPL setup and cleanup. Concurrency was three calls; the server had four slots. Each task used three public-training pairs. Query inputs and labels were excluded. Reasoning was enabled in both waves. Outputs are sampled and the waves ran sequentially with prompt caching, so differences in completion time or answer content cannot be attributed solely to the wall limit. The recorded seed is not treated as evidence of request-level determinism until its propagation is verified.

The first attempt shared a relay budget file across task workers and is invalid. Its artifacts remain at the archive root; only `corrected/RESULT.json` and its six journals support this comparison. Root independently verified all six journal hashes and that all six child REPL PIDs had exited. The owned model service was stopped after completion; no CUDA compute applications remained.

Next: repeat these three training-only prompts without a helper wall deadline and with an explicit 32,768-token allowance. Retain the 8,192-token default for existing configurations; do not modify active or queued frozen references. Compare delivery and token cost before considering a public-evaluation mixed-helper arm. More reasoning room can repair truncation, but may reduce throughput; neither delivery nor training fit proves improved official points/hour.

Evidence: `/media/jcole75/8T/arc2026-runs/opencode_local9b_helper_delivery_20260908/corrected/RESULT.json`, task-local `rlm_calls.jsonl`, and `eval_out/opencode_local9b_helper_delivery_20260908/VERIFIED_RESULT.json`.
