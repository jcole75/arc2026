# Repair output-budget comparison on the GH200 (2026-09-07)

This was a matched diagnostic of the same 14 previously failed training attempts. Each task received one `repair_think4k` request with a 4,096-token reasoning allowance and an 8,192-token total completion ceiling, and one `repair_think4k12k` request with the same reasoning allowance and a 12,288-token total completion ceiling. Prompts, seeds, base NVFP4 model, vLLM runtime, verifier, and cohort were held constant.

## Receipt

- Bundle: `eval_out/opencode_failure_replay_budget_compare14_20260907`
- Remote run: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_failure_replay_budget_compare14_20260907`
- Archive: `/media/jcole75/8T/arc2026-runs/opencode_failure_replay_budget_compare14_20260907`
- Records: `run/results/records.json`, SHA256 `58d515e7f23ef5ba65cfd9743733de095c4cc880daad02ca350077da5f61abe8`
- Receipt: `ARCHIVE_RECEIPT.json` reports `COMPLETED`; 28/28 jobs completed, 14 per arm, `interrupted=false`, `late_jobs=0`.
- Startup was 93.44 seconds using the vLLM compile cache from the completed retry2 run. This is warm-cache evidence, not a cold-start benchmark.

The model prompts contained the 14 query inputs by design. The test rows contained only `input`; no query output or label was deployed. The runner reported `query_inputs_executed=false` and `query_outputs_available=false` for all 28 records and passed `test_inputs=[]` to the host verifier.

## Results

| Arm | Training recoveries | Malformed final responses | Prompt tokens | Completion tokens | Total tokens | Mean job seconds |
|---|---:|---:|---:|---:|---:|---:|
| `repair_think4k` (`max_tokens=8192`) | 0/14 | 4/14 (28.6%) | 67,677 | 83,365 | 151,042 | 101.84 |
| `repair_think4k12k` (`max_tokens=12288`) | 0/14 | 7/14 (50.0%) | 67,677 | 123,015 | 190,692 | 127.71 |

The larger ceiling consumed 39,650 additional tokens overall: completion tokens rose 47.6% and total tokens rose 26.3%. Mean per-job elapsed time rose 25.4%; this is descriptive shared-server timing, not an isolated throughput comparison. The 12,288-token arm reached `finish_reason=length` on 7 tasks, while the 8,192-token arm reached it on 4. The remaining jobs returned complete programs that failed the known training verifier. Neither allowance recovered a training-perfect program on this deliberately failed cohort.

## Raw paired-response audit

The five tasks that were parseable at 8,192 but malformed at 12,288 were `b5ca7ac4`, `8b7bacbf`, `269e22fb`, `2c181942`, and `a395ee82`. For each task, the two `repair.prompt.txt` files have the same byte hash, and both contain the same instruction to return one complete `transform` function in a code fence. This rules out a between-arm prompt difference; it does not validate the shared prompt or template.

| Task | 8,192 response | 12,288 response | Interpretation |
|---|---|---|---|
| `b5ca7ac4` | `stop`, 5,098 completion tokens; extracted 4,121-character function; training-semantic failure | `length`, 12,288 tokens; no `def transform` in final content; ended while recounting examples | Continued analysis consumed the added allowance |
| `8b7bacbf` | `stop`, 4,577 tokens; extracted 1,419-character function; training-semantic failure | `length`, 12,288 tokens; no function; ended mid-indexing | Continued analysis, not parser loss |
| `269e22fb` | `stop`, 4,688 tokens; extracted 2,004-character function; training-semantic failure | `length`, 12,288 tokens; no function; ended in rule speculation | Continued analysis, not parser loss |
| `2c181942` | `stop`, 5,065 tokens; extracted 2,579-character function; training-semantic failure | `length`, 12,288 tokens; no function; ended while reconstructing examples | Continued analysis, not parser loss |
| `a395ee82` | `stop`, 5,575 tokens; extracted 5,241-character function; training-semantic failure | `length`, 12,288 tokens; no function; ended mid-pattern analysis | Continued analysis, not parser loss |

The raw stage files are under `run/results/{repair_think4k,repair_think4k12k}/<task>/repair.json`. The 8K responses contain complete extractable code and reach the training verifier; the 12K responses have `finish_reason=length`, no complete final function, and no discarded valid code. The extra allowance was associated with different stopping behavior in this sample rather than rescuing a hidden candidate.

The paired outputs diverged immediately, rather than one being a simple continuation of the other: `b5ca7ac4` begins with `def transform` at 8K but with “We need answer user's request” at 12K; `8b7bacbf` begins with a code fence at 8K but “We need solve final” at 12K; `269e22fb` begins with a code fence at 8K but starts mid-grid transcription at 12K. Both requests used the same seed policy, but this was one interleaved, batched sample per task at temperature 1.0. Batch admission/order and ordinary sampling variation are not independently controlled here, so the comparison does not establish that changing `max_tokens` alone caused every response-quality difference.

## Protocol validation and interpretation

Before launch, a real frozen v50 capture proxy and `/usr/bin/bwrap` CPU smoke ran both arms from empty capture and results roots. It completed 2/2 training checks, captured two requests, and confirmed `max_tokens=8192` versus `12288`; no query inputs were executed.

The runner now accepts explicit `--arms` choices and adds `repair_think4k12k`; the historical default arm set remains unchanged. The focused suite passes 9 tests, Python lint passes, and the bundle and runtime SHA manifests verified before launch.

This single-seed control does not support promoting the larger-budget policy. It failed to recover any additional program while increasing token cost and malformed responses on this cohort. It also cannot establish public-evaluation accuracy because the cohort was selected from prior training failures and only training labels were used.

The smallest next diagnostic is a code-only salvage on the four malformed 8K records (`5961cc34`, `a25697e4`, `8b9c3697`, `a47bf94d`). Send one extra no-thinking request per task with the original task, verifier feedback, and prior response, explicitly requiring only one complete code-fenced function and a 4,096-token ceiling. Execute only the training verifier, record incremental tokens and seconds, and compare recovered executable-program count per added token against the 12K arm. This targets the observed delivery failure without paying a larger reasoning allowance on every task; it must remain separate from public-evaluation scoring.
