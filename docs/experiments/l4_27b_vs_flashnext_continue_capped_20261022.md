# 27B vs Flash-Next on 4×L4, and the continue-capped pass (22 Oct 2026)

**On L4 the 27B beats our Flash-Next stacks, and resuming capped outputs adds solves to both.** Every run below used
the same 30 outputs (`flashnext_vllm/jobs/fnx_acc/targets30.json`) and the same client: `scripts/direct_arm.py`,
xhigh, one attempt, 65,536-token cap, chain-tests, context 81,920, seed 20261021, no second guess.

## Results

| Stack (4×L4, one box each) | Solved | Capped | Answered | Tokens | Solved per M tokens | tok/s, 30 lanes running | Slowest output |
|---|---|---|---|---|---|---|---|
| **27B** (NVFP4, MTP-2, 32-lane server, host tier, retention 1600) | **15/30** | 6 | 24 | 1.23M | **12.2** | 515 | 42 min |
| Flash-Next keep-340 DP2×TP2, INT8 dense + INT4 KV | 12/30 | 12 | 17 | 1.52M | 7.9 | 532 | 57 min |
| Flash-Next keep-340 DP2×TP2, INT8 dense + FP8 KV + fp32 state (16 lanes) | 14/30 | 9 | 21 | 1.43M | 9.8 | (306 over the run) | 48 min |

**With the continue-capped pass** (resume each capped output up to 100k generated tokens in total):

| Stack | Resumed | Answered | Newly solved | Extra tokens | Final | Box |
|---|---|---|---|---|---|---|
| **27B** | 6 | 5 | 1 (28a6681f, +3,986 tokens) | 88,941 | **16/30** | `arc2v-cc-27b-t30-1022` |
| Flash-Next INT8 + INT4 KV | 12 | 8 | 3 (3dc255db, dd6b8c4b, eee78d87) | 249,502 | **15/30** | `arc2fnx-cc-int8-t30-1022` |

**Reading:**
- **Decode speed is a tie: 515 vs 532 tok/s with 30 lanes running.** The 27B's MTP-2 drafting keeps it level on
  these short-prompt puzzles. The difference is what the tokens buy. Flash-Next spends more of them on outputs that
  hit the cap: 52% of its tokens went to capped outputs, against 32% for the 27B. Your own estimate ("FN at 0.76× the
  27B's speed, roughly even on solves/hour") points the same way.
- **The two stacks solve different puzzles:** 8 both, 7 only the 27B, 4 only Flash-Next. Your replicate spread on
  this panel is ±4-5 solves, so these are single draws. Even so, 12.2 vs 7.9-9.8 solves per M tokens is a large gap.
- **The continue-capped pass is the cheapest lever we found tonight.**
  - On Flash-Next it bought 3 solves for 250k tokens (12 per M), better than the first pass's 8 per M. On the 27B it
    bought 1 for 89k (11 per M), about the first pass's 12 per M. The rest of the resumes answered wrong or ran out
    again (Flash-Next: 5 wrong, 4 to 100k; 27B: 4 wrong, 1 to 100k). Those outputs had no answer before, so nothing
    was lost.
  - Several capped outputs were close to finishing: 28a6681f needed 3,986 more tokens, dd6b8c4b 2,576, eee78d87 5,091.
  - It differs from budget forcing, which lost 10/50 vs 24/50 on 10-05: it never cuts reasoning short. It only gives
    capped outputs room after every puzzle has had its first try.
  - 3dc255db had never been solved by any past Flash-Next run (0/5).
- **Our view:** keep the 27B as the Kaggle model. Add the continue-capped pass as a second phase in the notebook:
  once every task has had its 64k try, resume the capped ones with the time that is left.

## Per output

| Output | 27B | 27B + resume | FN INT8 | FN INT8 + resume | FN INT8 + FP8 KV |
|---|---|---|---|---|---|
| 7b5033c1:0 | wrong | wrong | wrong | wrong | wrong |
| 31f7f899:0 | **solved** | **solved** | capped | wrong after resume | **solved** |
| 28a6681f:0 | capped | **solved** (+3,986) | capped | capped after resume | capped |
| e8686506:0 | **solved** | **solved** | **solved** | **solved** | **solved** |
| dd6b8c4b:0 | **solved** | **solved** | capped | **solved** (+2576) | capped |
| d35bdbdc:0 | wrong | wrong | capped | wrong after resume | wrong |
| 97d7923e:0 | capped | wrong after resume | capped | wrong after resume | capped |
| 20270e3b:0 | **solved** | **solved** | capped | wrong after resume | **solved** |
| 3dc255db:0 | wrong | wrong | capped | **solved** (+6137) | **solved** |
| 4c3d4a41:0 | wrong | wrong | **solved** | **solved** | wrong |
| b0039139:0 | **solved** | **solved** | **solved** | **solved** | wrong |
| 136b0064:0 | **solved** | **solved** | **solved** | **solved** | **solved** |
| f931b4a8:0 | **solved** | **solved** | **solved** | **solved** | **solved** |
| bf45cf4b:0 | **solved** | **solved** | **solved** | **solved** | **solved** |
| 2b83f449:0 | capped | wrong after resume | wrong | wrong | capped |
| dbff022c:0 | wrong | wrong | **solved** | **solved** | wrong |
| 16de56c4:0 | **solved** | **solved** | no answer | no answer | **solved** |
| 78332cb0:0 | wrong | wrong | wrong | wrong | wrong |
| eee78d87:0 | **solved** | **solved** | capped | **solved** (+5091) | capped |
| 291dc1e1:0 | **solved** | **solved** | **solved** | **solved** | capped |
| 7666fa5d:0 | capped | capped after resume | capped | capped after resume | **solved** |
| 1818057f:0 | **solved** | **solved** | wrong | wrong | **solved** |
| 5545f144:0 | capped | wrong after resume | capped | capped after resume | capped |
| faa9f03d:0 | wrong | wrong | capped | wrong after resume | capped |
| 247ef758:0 | **solved** | **solved** | wrong | wrong | **solved** |
| 6e453dd6:0 | wrong | wrong | **solved** | **solved** | **solved** |
| 1ae2feb7:0 | **solved** | **solved** | **solved** | **solved** | **solved** |
| 8f3a5a89:0 | wrong | wrong | **solved** | **solved** | **solved** |
| b9e38dc0:0 | capped | wrong after resume | capped | capped after resume | capped |
| 7491f3cf:0 | **solved** | **solved** | **solved** | **solved** | wrong |

## The continue-capped pass

`flashnext_vllm/jobs/fnx_acc_k340/continue_capped.py`, stdlib only, sits next to `direct_arm.py` and uses its
`parse_grid`. For every first-attempt output whose last record is `finish: length` with no grid, it:
1. renders the request's own chat prompt with the server's template (`POST /tokenize` with the trace's `messages`,
   `add_generation_prompt`, `reasoning_effort`);
2. appends the reasoning the output already produced (adding `<think>` if the template doesn't open it);
3. continues on `/v1/completions` with `max_tokens = min(total - first_pass_tokens, max_model_len - prompt -
   reasoning)` and `skip_special_tokens: false`;
4. parses the answer after `</think>`.

It writes `<out>/records.jsonl` and `<out>/traces/`. With `--merge`, it also writes `<out>/submission.json`: the run's
submission with each resumed answer in that output's first empty slot (`[[0]]`). First-pass answers are never
replaced; on the 27B run the merged submission scores 16 vs 15 pass@2.

```
python continue_capped.py --run <direct_arm --out dir> --out <dir> --base-url http://127.0.0.1:8042 --model qwen38 \
  --max-model-len 262144 --total-tokens 100000 --concurrency 16 --merge
```

**Needs:** `--save-traces` on the first pass (the traces hold the prompt messages and the reasoning).

**In a notebook:**
- Run it against the same server, after the first pass's queue is empty.
- Prefix caching (with `--prefix-cache-retention-interval` on the hybrid 27B) keeps the resume from re-reading the
  history. Both tests above ran on a fresh server, so they re-prefilled once, and the notebook should be cheaper.
- With NVARC in the slots, merge a resumed answer where the 27B's first answer would have gone (your slot priority),
  not into "first empty slot".

## Reproduce

- **Flash-Next:** `jobs/fnx_acc_k340/fnx_cc.py` serves an `fnx_acc` arm at 131k context and resumes a finished run.
  ```
  python flashnext_vllm/jobs/fnx_acc_k340/make_cc_bundle.py <run>/acc_int8/client
  python tools/arc2jobs/boxjobs.py submit-box --client-key fnx-cc-NNN --dir flashnext_vllm/jobs/fnx_acc_k340/_bundle \
    --entry run_cc.sh --network --hours 2 --env FNX_CC_ARM=int8 --env FNX_CC_MAX_LEN=131072 --env FNX_CC_TOTAL=100000
  python flashnext_vllm/jobs/fnx_acc_k340/score_cc.py <download>/cc_int8/records.jsonl <run>/acc_int8/client
  ```
  `fnx_acc.py` arms now take modifiers: `int8-fp8kv-ssm32`, `int8-bf16kv-ssm32`, `int8-hum`.
- **27B:** the head-to-head and its resume ran on our `eval27` box job (`MODE=acc30`, then `MODE=cc`) with the
  `l4_full_n32_ret` arm. That job isn't in this repo; `continue_capped.py` is the piece you need.
- **Boxes:** `arc2v-acc30-27b-n32ret-1022`, `arc2v-cc-27b-t30-1022`, `arc2fnx-acc-t30-k340-int8-1021`,
  `arc2fnx-acc-t30-k340-fp8hum-1021`, `arc2fnx-cc-int8-t30-1022`.
- **The Humming arm** in our box OOMed in the profile pass at a 4096-token chunk per engine. Your 1024 / 10-lane run
  closed Humming on L4 anyway.
