# Flash-Next INT8 dense on 4×L4: 12/30 on the fnx_acc panel at 448 tok/s (21 Oct 2026)

**INT8 dense layers bring back most of what INT4 dense destroyed.** We ran the keep-340 DP2×TP2 stack with only one
change: dense, QSA and HC-up at INT8 instead of INT4. On Jack's `fnx_acc` panel it solved **12 of 30**. The same stack
with INT4 dense solved 0 of 30.

## Results

Panel and client are the same as Jack's `fnx_acc` job:
- `flashnext_vllm/jobs/fnx_acc/targets30.json`
- `scripts/direct_arm.py`: xhigh, one attempt, 65,536-token cap, `--chain-tests`, seed 20261021, context 81,920.

| Stack | Solved | Stop / length | Answered | tok/s |
|---|---|---|---|---|
| **keep-340 uneven, DP2, INT8 dense + INT4 KV, bf16 state (this run)** | **12/30** | 18 / 12 | 17 | **448** over the run; **532** while all 30 lanes ran |
| keep-384, INT4 dense + INT4 KV (fnxacc-001) | 0/30 | 3 / 27 | 1 | 538 |
| keep-384, BF16 dense + INT4 KV (fnxacc-004, 75-min window) | 4 of 14 finished | 8 / 6 | 8 | 224 |
| keep-384, BF16 dense + bf16 KV + fp32 state (fnxacc-004) | 8 of 17 finished | 14 / 3 | 13 | 192 |
| GH200 Flash-Next prune25 (SGLang NVFP4) | 16/30 | 28 / 2 | | |
| GH200 unpruned Flash-Next NVFP4 (vLLM) | 18/30 | | | |
| GH200 27B NVFP4 | 17/30 | | | |

**Speed and lanes:**
- **KV pool:** 2,247,706 tokens (1,123,853 per engine). INT4 dense on the same BF16 indexer had 2,545,276, so the pool
  is 11.7% smaller: about 30 lanes fit at the 64k cap instead of 34.
- **Decode:** 532.3 tok/s with all 30 lanes running (minutes 1-17). Over the whole run it averaged 448.4 tok/s as
  requests finished: 456 at 26 lanes, 383 at 19. No preemptions, and all 30 outputs were done in 57 minutes.
- **Not measured yet:** the 59k-depth lanes benchmark for INT8 (INT4 dense: 536.2 tok/s at 34 lanes). The 532 above
  ran at shallower depth, so don't compare it with that number directly. On TP4 we earlier measured INT8 dense at
  -13.6% speed and -2 lanes.

## Reading

- **INT4 dense was the break, and the short-replay KL didn't warn us enough.** Top-20 KL is 0.126 for INT4 dense and
  0.0056 for INT8 dense, but those replays are 192 tokens. Over a 65k-token reasoning chain, INT4's error keeps the
  reasoning from converging: 27 of 30 outputs hit the cap. INT8 cuts the cap-outs to 12 and solves 12.
- **INT8 is still below GH200** (16-18 solved, at most 2 cap-outs). Of our 12 cap-outs, 8 are outputs that past
  Flash-Next runs have solved:
  - 20270e3b:0 (12/13), eee78d87:0 (5/5), 7666fa5d:0 (5/5);
  - 31f7f899:0 (2/5), 28a6681f:0 (3/5), dd6b8c4b:0 (4/13), 97d7923e:0 (2/5), 5545f144:0 (1/13).
- **Suspects for the gap**, which the fnxacc-005 arms (INT8 dense with INT4 KV and with bf16 KV) can separate:
  - INT4 KV;
  - the bf16 Mamba state;
  - keep-340 vs keep-384;
  - noise: with n = 30, one standard deviation is about 2.7 outputs.
- **Gate every precision change on an ARC panel like this one,** not on short-replay KL.

## Per output

"Flash-Next past runs" is solved / runs across every kept Flash-Next run
(`docs/experiments/unsolved_puzzles_20261019.md`).

| Output | Result | Finish | Completion tokens | Wrong cells | Flash-Next past runs |
|---|---|---|---|---|---|
| 7b5033c1:0 | wrong answer | stop | 37,150 | 6 | 0/5 |
| 31f7f899:0 | no answer | length | 65,536 | - | 2/5 |
| 28a6681f:0 | no answer | length | 65,536 | - | 3/5 |
| e8686506:0 | **solved** | stop | 30,043 | - | 5/5 |
| dd6b8c4b:0 | no answer | length | 65,536 | - | 4/13 |
| d35bdbdc:0 | no answer | length | 65,536 | - | 0/5 |
| 97d7923e:0 | no answer | length | 65,536 | - | 2/5 |
| 20270e3b:0 | no answer | length | 65,536 | - | 12/13 |
| 3dc255db:0 | no answer | length | 65,536 | - | 0/5 |
| 4c3d4a41:0 | **solved** | stop | 37,867 | - | 5/13 |
| b0039139:0 | **solved** | stop | 54,879 | - | 10/13 |
| 136b0064:0 | **solved** | stop | 18,376 | - | 5/5 |
| f931b4a8:0 | **solved** | stop | 29,386 | - | 11/13 |
| bf45cf4b:0 | **solved** | stop | 15,282 | - | 5/5 |
| 2b83f449:0 | wrong answer | stop | 62,393 | other shape | 0/5 |
| dbff022c:0 | **solved** | stop | 55,848 | - | 1/5 |
| 16de56c4:0 | no answer | stop | 47,647 | - | 10/13 |
| 78332cb0:0 | wrong answer | stop | 59,829 | other shape | 0/5 |
| eee78d87:0 | no answer | length | 65,536 | - | 5/5 |
| 291dc1e1:0 | **solved** | stop | 56,113 | - | 3/5 |
| 7666fa5d:0 | no answer | length | 65,536 | - | 5/5 |
| 1818057f:0 | wrong answer | stop | 35,368 | 5 | 5/5 |
| 5545f144:0 | no answer | length | 65,536 | - | 1/13 |
| faa9f03d:0 | no answer | length | 65,536 | - | 0/5 |
| 247ef758:0 | wrong answer | stop | 47,134 | 20 | 3/5 |
| 6e453dd6:0 | **solved** | stop | 40,627 | - | 4/5 |
| 1ae2feb7:0 | **solved** | stop | 17,706 | - | 5/5 |
| 8f3a5a89:0 | **solved** | stop | 42,693 | - | 12/12 |
| b9e38dc0:0 | no answer | length | 65,536 | - | 0/12 |
| 7491f3cf:0 | **solved** | stop | 41,690 | - | 10/12 |

## Rerun

```
python flashnext_vllm/jobs/fnx_acc_k340/make_bundle.py
python tools/arc2jobs/boxjobs.py submit-box --client-key fnxacc-k340-int8-NNN --dir flashnext_vllm/jobs/fnx_acc_k340/_bundle \
  --entry run.sh --network --hours 4.25 --env FNX_ACC_ARMS=int8 --env FNX_ACC_PANEL=targets30 \
  --env FNX_ACC_MINUTES=120 --env BUDGET_SECONDS=14700
python tools/arc2jobs/boxjobs.py download fnxacc-k340-int8-NNN ./out/k340-int8
python flashnext_vllm/jobs/fnx_acc_k340/score_acc.py ./out/k340-int8
```

- **Arms and panels:** `FNX_ACC_ARMS=int4` runs the INT4-dense stack and `int4,int8` runs both on one box.
  `FNX_ACC_PANEL=holdout30` runs every output of `data/arc2_holdout30_task_ids.json`.
- **Outputs:** traces are in `acc_<arm>/client/traces/*.json.gz` and the server log in `acc_<arm>/server.log`.
  `score_acc.py` writes `traces.json`: one row per output plus its trace.
- **Server:**
  - `fnx_dp2.cfg("dp2_dp")`: TP2 × DP2, EP4, INT4 KV, util 0.96, 4096-token chunk per engine, max-model-len 98,304.
  - env: `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` and `ARC2_FNX_PER_LAYER_EXPERTS=1`.
  - Indexer: BF16 (`FNX_DP2_INDEXER=bf16`).
  - Lanes: 34 (17 per engine).
- **Box:** `arc2fnx-acc-t30-k340-int8-1021` on arc2-jobs. The requant took 33 s, the server was ready in 720 s, and
  the client ran 3,444 s.
