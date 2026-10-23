# fnx_acc — ARC accuracy of a Flash-Next serving stack on 4x L4 (arc2-jobs box)

The 30-output panel behind the "0/30" result (fnxacc-001, 20-Oct) and the precision bisection (fnxacc-002..005, 21-Oct).
It is **not** Jack's holdout30: it is the **30 smallest eval120 outputs** by serialized prompt size, i.e. the first 30
`(task, test_index)` pairs the direct client takes in its smallest-first order — `targets30.json` lists them (no
overlap with `data/arc2_holdout30_task_ids.json`). Every arm serves the same prepped model and runs the same client
(`scripts/direct_arm.py`: ARC Prize prompt, xhigh, one attempt, 65,536-token cap, chain-tests, `--resume`), then
scores `submission.json` against `arc-agi-2_evaluation_solutions.json`.

Reference on these 30 outputs (GH200, one xhigh attempt, 64k cap, same client): Flash-Next prune25 (SGLang NVFP4)
16/30 solved with 28 stop / 2 length; seed 2: 16/30, 30 stop; unpruned Flash-Next NVFP4 (vLLM) 18/30; 27B NVFP4 17/30.

Results so far (keep-384, Jack's prune25 mask `masks/keep384_jack.json`, DP2xTP2+EP4, BF16 indexer):

| arm | dense | KV | Mamba state | lanes | finished (stop/length) | answered | solved | tok/s |
|---|---|---|---|---|---|---|---|---|
| fnxacc-001 stock | INT4 (requant_dense --clip) | INT4 | bf16 | 30 | 30 (3/27) | 1 | 0 | 538 |
| fnxacc-003 ssm32_bf16kv | INT4 | bf16 | fp32 | 16 | 12 (2/10) | 1 | 0 | thrashing |
| fnxacc-004 pruned_bf16dense_bf16kv | BF16 | bf16 | fp32 | 10 | 17 (14/3) | 13 | 8 | 192 |
| fnxacc-004 pruned_bf16dense | BF16 | INT4 | bf16 | 10 | 14 (8/6) | 8 | 4 | 224 |
| fnxacc-015 int8dense_bf16kv_hum (1x RTX PRO 6000, TP1) | INT8 | bf16 | fp32 | 16 | 30 (21/9) | 21 | **17** | 478 (RTX) |
| fnxacc-017 int8dense_int4kv_hum (RTX, TP1) | INT8 | INT4 | bf16 | 24 | 28 (16/12) | 16 | 10 | (RTX) |
| Son k340 DP2 int8 (10-21, 34 lanes) | INT8 | INT4 | bf16 | 34 | 29 (17/12) | 17 | 12 | 448 |
| fnxacc-014 int8dense_bf16kv (RTX, Marlin) | INT8 | bf16 | fp32 | 16 | 30 (resumed; 25/13 over re-runs) | 25 | 18 | (RTX) |
| fnxacc-019 int8dense_bf16kv_hum + thinking budget 61440 (RTX) | INT8 | bf16 | fp32 | 16 | 30 (24/6) | 22 | 12 | 517 (RTX) |
| fnxacc-021 int8dense_bf16kv (4x L4, TP4+EP4, 4096 batched; 3rd attempt after 2 preemptions) | INT8 | bf16 | fp32 | 12 | 24 of 30 in the 75-min window (21/3) | 21 | **16** | **267 (L4)**; 14 KV preemptions |
| fnxacc-024 int8dense_bf16kv (same config, replicate; GCS seed job) | INT8 | bf16 | fp32 | 12 | 20 of 30 in the window (16/4) | 16 | **9** | 287 (L4); 15 KV preemptions. On the 20 shared outputs: 14 vs 9, 7 disagreements in both directions → the 30-panel's replicate spread is ±4-5 solves |
| fnxacc-023 int8dense_bf16kv_hum (4x L4, TP4+EP4, **2048 batched**; resumed once after a preemption) | INT8 | bf16 | fp32 | 12 offered, 2-3 resident | 13 of 30 in the window (10/3) | 10 | 5 | **115 (L4)**; 33 KV preemptions: humming's workspace leaves too little KV for the lanes |
| fnxacc-025 int8dense_bf16kv (third Marlin replicate, europe-west1; HF path) | INT8 | bf16 | fp32 | 12 | 23 of 30 in the window (17/6) | 17 | **11** | 281 (L4); 21 KV preemptions. Three replicates: 16/24, 9/20, 11/23 = 36/67 (54%) at 267-287 tok/s |
| fnxacc-027 int8dense_bf16kv_hum (4x L4, TP4+EP4, **1024 batched**, GCS cache boot) | INT8 | bf16 | fp32 | 10 | 19 of 30 in the window (12/7) | 12 | **9** | **240 (L4)**; 17 KV preemptions; all 10 lanes resident. Per lane = Marlin (24 vs ~23 tok/s/lane): the L4 is lane-bound, humming buys nothing |
| fnxacc-026 int8dense_bf16kv (Marlin, **10 lanes**, 4096 batched; 3rd attempt, europe-west4) | INT8 | bf16 | fp32 | 10 | 22 of 30 in the window (16/6) | 16 | **10** | **270 (L4)**; only 2 KV preemptions. Same throughput as 12 lanes (267-287) with no thrash: lanes 10-12 are equivalent; ~280 tok/s is the Marlin ceiling here |
| fnxacc-030 int8dense_fp8kv (1x RTX PRO 6000, TP1, seed 20261022; FP8-KV accuracy replicate; 4 Spot preemptions, resumed) | INT8 | **fp8_e4m3** | fp32 | 16 | 30 of 30 (23/7) | 23 | **16** | 607 (RTX); 0 KV preemptions. Second FP8-KV reading = 16/30, same as fnxacc-028 on the L4s |
| fnxacc-029 int8dense_fp8kv (4x L4 TP4+EP4, **20 lanes**, seed 20261022; third attempt after 2 Spot preemptions; cache boot) | INT8 | **fp8_e4m3** | fp32 | 20 | **30 of 30 in 67 min** (23/7) | 23 | **18** | 276 (2nd half, panel drained); 2 KV preemptions. Third FP8-KV reading: 16, 16, 18 of 30 |
| fnxacc-028 int8dense_fp8kv (Marlin, **FP8 QSA main KV**, **20 lanes**, 4096 batched; GCS cache boot; Spot-preempted at 71 min with 28/30 done, resumed and completed) | INT8 | **fp8_e4m3** | fp32 | 20 | **30 of 30** (first 28 in 71 min; final 25 stop / 14 length over 39 records incl. resume re-runs) | 24 | **16** | overall 327 tok/s, **best 10-min 552**, 1.28M tokens (vs 1.08M for bf16 12 lanes in 75 min); KV 781k tokens (7.9x at 98k) vs 462k bf16. Accuracy inside the bf16 replicate band (vs 021 on 24 shared: 11 vs 16; vs 024 on 20 shared: 10 vs 9) |

Reading: the INT4 dense requant breaks ARC reasoning (coherent traces that never converge: ~90% cap-outs); BF16 dense
restores GH200-level solves. The remaining arms find the fastest precision that keeps it.

**Son's keep-340 run of the same panel** (21 Oct; job `../fnx_acc_k340/`, same client flags, his DP2×TP2 config with
the uneven keep-340 mask `masks/cap/keep340_tau.json`):

| arm | dense | KV | Mamba state | lanes | finished (stop/length) | answered | solved | tok/s |
|---|---|---|---|---|---|---|---|---|
| fnx_acc_k340 int8 (keep-340, DP2) | INT8 (requant_dense --bits 8 --clip) | INT4 | bf16 | 30 | 30 (18/12) | 17 | **12** | 448 over the run, 532 while all 30 ran |
| fnx_acc_k340 int8-fp8kv-ssm32 (keep-340, DP2, 22 Oct) | INT8 | FP8 (e4m3) | fp32 | 16 | 30 (21/9) | 21 | **14** | 306 over the run |
| int8 + continue-capped pass (12 cap-outs resumed to 100k, 22 Oct) | INT8 | INT4 | bf16 | 16 | 12 resumed (8/4) | 8 | **+3 → 15** | 249,502 extra tokens |

Per-output tables and reading: [flash_next_int8_dense_k340_20261021.md](../../../docs/experiments/flash_next_int8_dense_k340_20261021.md),
[l4_27b_vs_flashnext_continue_capped_20261022.md](../../../docs/experiments/l4_27b_vs_flashnext_continue_capped_20261022.md).

**The 27B on the same panel and client (4×L4, 22 Oct):** NVFP4, MTP-2, a 32-lane server with the host tier and
retention 1600, 30 lanes. It solved **15/30** (24 stop / 6 length) at 515 tok/s with all 30 lanes running, about 12.2
solves per M tokens vs 7.9 for keep-340 INT8. The continue-capped pass on its 6 cap-outs gave +1 (**16/30**) for 88,941
extra tokens.

## Run it

```
python flashnext_vllm/jobs/fnx_acc/make_job.py            # assembles _job/ from the repo (fnx_dp2 bundle + client + panel)
python tools/arc2jobs/boxjobs.py submit-box --client-key fnxacc-NNN --dir flashnext_vllm/jobs/fnx_acc/_job --entry run.sh \
  --hours 6 --network --env BUDGET_SECONDS=21000 --env FNX_ACC_LANES=12 --env FNX_ACC_WINDOW=4500 \
  --env FNX_ACC_ARMS=int8dense_int4kv,int8dense_bf16kv --env FNX_DP2_INDEXER=bf16 --env FNX_DP2_MASK=keep384_jack.json
```

Arms (`fnx_acc.py` ARMS): `stock` (INT4 dense, INT4 KV), `ssm32`, `ssm32_bf16kv`, `bf16kv`, `pruned_bf16dense`,
`pruned_bf16dense_bf16kv`, `int8dense_int4kv`, `int8dense_bf16kv`. Window per arm = `FNX_ACC_WINDOW` seconds; with
bf16 KV keep lanes ≤ 10 (16 lanes thrashed: 10 running / 6 waiting / KV 198%). Outputs: `/kaggle/working/acc/<arm>/
{score.json, summary.json, server.log, metrics.jsonl, direct/records.jsonl, direct/submission.json, direct/traces/}`.
Scoring is in `score()`; `events.jsonl` carries `progress` every 10 min and `score` per arm.
| fnxacc-035 int8dense_fp8kv_mtp2 (4x L4 TP4+EP4, FP8 KV, **vLLM qwen4_exp_mtp, 2 draft tokens**, 16 lanes; resumed once) | INT8 | fp8_e4m3 | fp32 | 16 | 14 of 30 (11/3) | 10 | 7 | **149 (L4)**; 42 KV preemptions. MTP is a net loss on L4 in vLLM: the bf16 draft experts and draft KV eat the memory that sets resident lanes |
