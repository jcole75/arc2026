# Flash-Next serving precision vs ARC accuracy: the 30-output panel bisection (2026-10-20/21)

**Result:** on Son's stock-vLLM Flash-Next stack (keep-384, Jack's prune25 mask, W4A16 AutoRound experts) the
**INT4 requant of the dense layers** (GDN / QSA / hyper-connection up, `requant_dense.py --clip`) breaks ARC reasoning
(0/30 solved, 27/30 at the 65k cap), and **INT4 KV** costs ~6–7 of 30 solves on top. The configuration that keeps
GH200-level accuracy is **INT8 dense + bf16 KV + float32 Mamba state + Humming MoE kernels**: 30/30 finished,
21 stop / 9 length, **17 solved** (GH200 references on the same 30 outputs: 16–18). It is the C26 v2 serving config.

## Panel
`flashnext_vllm/jobs/fnx_acc/targets30.json`: the 30 smallest eval120 `(task, test_index)` outputs by prompt size,
i.e. the first 30 the direct client takes in smallest-first order (no overlap with holdout30). Client:
`scripts/direct_arm.py` — ARC Prize prompt, xhigh, one attempt, 65,536-token cap, chain-tests, `--resume`,
`--save-traces`; score = `submission.json` vs the public solutions. Reference on these 30 (GH200, one xhigh attempt,
64k cap): prune25 NVFP4 on SGLang 16 (28 stop / 2 length), seed 2 16 (30 stop), unpruned Flash-Next NVFP4 on vLLM 18,
27B NVFP4 17.

## Arms (all keep-384 `masks/keep384_jack.json`, BF16 indexer cache unless noted)
| job | box | dense | KV | state | MoE | lanes | finished (stop/len) | answered | solved | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| fnxacc-001 | L4x4 DP2xTP2 | INT4 | INT4 | bf16 | marlin | 30 | 30 (3/27) | 1 | **0** | 538 |
| fnxacc-003 ssm32_bf16kv | L4x4 | INT4 | bf16 | fp32 | marlin | 16 | 12 (2/10)† | 1 | 0 | thrash |
| fnxacc-004 pruned_bf16dense_bf16kv | L4x4 | BF16 | bf16 | fp32 | marlin | 10 | 17 (14/3)† | 13 | 8 | 192 |
| fnxacc-004 pruned_bf16dense | L4x4 | BF16 | INT4 | bf16 | marlin | 10 | 14 (8/6)† | 8 | 4 | 224 |
| Son k340 (his job) | L4x4 DP2 | INT8 | INT4 | bf16 | marlin | 34 | 29 (17/12) | 17 | 12 | 448 |
| fnxacc-014 int8dense_bf16kv | 1x RTX PRO 6000 TP1 | INT8 | bf16 | fp32 | marlin | 16 | 30 (resumed once; 25 stop / 13 length over re-runs) | 25 | **18** | (RTX) |
| **fnxacc-015 int8dense_bf16kv_hum** | 1x RTX PRO 6000 TP1 | INT8 | bf16 | fp32 | **humming** | 16 | 30 (21/9) | 21 | **17** | 478 (RTX) |
| fnxacc-017 int8dense_int4kv_hum | 1x RTX PRO 6000 TP1 | INT8 | INT4 | bf16 | humming | 24 | 30 (17/13) | 17 | 11 | 599 (RTX) |
| fnxacc-016 bf16dense_bf16kv_hum | 1x RTX PRO 6000 TP1 | BF16 | bf16 | fp32 | humming | 16 | (preempted twice; 10 (10/0) → 7 at 20 min) | | | |

† 75-min windows at 10–16 lanes on L4 do not finish all 30 requests; counts are lower bounds. ‡ preempted at 29/30.
RTX tok/s are single-GPU Blackwell numbers, not L4 predictions.

## Reading
- The traces of the broken stacks are coherent but never converge: the model loses the ability to retrieve the
  training examples from 50k+ tokens back, fabricates them, "re-reads the chat" (one trace drifts into
  `<analysis>/<final>` tags while doing so). It is precision loss on the recurrent/attention path, not a prompt or
  parser problem (template byte-identical to the official one; ~1% parse failures on healthy stacks).
- Son's quality gate (top-20 KL on 192-token teacher-forced replays at ≤20k context) could not see this; his own
  number for the INT4 dense requant (KL 0.126 vs BF16, 15x the prune's) was the tell. **Rule: a serving change
  passes this panel before it touches an entry** (~1 h on an RTX box).
- Humming MoE kernels (vLLM ≥ 0.29, `--moe-backend humming`) cost nothing on accuracy (17 vs 18 with Marlin, within noise) and were
  ~2x Marlin on SGLang (fnxw3-004: 384 vs 177 tok/s); the L4 number for this exact config is still to be measured.

## Platform notes (arc2-jobs)
- RTX PRO 6000 (`--machine rtx6000x1`, $1.20/h, Spot): the vLLM 0.30 venv needs `humming-kernels[cu13]` for Humming's
  NVRTC JIT (`libnvrtc-builtins.so.13.0` missing) and `VLLM_USE_FLASHINFER_SAMPLER=0` (flashinfer 0.6.18 rejects
  sm120: "requires sm75 or higher"). Both are in `fnx_acc.py` (`FNX_ACC_TP=1`) and in the C26 runtime/venv.
- Spot reclaims hit every job (up to 7 per L4 job on 10-21 night; 5 RTX boxes in one afternoon). Jobs resume from
  `/kaggle/working` (client `--resume`); keep arms ≤ 75 min and one arm per box.

## Reproduce
```
python flashnext_vllm/jobs/fnx_acc/make_job.py
python tools/arc2jobs/boxjobs.py submit-box --machine rtx6000x1 --client-key fnxacc-NNN \
  --dir flashnext_vllm/jobs/fnx_acc/_job --entry run.sh --hours 3 --network \
  --env BUDGET_SECONDS=10200 --env FNX_ACC_TP=1 --env FNX_ACC_LANES=16 --env FNX_ACC_WINDOW=4500 \
  --env FNX_ACC_ARMS=int8dense_bf16kv_hum --env FNX_DP2_INDEXER=bf16 --env FNX_DP2_MASK=keep384_jack.json
```
Outputs: `/kaggle/working/acc/<arm>/{score.json, server.log, direct/records.jsonl, direct/traces/}`.

## Next
C26 v2: INT8 overlay + Humming/bf16-KV compile caches (box job fnxov-002), venv v2 with humming-kernels[cu13]
(Kaggle CPU notebook `arc2fnx-venv-vllm030` v2), builder `--llm flashnext-vllm --fnx-kv-cache auto
--fnx-moe-backend humming --fnx-dense-bits INT8`, L4 lane count for bf16 KV at TP4 (~10), canary, entry.

## L4 speed at the accurate config (10-21 evening, arc2-jobs 4x L4 boxes, TP4+EP4, 12 lanes, 65k cap, 30-output panel)
| arm | batched tokens | reached in 75 min | answered | solved | gen tok/s (2nd half) | note |
|---|---|---|---|---|---|---|
| fnxacc-021 Marlin, INT8 dense, bf16 KV, fp32 state | 4096 | 24 (21 stop / 3 length) | 21 | **16** | **267** | 14 vLLM KV preemptions (recomputes) at 12 lanes with 5.77 GiB KV/rank; two Spot preemptions before this attempt |
| fnxacc-023 Humming, same | 2048 | 13 (10 stop / 3 length; resumed once) | 10 | 5 | **115** | fits, but only 2–3 sequences resident at a time (33 KV preemptions): the workspace that fits at 2048 still eats the KV budget. Not viable on L4 TP4 with bf16 KV. Server log: weights 13.68 GiB/rank, **KV 1.61 GiB (125k tokens, 1.27× concurrency at 98k)** vs Marlin's 5.77 GiB (462k, 4.7×) at 4096 batched: humming's workspace at 2048 still costs ~4.2 GB/rank |
| fnxacc-025 Marlin, same (third replicate, Belgium box) | 4096 | 23 (17 stop / 6 length) | 17 | **11** | **281** | 21 KV preemptions. Three Marlin replicates: 16/24, 9/20, 11/23 → 36 of 67 reached (54%), 267–287 tok/s |
| fnxacc-027 Humming, same, **10 lanes** | 1024 | 19 (12 stop / 7 length) | 12 | **9** | **240** | 17 KV preemptions; all 10 lanes resident. Per lane equal to Marlin (24 vs ~23 tok/s per lane): with bf16 KV on 24 GB L4s the limit is resident lanes, not the expert kernel |
| fnxacc-026 Marlin, same, **10 lanes** | 4096 | 22 (16 stop / 6 length) | 16 | **10** | **270** | only 2 KV preemptions, same throughput as 12 lanes: the recomputes were not costing speed; 10–12 lanes equivalent |
| fnxacc-028 Marlin, **FP8 main KV (QSA plugin)**, **20 lanes** | 4096 | **30 of 30** (28 in 71 min; Spot-preempted, resumed, finished) | 24 | **16** | 327 overall, **552 best 10 min** | KV pool 781k tokens (1.69× bf16); all 20 lanes resident for the first 40 min, then the panel drained (28/30 done) so the late rate is work-limited, not KV-limited. Accuracy within the bf16 replicate band (11 vs 16 and 10 vs 9 on shared outputs); 8/28 cap-outs vs 3–6 of 20–24 |
| fnxacc-030 FP8 main KV replicate, 1× RTX PRO 6000 TP1, 16 lanes, seed 20261022 | 4096 | 30 of 30 (23 stop / 7 length) | 23 | **16** | 607 (RTX) | second FP8-KV reading = 16/30 = the GH200 reference; FP8 main KV is accuracy-clean |
| fnxacc-029 FP8 main KV replicate, 4× L4 TP4+EP4, 20 lanes, seed 20261022 | 4096 | **30 of 30 in 67 min** (23 stop / 7 length) | 23 | **18** | 276 (2nd half, drained) | 2 KV preemptions; third FP8-KV reading (16, 16, 18) = GH200 reference |
| fnxacc-024 Marlin, same (replicate; GCS seed job) | 4096 | 20 (16 stop / 4 length) | 16 | **9** | **287** | 15 KV preemptions; on the 20 outputs both runs reached: control 14 vs replicate 9, 7 disagreements (6 one way, 1 the other), similar token counts (median 42k vs 46k) |

Reading so far: accuracy on the Kaggle machines matches the GH200/RTX references (16 solved of 24 reached; 17–18/30 at
full completion), so the serving config is right. Speed is the open question: 267 tok/s is 0.72× the 27B's ~370 tok/s
on the same machines; with Flash-Next's ~1.2× solves per token the break-even is ~310 tok/s, so Marlin at 12 lanes is
~13% short on solves per hour. Humming at 2048 batched tokens (fnxacc-023) decides it.

**Replicate spread (added after fnxacc-024):** two runs of the identical Marlin config on different boxes solved 16/24 and
9/20; on the 20 shared outputs 14 vs 9 with disagreements in both directions and no token or finish-reason pattern.
The 30-output panel therefore resolves only differences of about five solves or more. Findings that survive: INT4
dense is broken (0/30), INT4 KV costs solves (11 vs 17–18), the INT8 + bf16 KV + fp32 state config is at GH200 level
(9–18 of reached, pooled 36/67 = 54% on the three L4 runs vs 16–18/30 GH200). Findings that do not: Marlin vs Humming
accuracy (17 vs 18 is a tie), and any single-run comparison of ±3 solves. Speed numbers are consistent across
replicates (267 vs 287 tok/s).

**Serving verdict for Kaggle (10-21 night):** Marlin, INT8 dense, bf16 KV, float32 state, 12 lanes, 4096 batched tokens:
~280 tok/s, 54–57% of reached outputs solved. Humming is closed on the L4s: it OOMs at 4096 batched tokens, is
KV-starved at 2048 (115 tok/s), and at 1024 with 10 lanes matches Marlin per lane (240 tok/s total) — the box is
lane-bound by KV memory, so a faster expert kernel cannot show. Remaining speed levers for Flash-Next on Kaggle are
memory ones: fewer lanes did not help (10 lanes = 270 tok/s, fnxacc-026), a harder prune (keep-320 frees expert memory for KV,
−3/40 dev40), or INT4 KV (closed: −6 solves).

**FP8 main KV (10-22 morning, fnxacc-028):** the one memory lever that was untested works. The QSA FP8 K/V plugin
raises the L4 KV pool from 462k to 781k tokens, 20 lanes stay resident, the 30-panel is exhausted in 71 minutes
(28 of 30; the bf16 runs reached 20–24 in 75) with 1.28M tokens generated (+19 % even as the panel drained) and a best
10-minute rate of 552 tok/s (~2× the bf16 ceiling). Final after the resume: all 30 reached, 24 answered, **16 solved** = the GH200 reference (16–18/30) and the best bf16 run. On a Kaggle run,
which never drains, expect ~450–550 tok/s sustained: Flash-Next's solves per hour would roughly double, putting it
near Son's new 27B stack (663–763 tok/s at 1.0× solves/token vs Flash-Next ~500 × 1.2). Next: one replicate panel
(noise), then an FP8-KV entry build (v3: 20 streams) and a Kaggle canary on a teammate's hours.

**Kaggle timed run (10-22, Ronen's account, `arc2026-fnx-fp8kv-timed4h-20261022`, forced hidden-rerun path, 4.5-h cap):**
finished on its own in 4 h 16 min, no OOM, no restarts, no preemption; NVARC pass 1 h 52 min (GPU hand-off 112 min after
start); Flash-Next model load 63–69 s + engine init 173 s; then 2 h 20 min at 20 lanes, 236 requests / 153 parsed,
2.87M completion tokens (≈340 tok/s average incl. prefill, ~375 sustained per Bubba's reading). **Caveat that limits it
to a stability result:** in a visible session Kaggle's `arc-agi_test_challenges.json` is a placeholder drawn from the
*training* set — all 112 tasks reached were training tasks (0 evaluation tasks), median completion 6.7k tokens (p90
33k), so neither the solve count nor the token rate is comparable to the eval-difficulty panels. What it does prove:
the FP8-KV entry boots and holds 20 lanes for hours on Kaggle hardware with the real NVARC pass in front of it. A
meaningful Kaggle throughput test needs the timed build pointed at the public evaluation challenges (builder change).

**MTP on L4 (10-22, fnxacc-035):** FP8 KV + vLLM qwen4_exp_mtp with 2 draft tokens, 16 lanes: 149 tok/s (2nd half) with
42 KV preemptions, 14 of 30 reached in the window (7 solved of 10 answered) vs ~280 tok/s without MTP. The draft layer
loads the checkpoint's unquantized bf16 MTP experts (no Marlin path; the global flag had to be dropped) plus its own KV,
which takes the memory that sets resident lanes. Closed for the L4 entry in this form. Son's stack runs an MTP drafter
with an fp8 draft KV on SGLang; that variant is untested here.

