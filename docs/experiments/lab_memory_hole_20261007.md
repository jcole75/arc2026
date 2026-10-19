# Rolling reasoning window with primacy ("memory hole") — 3090 lab experiments, 2026-10-07

User idea: keep the full prompt, the start of the reasoning (primacy) and its end (recency), drop the middle.

## Mechanism
- R-SWA (from the 3090 speed study): the 16 full-attention layers of Qwen3.8-27B see the prompt plus the last W generated
  tokens; the 48 Gated-DeltaNet layers keep their full-history state. Window variants:
  `scripts/lab/make_rswa_variant.py W` (config `rswa_window`).
- **Primacy head:** `scripts/lab/patch_rswa_head.py` (env `ARC_RSWA_HEAD=K`, default 0 = unchanged) extends the protected
  prefix to prompt + first K generated tokens in KV eviction, the Triton attention mask (dummy CUDA-graph batches stay
  0) and R-SWA memory sizing. Serve with `scripts/lab/serve_lab_3090.sh rswa<W> <K>` (262k context).
- **Verification (KV usage over a 12k-token xhigh generation, W=4096):** with K=2048 usage keeps growing until ~6.1k
  generated tokens (≈ K + W) and then plateaus; the K=0 control plateaus at ~3.4–4.2k (≈ W), about 3 attention blocks
  (1,600 tokens each) lower. Both generated cleanly. The kernel mask is `in_prefix | in_window`, so the head is visible.

## Prior evidence
3090 study, holdout30, 1 attempt, 120k cap, W4A16: R-SWA W=8192 solved 6/39 vs 8/39 full attention on the same outputs,
with 28/39 attempts at the cap (708k vs 492k tokens per solve). The 27B seemed to lose track and re-derive.

## Experiment (running from 14:34 CDT)
Panel: the 16 smallest public-eval tasks (24 outputs, 4 from holdout30), xhigh, 1 attempt, seed 20260910, temp 1.0 /
top-k 20 / top-p 0.95, 120k cap for every arm, W4A16-AutoRound + int8 lm_head on the RTX 3090 (vLLM 0.30, MTP-2).
Arms: W16k/K0, W16k/K8k, W32k/K8k, W64k/K8k (6 concurrent each), full attention (1 stream, 140k context).
Runner `scripts/lab/run_lab_batch.py`, orchestrator `scripts/lab/run_experiments_20261007.sh`, analysis
`scripts/lab/analyze_batch.py` (accuracy, cap hits, tokens per solve, truth seen in reasoning, repetition score =
share of repeated 200-char shingles), failure excerpts for Haiku inspection.
Records: `/media/jcole75/8T/arc2026-runs/lab_single_item/batch/<arm>/` (notebook-compatible).

## Run log
- 14:34 v1 orchestrator (6 concurrent per window arm). The first arm's server failed to start (previous server's GPU
  memory not yet released). The W16k/K8k arm then ran at 140–300 tok/s until ~15:50 and then **thrashed** (KV usage
  cycling 75–99%, 1–3 waiting, ~5 tok/s). Long attempts over-subscribe the pool. Likely cause: the MTP drafter's KV group
  is not windowed (its blocks cost as much as the main group's on this hybrid page layout), so per-request memory still
  grows with length; the 12k-token verification was too short to show it. Not fixed (speed only; accuracy unaffected).
- 16:05 v2 orchestrator: 3 concurrent per window arm, pause + retry around server starts, finished items skipped.
  Order: W16k/K8k (7/24 done in v1), W16k/K0, full attention, W32k/K8k, W64k/K8k. Healthy at ~158 tok/s, KV ~35%.
- Early W16k/K8k: 5 of the first 7 items solved, 0 cap hits, ~66k tokens per attempt.

## Result 1: W16k + K8k (3090 W4A16, finished 18:57)
| measure | value |
|---|---:|
| solved | **11/24** (46%) |
| parsed | 23/24 |
| hit the 120k cap | 1 |
| mean tokens per attempt | 63.6k (139k per solve) |
| correct grid seen in the reasoning | 10 |
| repetition (repeated reasoning lines) | 0.8% |

Reference on the same 24 items, **NVFP4 full attention** (GH200, Kaggle sampling): attempt 1 **13/24**, attempt 2 10/24,
pass@2 16. Agreement with NVFP4 attempt 1: 9 both, 2 lab-only, 4 NVFP4-only. Given that 3090 W4A16 with full attention
scored ~4–5/50 below NVFP4 on holdout30, the memory hole looks cheap on these small tasks. Like-for-like controls (W16k/K0,
3090 full attention) are running. Haiku classification of the 13 failures: in progress.

### Failure inspection (Haiku agent over excerpts, cross-checked against recorded answers)
13 failures of W16k/K8k. Haiku's "format_or_parse" label was wrong for 4: those are well-formed answers of the wrong size.

| failure | n | items (wrong cells / total) |
|---|---:|---|
| right rule, small slip (≤5% of cells) | 2 | 3dc255db (6/156), 4c3d4a41_1 (3/160) |
| right shape, partly wrong (7–18% of cells) | 5 | 97d7923e (15/200), bf45cf4b (50/625), d35bdbdc_0 (15/100), d35bdbdc_1 (18/100), dbff022c (18/169) |
| wrong output size (layout rule wrong) | 4 | 78332cb0_0/1 (transposed 23×5 vs 5×23), b0039139_0/1 (15 vs 19 rows; 24 vs 29 cols) |
| wrong rule | 1 | eee78d87 (96/256) |
| hit the 120k cap, no answer | 1 | dd6b8c4b_1 (still cycling hypotheses) |

Haiku flagged **no failure as caused by the memory hole** (no contradicted or forgotten earlier conclusions in the
excerpts). Weak evidence: it saw five ~3k-character slices per trace (start, 25%, 50%, 75%, end), not the whole trace.
The correct grid never appeared in any failed attempt's reasoning. Classifications:
`/media/jcole75/8T/arc2026-runs/lab_single_item/excerpts/rswa16k_head8k_haiku.jsonl`.

## Result 2: W16k + K0 (no head), finished 22:13 — head vs no head
| arm | solved | parsed | cap hits | mean tokens | tokens per solve | correct grid seen in reasoning |
|---|---:|---:|---:|---:|---:|---:|
| W16k + K8k | **11/24** | 23 | 1 | 63.6k | 139k | 10 |
| W16k + K0 | 8/24 | 21 | 3 | 59.6k | 179k | 7 |

Discordant items: head-only solves 6 (20270e3b_1, 28a6681f_0, 4c3d4a41_0, 7b5033c1_0, dd6b8c4b_0, f931b4a8_1),
no-head-only 3 (b0039139_0, bf45cf4b_0, d35bdbdc_0): sign test p ≈ 0.5, not significant on one attempt per item. The
secondary signals all favour the head: fewer cap hits, fewer tokens per solve, the answer reached more often.
Next: 3090 full attention (overnight, 1 stream), then W32k/K8k and W64k/K8k.

### Failure types, head vs no head (Haiku over excerpts; labels cross-checked against recorded answers)
| failure | W16k+K8k (13 failures) | W16k+K0 (16 failures) |
|---|---:|---:|
| near miss, right shape, 2–6 cells wrong | 2 | **6** |
| right shape, 11–50 cells wrong | 6 | 3 |
| wrong output size | 4 | 4 |
| hit the 120k cap | 1 | 3 |
| wrong rule | 1 | 0 |

The 6 head-only solves failed without the head as: 4 near misses (4c3d4a41_0 2 cells, dd6b8c4b_0 2, f931b4a8_1 4,
7b5033c1_0 6), 1 cap hit (28a6681f_0), 1 wrong size (20270e3b_1). The 3 no-head-only solves failed with the head as wrong
size (b0039139_0), 15 and 50 cells wrong. Without the head the model more often had the right rule and slipped executing
it. A hypothesis, not established (single attempts): the protected start keeps its early, careful reading of the examples
in view during execution. Haiku flagged 2 no-head failures as possible lost track (4c3d4a41_0, dbff022c_0); both are
mid-reasoning reconsiderations, not forgotten conclusions. Classifications in `excerpts/rswa16k_head0_haiku.jsonl`.

## Result 3: full attention (same 3090 W4A16, 1 stream, 140k context), finished 04:19 Oct 8
| arm | solved | cap hits | mean tokens | tokens per solve | wall time for 24 items |
|---|---:|---:|---:|---:|---|
| full attention | **13/24** | 0 | 59.8k | 110k | 6.1 h (1 stream) |
| W16k + K8k | 11/24 | 1 | 63.6k | 139k | ~4.1 h (6 then 3 streams) |
| W16k + K0 | 8/24 | 3 | 59.6k | 179k | ~3.3 h (3 streams) |

- **Head vs full attention:** discordant 3 head-only (4c3d4a41_0, 7b5033c1_0, dd6b8c4b_0) vs 5 full-only (3dc255db_0,
  b0039139_0, bf45cf4b_0, d35bdbdc_1, dd6b8c4b_1): p ≈ 0.7, **no detectable loss**.
- **No head vs full attention:** 1 vs 6 discordant, p ≈ 0.13: probably a real loss.
- **Throughput:** the windowed arm fits ~3× the concurrent requests on the 3090 (KV-bound), ~2.7 vs ~2.1 solves per hour
  (+~30%) despite +26% tokens per solve.
- Caveats: one attempt per item; the 16 smallest tasks (attempts ~60k tokens), where a 24k head+window covers a
  large share of the reasoning; long attempts on big tasks may suffer more. The MTP drafter's KV still grows with length,
  which limits concurrency gains.
- **Kaggle relevance:** L4×4 is also KV-bound (~1.3M-token pool, ~85k-token attempts). A head+window would let more
  attempts run concurrently, which is the main limiter (27B attempts per hour). Porting needs the R-SWA patches, the head
  patch and a fix for the drafter's KV growth in the notebook's vLLM 0.30 install, plus a GH200 accuracy check on harder
  tasks.

## Correction: head vs no head was not apples to apples (user, Oct 8)
W16k + K8k lets attention see 24,576 reasoning tokens; W16k + K0 only 16,384. Its edge over the no-head arm may come
from seeing 50% more reasoning, not from keeping the start. **Matched-budget controls (v3 orchestrator):** W24k + K0 vs
W16k + K8k (both 24,576 visible), and W40k + K0 vs W32k + K8k (both 40,960 visible); then W64k + K8k. Only where the
visible tokens come from (start vs most recent) differs. Forgetting starts once generation passes head + window: 24,576
tokens for W16k + K8k; on this panel 23/24 attempts passed it, and at the end of a median 60k attempt ~59% of the reasoning
was hidden from the attention layers.

## GH200 scale-up (queued by the ARC-2 main session, from ~10:30 CDT Oct 8)
Kaggle NVFP4 weights, `vllm/vllm-openai:v0.30.0` (arm64) with patch_vllm030.py R-SWA patches + patch_rswa_head.py, fp32 SSM
state, TRITON_ATTN, prefix caching off, MTP-2, 262k context, 40 GiB KV, 16 seqs. All 120 public eval tasks (172 outputs),
attempt 1, Kaggle sampling, c16. Arms in order:
(a) W16k/K8k, preceded by a single long request (446ef5d2_0) logging KV usage every 60 s to check that memory plateaus;
(b) W24k/K0, the matched control; (d) full attention on the same patched 0.30 + Triton (matched baseline); (c) W32k/K8k.
Outputs: `/lambda/nfs/east-3/arc2026-drm/runs/direct_xhigh_a1_eval120_{memhole_w16k_k8k,memhole_w24k_k0,vllm030_triton_full,memhole_w32k_k8k}_gh200_20261008/`.

### GH200 plateau check passed (Oct 8, ARC-2 main session)
NVFP4 W16k/K8k, vLLM 0.30 + patches, TRITON_ATTN, MTP-2, CUDA graphs on, one request (446ef5d2_0, prompt 4,253, 65,536
generated): `vllm:kv_cache_usage_perc` 2.21 → 2.60 → 3.12 → 3.38 → 3.64% over minutes 1–5, then flat at 3.64% to 65.5k.
Memory per request is bounded at prompt + K + W, drafter included.
**Correction:** the 3090 thrash at 6 streams was not unbounded drafter KV (that hypothesis was wrong). It was capacity:
each request plateaus at ~prompt + 24.6k tokens of attention KV plus its SSM state, and the 3090's ~4.9 GiB pool holds about
five of those, so six over-subscribed it and preemption/recompute followed. On Kaggle, the per-request plateau (~29k
tokens with a 4k prompt) compares with full-attention attempts that grow to ~60–120k, so a head + window should fit
roughly 2–3× as many long attempts in the same pool; whether that pays depends on the GH200 accuracy arms.

## Result 4: matched-budget control (3090), finished 12:54 Oct 8 — the head adds nothing at equal budget
| arm | reasoning visible | solved | cap hits | tokens per solve |
|---|---:|---:|---:|---:|
| full attention | all | 13/24 | 0 | 110k |
| W16k + K8k | 24,576 | 11/24 | 1 | 139k |
| **W24k + K0** | 24,576 | **11/24** | 2 | 129k |
| W32k + K8k | 40,960 | 10/24 | 0 | 128k |
| W16k + K0 | 16,384 | 8/24 | 3 | 179k |

W16k+K8k vs W24k+K0: both 8, 3 vs 3 discordant, identical. The earlier head-vs-no-head edge came from 50% more visible
reasoning, not from keeping the start (the user's objection was right). Both 24,576-token arms vs full attention: 3 vs 5
discordant (p ≈ 0.7). So a ~24k visible budget matched full attention within noise here, wherever the tokens come from.
W40k + K0 runs next (control for W32k + K8k). The GH200 W24k/K0 arm gives the 172-output version.

## GH200 arm (a) interim (164/172 outputs, Oct 8 afternoon, ARC-2 main session)
NVFP4 W16k/K8k, 16 streams: decode 697 tok/s (vs ~760–780 for full-attention v0.29 arms, ~10% lower, likely
TRITON_ATTN); MTP acceptance 2.37; **mean attempt 100.6k vs 70.3k tokens for full attention on the same outputs (1.43×)**.
On the 3090's small panel the same arm was only ~6% longer per attempt, so the lengthening grows with attempt length.

**Kaggle break-even:** 1.43× tokens × ~1.1 for slower decode means ~1.6× more concurrent attempts just to keep attempts
per hour flat. The available gain is smaller. A full-attention attempt ending at 70–100k holds ~35–50k tokens of KV on
average while running; W16k/K8k plateaus at ~29k (4k prompt). That is ~1.3–1.6× more streams, and L4 aggregate tok/s
rises sublinearly with streams. A larger window cuts the lengthening but also the gain (W32k/K8k plateaus at ~45k).
Unless accuracy per attempt is clearly better with the window (due tonight), close the memory hole for Kaggle after
arms (b) W24k/K0 and (d) matched full attention.

### Correction: the 1.43× lengthening is probably the build, not the window (ARC-2 main session bucket check)
Lengthening vs full-attention attempt length on 164 paired outputs is uniform: <30k 1.50×, 30–60k 1.40×, 60–90k 1.48×,
>90k 1.40×. That includes items under the 24,576 visible budget, where nothing is ever hidden. The 3090 arms, all
vLLM 0.30 (windowed on TRITON_ATTN, full attention on FlashInfer), differed by only ~6%, so TRITON_ATTN is an unlikely
cause. Prime suspect: the GH200 full-attention baseline ran on **vLLM 0.29**. GH200 controls reordered: (d) full attention,
0.30 + patches + TRITON_ATTN; (e) full attention, 0.30 + patches + default backend (the Kaggle build). If (e) is also ~1.4×
longer than 0.29, the Kaggle notebooks (vLLM 0.30 since v030) pay ~40% more tokens per attempt than planned: a major lever.
The break-even analysis above is on hold until (d)/(e).

## Result 5: W40k + K0 (matched control for W32k + K8k), finished 17:15 Oct 8
| arm | visible | solved | tokens per solve |
|---|---:|---:|---:|
| W40k + K0 | 40,960 | **14/24** | 89k |
| full attention | all | 13/24 | 110k |
| W32k + K8k | 40,960 | 10/24 | 128k |

W32k+K8k vs W40k+K0: both 9, 1 vs 5 discordant (p ≈ 0.2). At both budgets the head adds nothing. Its only effect is the
extra visible budget. W40k+K0 vs full: 5 vs 4. **Conclusion on the 3090 panel: accuracy depends on the visible budget
(16k < 24k ≈ 40k ≈ full), not on keeping the start of the reasoning.** The W64k/K8k arm was stopped at 3/24: three streams
over-subscribe the 3090 pool (~prompt + 74k per request) and it is near-full-attention on this panel.

## GH200 arm (a) final: W16k/K8k on all 120 eval tasks (ARC-2 main session, Oct 8 evening)
| arm | solved | tokens | tokens per solve |
|---|---:|---:|---:|
| W16k/K8k, vLLM 0.30 + patches, TRITON_ATTN | 56/172 | 17.12M | 306k |
| full attention, vLLM 0.29 (earlier baseline) | 61/172 | 11.86M | 194k |

Paired −5 solves (task-bootstrap 95% CI −20…+9). 5 requests failed on prompt overflow (245,760 cap + long prompt > 262,144
context) and 4 hit the cap. KV max 69.2%, mean 51.8% at a mean of 14 running. The +44% tokens is not attributable to the
window yet (lengthening is uniform even below the visible budget). Arm (e), full attention on 0.30 default backend (Kaggle
build), started 19:13, decides between the window and the 0.29 → 0.30 build.

## GH200 arm (e): vLLM 0.30 full attention, default backend (the Kaggle build) — the build is not the cause (Oct 9)
61/172 solved (same as 0.29), 11.98M vs 11.86M tokens, paired token ratio **1.010 (95% CI 0.966–1.060)**. So the ~1.44×
lengthening of the W16k/K8k arm comes from the memory-hole setup, and since it is uniform even below the visible budget,
from **numerics of the R-SWA/Triton path, not from hiding tokens**. The 3090 R-SWA arms (Triton, int8 KV) did not lengthen,
so the suspect is the GH200 combination (bf16 KV, SM90 tiles, MTP-2 verify q-blocks), most likely the R-SWA gap-skip
tile logic (patch 5). Arm (d) (0.30 + TRITON_ATTN, no window) running; proposed a teacher-forced logprob A/B (window
covering everything vs no window) to confirm in minutes. Kaggle's own vLLM 0.30 build is fine (61/172, same tokens).

## Grid-format arms on W40k + K0 (3090, started 19:02 Oct 8): stream count and pool capacity

- Arms: `w40k_json_compact` and `w40k_letters` (Kaggle prompt, `rswa40960` K0); baseline `rswa40k_head0` (JSON, 14/24).
- With 3 streams, both runs went into the preempt/recompute loop (about 1.5 tok/s):
  - At 01:21 Oct 9, made worse by a logprob smoke test I added to the same server.
  - Again after a clean restart at 01:27: KV went 53% → 79% → 100% within about 17 minutes of decoding at about 100 tok/s.
- At that point each request had generated only about 35k tokens, still under the 40k window, so nothing had been evicted. The pool reports 558,212 tokens, but 3 requests filled it with about 105k generated tokens plus small prompts.
- So a pool "token" here costs about 5× what the full-attention layer count implies. The likely cause is the drafter KV and/or the hybrid (GDN state) block accounting under `ARC_PTH_ALIGN16`. Not verified.
- Practical rule for this setup on the 3090: at most 2 streams for windows of 40k and up.
- Relaunched at 01:46 Oct 9 with 2 streams, resuming at 13/24. Items that were running at the two restarts started over; no finished records were lost.
- The original `rswa40k_head0` arm finished with 3 streams, slowly (4h20m). It probably thrashed intermittently. Its accuracy is unaffected, since preemption recomputes and doesn't truncate.

## GH200 arm (d): Triton full attention is normal length, so the lengthening is in the R-SWA path (ARC-2 main session, Oct 9)

- Setup: vLLM 0.30 + `TRITON_ATTN`, no `rswa_window`, stopped at 89/172 outputs to save about 3–4 GPU hours.
- Token ratio vs the v0.29 baseline: **1.036**, against 1.038 for arm (e) (default backend) on the same 89 outputs.
- Triton attention in general and the 0.30 build are both cleared. The 1.4–1.5× lengthening seen in arm (a) comes from the R-SWA code path:
  - window masking in the kernel;
  - patch 5 gap-skip / tile remap;
  - eviction;
  - drafter-prefix handling.
- Next: the exactness gate on trace 0934a4d8_0_a1, started 05:55 CT. Arms:
  - A: full attention;
  - B: R-SWA with a 262144 window, so no eviction ever happens and output should match A exactly;
  - C: B with enforce-eager;
  - A12 vs D: W16k/K8k.
- B ≠ A means the R-SWA kernel path is wrong even without a window. B = A but D ≠ A12 points to the eviction or window logic. C ≠ B points to CUDA graph capture.

## GH200 gate 1 (exactness, Oct 9 ~06:30 CT, ARC-2 main session) and 3090 cross-check

- **Gate 1:** R-SWA is bit-exact when nothing is hidden.
  - A (full) vs B (W262144): prefill |d| = 0; greedy identical for 4096/4096 tokens.
  - A12 vs D (W16k/K8k, prompt + 12k): identical.
  - `--enforce-eager` (C) diverges, mostly in the prompt region (max |d| 26, greedy splits at token 166). This is eager-only and production uses CUDA graphs.
- **The earlier "lengthened even below 24k" was regression to the mean.**
  - Against the mean of two full-attention runs, arm (a)/arm (e) is 1.21 for <24k (n=7), 1.16 for 24–48k, 1.45 for 48–80k and 1.47 for >80k.
  - So the lengthening sits where eviction happens.
- **3090 cross-check:** same W16k/K8k semantics and patch set, panel16, 1 attempt, 120k cap, against 3090 full attention.
  - Geometric-mean ratio 1.07 [bootstrap 95% 0.89, 1.29] on all items; 0.97 [0.80, 1.21] where the base was >30k; 0.95 in the 48–80k bucket (n=11).
  - Caveats: a single base run, so bucket ratios regress to the mean, and the 120k cap squashes >80k.
  - Still, 1.45× is outside the 3090 interval. That argues against forgetting the middle causing re-derivation on its own.
- **Code read:** eviction `[cdiv(prompt+head, bs), (computed − W)//bs)` matches the kernel's `in_prefix | (q − k < W)`, and gap-skip uses the first query of each q-block. I found no off-by-one.
  - The 3090 also sends MTP verify (q=3) to the 2D kernel (no `ARC_TRITON_3D_MAXQ`), so the kernel path matches the GH200's.
- **Remaining differences:** SM90, NVFP4, KV dtype, and high concurrency (block reuse, preempt/recompute under R-SWA).
- **Gate 2** (decode-vs-prefill self-consistency past eviction, servers SA/SD/SDn) is queued for ~07:30 CT. I suggested a concurrent-load pass if it comes back clean.
- **GH200 facts from the main session (Oct 9):**
  - No preemption in arms a, e or d.
  - Arm (a) ran mostly 16 running / 0 waiting.
  - KV dtype is bf16 (default), while the 3090 uses int8_per_token_head.
- **Gate 2 plan:** 5 passes, each a 40k greedy probe plus a teacher-forced re-score.
  - SA and SAL: full attention, single-stream and loaded (+15 filler streams).
  - SD and SDL: W16k/K8k, single-stream and loaded.
  - SDn (no MTP) was dropped: no matched control. All passes keep MTP-2, like arm (a) and the Kaggle build.
  - Results due about 09:00 CT.

## Gate 2 (decode vs teacher-forced prefill, Oct 9 ~09:00 CT): the mismatch is a test artifact

- **What gate 2 showed on the GH200:** SD (W16k/K8k) matched SA exactly through 24k. After that, decode and prefill diverged:
  - 24–32k: mean |d| 0.019, 28 tokens > 0.5;
  - 32–40k: mean |d| 0.070, 165 tokens > 0.5; summed logprob −888 decode vs −1192 prefill.
  - SA stayed at 0.01–0.02.
- **Why this doesn't indicate a bug:** R-SWA protects each request's whole prompt (`prompt_len` in both the Triton builder and `RSWAManager`). The re-score request's prompt is `prompt + generated`, so it ran full attention.
  - The gap therefore measures R-SWA decode against full-attention scoring, which should diverge once tokens are hidden.
  - Gate 1's prefill probes (B, D) were full attention for the same reason.
- **Fix:** `scripts/lab/patch_rswa_prefix_max.py`. With `ARC_RSWA_PREFIX_MAX=N` (test-only), the protected prefix becomes min(prompt_len, N), in both the eviction and the mask. Set N to the original prompt length on the SD server so the re-score masks exactly as decode did.
  - Applied to the 3090 venv: compiles, and is a no-op when unset. Not yet run-tested.
- **Next:** rerun SD with the clamp on the GH200. On the 3090, run SA/SD with the clamp after the format arms finish (int8/ALIGN16 cross-check).

## Gate 2b (GH200, clamped re-score, Oct 9 ~13:45 CT): no eviction bug

- **Setup:** SDc is W16k/K8k, MTP-2, `ARC_RSWA_PREFIX_MAX=13992`. Each number is decode vs the clamped re-score; SA is full attention.

  | Gen tokens | Arm | Mean \|d\| | Tokens > 0.5 | Summed logprob |
  |---|---|---|---|---|
  | 24–32k | SDc | 0.0122 | 2 | −750.6 |
  | 24–32k | SA | 0.0107 | 2 | −764.8 |
  | 32–40k | SDc | 0.0174 | 3 | −887.8 |
  | 32–40k | SA | 0.0206 | 4 | −901.2 |

- **The clamp was active:** SD's unclamped re-score of the same tokens was −789.7 / −1192.1.
- **Conclusion:** the R-SWA decode path is self-consistent past eviction on bf16/SM90/NVFP4 with MTP-2. Arm (a)'s ~1.43× lengthening is the model's response to the hidden middle on that path, not a kernel or eviction bug.
- **3090 side:** int8/ALIGN16 consistency (SA3/SD3c) is queued after the letters arm. The 3090-vs-GH200 length gap (3090 1.07 [0.89, 1.29], n=24) is therefore a model, quantization or sampling-noise difference.
- **Next:** the main session released the held GH200 W40k/K0 arm (the best 3090 config) for a paired token ratio. It runs until ARC-3's 18:15 reservation.
- **Separately:** "Answer 1 / Answer 2 up front" prompting hurt first-answer accuracy (47 vs 64 on eval120) and is closed.
- **KV capacity overstatement confirmed on the GH200:** arm (a), 16 streams at W16k/K8k, peaked at 69% of a reported 2,659,381 (about 1.8M) against about 0.5M live tokens. The ~4× factor matches the 3090. Size stream counts from roughly ¼ of the reported "GPU KV cache size" on these hybrid R-SWA configs.

## Result 6: grid formats on W40k + K0 (3090, Kaggle prompt, panel16, 24 items, 1 attempt, 120k cap), finished 13:54 Oct 9

| Arm | Solved | Parsed | Hit cap | Mean tokens | Tokens / solve |
|---|---|---|---|---|---|
| JSON (`rswa40k_head0`) | **14** | 24 | 0 | 52.0k | 89k |
| json_compact | 9 | 22 | 2 | 62.7k | 167k |
| letters | 4 | 20 | 3 | 82.7k | 496k |
| full attention, JSON (reference) | 13 | 24 | 0 | 59.8k | 110k |

- **Discordant pairs vs JSON:**
  - compact: 6 JSON-only vs 2 compact-only (sign test p ≈ 0.29);
  - letters: 11 vs 1 (p ≈ 0.006).
- **Conclusion:** the spaced JSON the model was trained on is clearly better. Compact JSON is probably worse, with about 1.9× the tokens per solve. Letters is much worse: longer reasoning, more cap hits, fewer solves.
- **Letters failure mode:** runs of the same letter merge into multi-letter tokens, so the model can't count cells. The one finished but unparsed letters answer (3dc255db_0, 119k tokens) shows this.
  - Its reasoning ends with the model unable to count "no-space" rows and falling back to space-separated letters, which my row parser doesn't accept.
  - That answer was wrong anyway (checked by stripping spaces), so the score stands.
- **Recommendation:** keep the Kaggle JSON grid format. Formats that change tokens per cell, or merge cells into multi-cell tokens, hurt this model.

## 3090 selfcheck (int8 per-token-head KV + ALIGN16, W16k/K8k, prefix clamp), Oct 9 14:57: self-consistent too

- **Greedy version** (`compare_self_3090.txt`): both servers fell into repetition loops (summed logprob ≈ −1 per 8k), full attention by 16k and R-SWA by 24k. The post-eviction buckets were therefore uninformative.
  - Before the loops, decode vs prefill mean |d| was 0.003–0.004.
- **Sampled version** (`scripts/lab/selfcheck_sampled.py`): temp 1.0 / top-k 20 / top-p 0.95 / seed; raw logprobs; teacher-forced re-score with `ARC_RSWA_PREFIX_MAX=13992`. Mean |d|, decode vs prefill:

  | Gen tokens | 0–8k | 8–16k | 16–24k | 24–32k | 32–40k |
  |---|---|---|---|---|---|
  | SA3s (full, fp8 KV) | 0.0050 | 0.0081 | 0.0122 | 0.0135 | 0.0209 |
  | SD3cs (W16k/K8k, int8 KV) | 0.0075 | 0.0066 | 0.0065 | 0.0115 | 0.0114 |

  - Tokens off by >0.5: at most 1 per bucket in both. Summed logprobs agree within about 0.3%.
  - The two servers' sampled texts differ from the start (different KV dtypes), so compare each row's decode with its own prefill.
- **Conclusion:** R-SWA decode is self-consistent past eviction on both the 3090 (int8/ALIGN16, SM86) and the GH200 (bf16, SM90). The kernel and eviction are cleared on both.
- **Implication:** the 3090-vs-GH200 length gap at W16k/K8k (about 1.0× vs about 1.43×) is a model, quantization or noise difference, not an implementation bug.
  - The 3090 measurement is n=24 with one attempt each, so its CI (0.89–1.29) is wide.
  - The GH200 W40k/K0 paired ratio (due ~18:10 CT) is the next data point.

## Sampling confound ruled out; GH200 W40k/K0 does not lengthen (Oct 9 evening, ARC-2 main session)

- **Hypothesis:** arm (a) was the only arm served from a variant dir, and its client sends no sampling params, so a lost generation config could have lengthened it.
- **Ruled out:**
  - The variant dirs link the same generation_config.json (temperature 1.0 / top-k 20 / top-p 0.95).
  - `ModelConfig.get_diff_sampling_param()` in the 0.30 image returns those values for the base dir, rswa16384 and rswa40960.
- **GH200 W40k/K0** (variant dir, same builder, 16 streams): token ratio **0.983×** vs arm (e) on 159/172 outputs. The W16k/K8k arm on the same machine and concurrency was 1.43×.
- **Read:** the lengthening tracks the visible budget, not concurrency or the build:

  | Visible budget | GH200 | 3090 |
  |---|---|---|
  | 24k (K8k + W16k) | 1.43× | ~1.07× (cap-compressed, see below) |
  | 40k (W40k) | none | none |

  - The 3090's 120k cap (vs 245,760 on the GH200) clips the runaway items, so its ratio understates any lengthening. The window arms hit the cap 1 and 4 times vs 0 for full attention.
  - The 3090 tokens per solve show the penalty too: 139k for W16k/K8k vs 110k for full attention.
- **Implication for L4:** use W40k/K0 — no length penalty, same or better solves on the 3090 panel — rather than W16k/K8k. Its per-stream KV ceiling (prompt + 40k) still bounds memory, unlike full attention.

## Decision metric: solves per hour where memory binds, not the token ratio (user, Oct 9)

- **The 1.43× is only the cost side.** On the GH200, full attention already fits 16 streams, so the memory hole bought no concurrency and that comparison can only show cost.
  - Where memory binds (3090), W16k/K8k gave about 3.0 solves/h vs 2.1 for full attention despite the extra tokens.
- **L4 break-evens** (aggregate tok/s at each config's max non-thrashing concurrency, vs full attention at its own max):

  | Config | Break-even | Basis |
  |---|---|---|
  | W16k/K8k | ≈ 1.56× | 1.43 token ratio × 61/56 accuracy |
  | W40k/K0 | ≈ 1.0× | token ratio 0.98; GH200 accuracy pending |

- Measure real KV, not the reported size (about 4× overstated). The ARC-2 L4 bench is the measurement.
- **GH200 W40k/K0 accuracy:** 57 vs arm (e) 60 on the same 159 paired outputs (13 unfinished at the 18:10 stop). That's within noise, so W40k's L4 break-even is about 1.0× aggregate tok/s.
- **L4 bench (ARC-2, tonight, done ~03:30 CT):** max-num-seqs 32 as a ceiling for every config, 150 min per config.
  - I flagged that vLLM v1 does not self-limit to the real fit. It admits on current free KV, then preempts and recomputes as streams deepen. The 3090 collapsed to about 1.5 tok/s that way.
  - I suggested per-config max-num-seqs at the real fit, or scoring only zero-preemption windows.
- **ARC-2 response:**
  - Tonight's ceiling-32 bench will be scored on zero-preemption, flat-prompt-token windows only, with the raw windows also reported.
  - A fixed-concurrency follow-up is queued on Kaggle after the ~07:00 CT canary: full n=12, W40k n=20, W16k/K8k n=26, 100 min each.
  - Concurrencies are sized on the ~0.95M real pool. A config steps down one notch if KV passes ~90%.

## At the Kaggle cap (102,400 tokens), the token penalty mostly disappears (user, Oct 9 night)

- **Production cap:** `direct-chain-sg-long27b` uses `direct_max_tokens` 102,400, adaptive down near the deadline at 30 tok/s × remaining. So the GH200's 245,760-cap 1.43× counts tokens production never spends.
- **3090 arms rescored at 102.4k** (an output counts as solved only if correct and ≤ 102,400 tokens):

  | Arm | Solved @102.4k | Over 102k | Mean tokens |
  |---|---|---|---|
  | full s1 | 13/24 | 2 | 59.1k |
  | full s2 (partial) | 5/11 | 0 | 62.5k |
  | W16k/K8k s1 | 10/24 | 3 | 61.9k |
  | W16k/K8k s2 | 10/24 | 4 | 60.0k |
  | W16k/K0 | 7/24 | 4 | 57.0k |
  | W24k/K0 | 11/24 | 3 | 57.4k |
  | W32k/K8k | 10/24 | 0 | 53.4k |
  | W40k/K0 | 13/24 | 1 | 51.8k |

- **Read:** under the real cap, the windows cost a few extra cap-outs (fewer solves), not more tokens. W40k/K0 matches full attention on solves with fewer tokens.
- **Next:** asked ARC-2 to rescore GH200 arms (a), (e) and W40k the same way. The L4 break-evens should use the capped ratios.
- **GH200 rescored at 102,400** (ARC-2, the 159 outputs all three arms share):

  | Arm | Capped tokens | Ratio | Solved (uncapped) | Over cap |
  |---|---|---|---|---|
  | full (e) | 10.61M | — | 60 | 27 |
  | W16k/K8k (a) | 12.05M | 1.135× | **44** (54) | **70** |
  | W40k/K0 | 10.52M | 0.991× | 57 (57) | 19 |

  - W16k/K8k's L4 break-even stays about 1.55× (1.135 × 60/44).
  - W40k/K0 is clean at the cap and stays the L4 candidate.
- **3090 vs GH200 cap-out gap: likely item mix.** The 3090 panel is the 16 smallest tasks; full-attention cap-out rate is about 6% there vs 17% on the GH200's 120 tasks. Asked ARC-2 to subset the GH200 arms to the panel's 24 items for a direct comparison.
- **Resolved: the 3090/GH200 gap is item mix, not hardware.** GH200 arms on the 3090 panel's 24 outputs, cap 102,400:

  | Arm | Mean tokens | Ratio | Solved | Cap-outs |
  |---|---|---|---|---|
  | full (e) | 49.9k | — | 15/24 | 0 |
  | W16k/K8k | 60.2k | 1.075× | 8/24 | 3 |
  | W40k/K0 | 48.6k | 0.965× | 11/24 | 1 |

  - The token ratio matches the 3090 (1.0–1.07×).
  - The 1.43× uncapped / 1.135× capped on all 120 tasks comes from the larger tasks, whose attempts sit at 48–100k, where both the lengthening and the cap bite.
  - Panel solves are noisy (single attempts, n=24). On all 159 outputs, W40k is 57 vs 60.
- **Status:** W40k/K0 is the L4 candidate. The fixed-concurrency L4 bench decides on throughput.

## Result 7: second seed on the 3090 (seed 20260911), finished 01:43 Oct 10

| Arm | Solved @120k | Solved @102.4k | Over 102k | Mean tokens |
|---|---|---|---|---|
| full s1 | 13 | 13 | 2 | 59.8k |
| full s2 | 11 | 10 | 1 | 60.9k |
| W16k/K8k s1 | 11 | 10 | 3 | 63.6k |
| W16k/K8k s2 | 10 | 10 | 4 | 63.0k |

- **Paired length ratio (2 seeds, 24 items, per-item geometric mean):** 1.04 [0.91, 1.18]; pooled token ratio 1.048.
- **Accuracy at the Kaggle cap:** 23/48 for full attention vs 20/48 for W16k/K8k, with 3 vs 7 cap-outs.
- **Consistent with the GH200 panel subset:** 1.075×, 15 vs 8 solved, 0 vs 3 cap-outs. On small tasks W16k/K8k costs about 5% tokens and a few cap-outs. The large tasks drive the 1.43×.

## Kaggle L4x4 bench, shared ceiling c32 (ARC-2, night of Oct 9–10)

- **Setup:** production flags, 150 min per config.
- **Totals:**

  | Config | Tokens | Attempts done | Preemptions |
  |---|---|---|---|
  | full | 2.38M | 28 | 575 |
  | W40k/K0 | 2.99M (+26%) | 36 | 102 |
  | full + 32 GB host KV tier | 2.95M (+24%) | 34 | 156 |

- **Full attention at c32 reaches 100% KV at about 20 min**, then thrashes: mean running 15–19, about 160–240 tok/s. Production since v030 has run like this for most of the 27B phase.
- **W40k** dips at 40–60 min, before the window binds, then recovers to 300–420 tok/s.
- **Triton** is about 8% slower at shallow depth (484 vs 524 tok/s).
- **Caveat:** the shared ceiling penalises full attention most. The fixed-concurrency bench (full n12 / W40k n20 / W16k/K8k n26) runs about 07:00–12:30 CT Oct 10.
- **Fixed bench (final design, push ~06:30 CT, results ~13:30):** full n12 / full + host tier n12 / W40k n20 / W40k + tier n20, 90 min each. W16k/K8k is dropped on its cap-out cost.
  - Scoring: completed attempts per hour, tok/s per window, and mean depth per started attempt.
  - My caveats: keep prefix caching identical across arms. R-SWA with prefix caching is untested; sanity-check it, and selfcheck before shipping.

## OPSD privileged-feedback screen on the 3090 (for ARC-2), interim at 87/167 traces (06:00 CT Oct 10)

- **Setup:** full attention, 1 stream, sampling sent per request, max-tokens 16384, `--prompt feedback` (names the wrong cells).
- **Interim result:** 41 wrong first answers asked → **9 fixed (22%)**.
  - 30 of the 41 hit the 16k cap: at xhigh the model ignores "be brief" and re-reasons.
  - Of the 11 that finished, 9 were fixed.
  - 6 errored with HTTP 400 (history plus follow-up exceeds 140k context).
- **Read:** 22% is a truncation floor. The capped items get a 65,536-token rerun after this pass. I told ARC-2 to raise the cap before the GH200 run.
- **Pace:** median 385 s per follow-up; ETA about 10:00 CT.
- **GH200 status (Oct 10 morning):**
  - The feedback replay is relaunched with `--max-tokens 65536`, queued after W32k and temperature 0.6.
  - W32k interim: 73/172 outputs, capped token ratio 1.010 vs full.

## L4 fixed bench cancelled for quota (Oct 10, 08:46 CT); one clean point survived

- **Full attention n=12 (= max-num-seqs), 90 min:** 300–328 tok/s in every 10-min window, 12 running, 0 preemptions, max KV 64%, 17 attempts finished (11.3/h).
- **For comparison, c32 over 150 min:**

  | Config | Avg tok/s | Finished/h |
  |---|---|---|
  | full | 264 | 11.2 |
  | full + tier | 328 | 13.6 |
  | W40k | 332 | 14.4 |

- **Throughput model** fitted to the two clean points (n=12 at 25.7 tok/s per stream deep; c32 10–20 min at 16.4 shallow): aggregate ≈ n / (0.0256 + 0.0011·n).

  | n | Predicted tok/s | Predicted real KV |
  |---|---|---|
  | 16 | ~370 | ~85% |
  | 18 | ~395 | ~96% |
  | 20 | ~420 | ~107% |

- **Recommendation sent to ARC-2:** n=16 + tier is safe; n=18 + tier is the stretch option. ARC-2's candidate is long-27B + tier at max-num-seqs 16.
- A 3090 measurement wouldn't transfer: single GPU, no TP4, different kernels, about 150k real KV.
- **OPSD pass 1 complete (09:17 CT Oct 10, 16k cap):**
  - 97 wrong first answers. 21 errored on context (history plus follow-up over 140k). 76 answered.
  - **19 fixed** (25% of answered).
  - 49 hit the 16k cap; of the 27 that finished, 19 were fixed (70%).
  - Follow-up cost: 13.4k tokens average, 54k per new solve.
- **Pass 2** (70 items: 49 capped plus 21 errored, max 65,536 clamped to the 140k context) started 09:18. One stream, likely 10+ h. Histories over about 140k still can't fit on the 3090.

## GH200 W32k/K0 and closure (Oct 10)

- **W32k/K0, eval120:** 167/172 outputs paired with arm (e). Token ratio 1.015, but 47 vs 61 solved.
- **At the 102,400 cap, on the 159 outputs all four arms share:**

  | Arm | Tokens | Solved | Over cap | Solves/M tokens |
  |---|---|---|---|---|
  | full (e) | 10.61M | 60 | 27 | 5.65 |
  | W40k/K0 | 10.52M | 57 | 19 | 5.42 |
  | W32k/K0 | 10.77M | 47 | 26 | 4.36 |
  | W16k/K8k | 12.05M | 44 | 70 | 3.65 |

- **Accuracy tracks the visible budget** (24k / 32k / 40k / full: 44 / 47 / 57 / 60). W16k/K8k also lengthens on top of that.
  - The W32k and W40k scripts are identical apart from the variant dir, so there is no config artifact.
  - The 32k-vs-40k gap (10) is within the ±13 one-run band; the robust reads are the trend and W40k ≈ full.
- **Decision (ARC-2):** park the memory hole for Kaggle. Tomorrow's candidate is long-27B + host KV tier at max-num-seqs 16.
  - Estimated W40k gain at its fit is at most about +10% solves/hour, inside the accuracy noise. It would also need the patch stack inlined, plus an L4 check with no quota left this week.
  - Reopen only if quota frees up for a W40k n20 L4 check and a second W40k seed.
- **Findings that stand on their own:**
  - R-SWA decode is self-consistent past eviction on both machines (prefix-clamp selfcheck).
  - Reported KV capacity is about 4× overstated on hybrid R-SWA configs.
  - Production c32 thrashes on L4 after about 20 min.
  - The Kaggle JSON grid format beats compact JSON and letters.
- **OPSD pass 2 (65,536 cap, 09:18–11:36 CT):** 14 of 70 follow-ups ran, and **8 of those 14 were fixed**. The other 56 failed instantly with HTTP 400 because of my context clamp.
  - Cause: `/tokenize` with chat messages drops every assistant turn's `reasoning_content`, which chat completions keeps. Chain-step traces carry an earlier turn's reasoning too.
  - The server's "prompt contains at least N" is only a lower bound (it stops counting at the limit), so it can't be used either.
  - Fix in `replay_second_guess.py`: count the template, plus the tokens of every turn's reasoning, plus a 16-token overhead per message (checked against the server to within about 600 tokens), and keep a 1,024-token margin. Follow-ups with less than 4,096 tokens of room are skipped as "no room".
  - Also added optional `--sampling T,K,P` and `--context-tokens N` flags, and HTTP error bodies are now kept.
- **Pass 3** reruns the 56 with the fixed count (restarted 11:5x CT).
- **OPSD final (3090 W4A16, pass 3 done 18:46 CT Oct 10; all passes combined, latest pass per item):**
  - Of 97 wrong first answers given cell-level feedback: **37 fixed (38%)**.
  - Of the 64 follow-ups that finished, 37 fixed (**58%**).
  - 19 still hit their budget (the 65k cap, or less where context ran short). 14 had no room in the 140k context. 0 errors.
  - Cost: about 24k tokens per follow-up in pass 3, and 54–128k follow-up tokens per new solve depending on the pass.
  - **Read:** a large privileged-feedback gap. 38% is a floor because 33 follow-ups could not finish on the 3090. The GH200 run (NVFP4, 262k context, 65k cap) gives the full read.

## Direct low effort (user, Oct 10): untested until now

- ARC Prize (arcprize.org/results/alibaba-qwen3-8-27b): low 22.8% vs medium 13.2% vs xhigh 42.4% on v2 semi-private.
  - On the 120 public eval tasks, low solved 19 vs xhigh 40, including 8 that xhigh missed (union 48).
  - Our "low is useless" came only from the agent harness (vast arm G); direct low was never run.
- **Queued:**
  - 3090: low_first on panel16, then a verify_alt xhigh follow-up (after the overnight verify_alt).
  - GH200 (ARC-2, Oct 11): direct low on eval120, one attempt, scored as low alone, xhigh ∪ low vs arm (e), and low-only solves per token. Compared against xhigh+xhigh pass@2 (78/172) and the second guess (+8).
- If low beats the second guess at lower cost, slot 2 becomes a fresh low pass.

## Second-answer methods: the slot-2 bar is NVARC's top answer, not empty (ARC-2, Oct 11)

- The 10-09 second-guess Kaggle entry scored **34.03** vs 36.94 / 38.61 for the same notebook without the follow-up.
  - Cause: the direct-first merge put the follow-up grid in slot 2 and dropped NVARC's top answer on every output the 27B answered.
  - NVARC's top answer is right more often on those outputs; NVARC alone scores about 29 hidden.
- **Consequence:** offline replays (second guess, verify_alt, OPSD, low as attempt 2) measure gains against an empty slot 2. That's an upper bound on the 27B's own contribution, not a slot-2 win.
  - On Kaggle a second-answer method only pays where it beats NVARC on that output, or fills a hole or a duplicate (NVARC top = 27B answer).
- The 10-11 notebook restores NVARC to slot 2, with the follow-up as hole/duplicate filler.
- The same applies to a low-effort attempt 2.

## verify_alt follow-up (3090 W4A16, 97 wrong-first conversations, 32k cap, seed 3000), finished 08:01 Oct 11

- 83 asked (14 had no room in the 140k context). **8 new solves of 97**: 136b0064_0, 247ef758_1, 291dc1e1_0, 53fb4810_0, 5961cc34_0, 62593bfd_1, 9385bd28_0, dd6b8c4b_0.
- 46 hit the 32k cap. Of the 37 that finished, 8 were right (22%). One repeated its first answer.
- Cost: 23.3k tokens per follow-up, **242k per new solve**.
- **Read:** no better than the plain second guess (10 / 6 of 97 at 16k across two seeds) and far more expensive. Against NVARC's top answer in slot 2 (see above), its value is smaller still. Not worth a slot.
- **GH200 direct low effort, eval120 (ARC-2, Oct 11):** uncapped, c16, 167 outputs. **13/167 alone.**
  - Union with xhigh (arm e) is 63 vs 61, so only 2 low-only solves.
  - 29.5k tokens per output; 2.47M tokens per low-only solve.
  - A fresh low pass adds almost nothing over xhigh. ARC Prize's 8-task gap is run-to-run variance; our xhigh solves 6 of their 8 low-only tasks.
  - Closed as a slot-2 method. The 3090 panel rerun at 120k continues only to test the user's low-draft + xhigh-verify idea.
- **3090 panel, direct low at 120k** (finished 12:04 Oct 11, 1 stream): **1/24**, mean 38.0k tokens.
  - Union with xhigh: x1 ∪ low = 13 and x2 ∪ low = 11 (no low-only solves) vs x1 ∪ x2 = 16.
  - **13/24 low outputs ended with finish="stop", empty content, and reasoning cut off mid-grid.** No `</think>`, no answer. 0 of 48 xhigh outputs on the same items did this, so it is low-specific: EOS mid-think, or a parser/stop interaction. Uninvestigated.
  - Asked ARC-2 to check its eval120 low arm for the same pattern before final close.
- **Low draft + xhigh verify_alt** (the user's idea): 11 drafts had answers. **0 new solves**; 5 repeated the draft; 12.3k tokens per follow-up. Closed.
- **GH200 low arm, empty-content check (ARC-2):** 109/167 low outputs ended with finish=stop and empty content (EOS inside the think block).
  - Only 56 produced a grid, and 13 of those were right: **23% of answered**, matching ARC Prize's 22.8%.
  - Recovering the last grid from the truncated reasoning adds 0 correct. The union (+2) and the closure stand, but low mode is partly broken on this build, not just weak.
  - xhigh is unaffected: 1/167 GH200 xhigh chain traces and 0/243 3090 xhigh lab outputs stopped inside the think block.
- **H100 confirmation (ARC-2, 32k, full context, 97 wrong first answers, seed 3000):**

  | Variant | New solves / 97 | Tokens per new solve | Cap hits |
  |---|---|---|---|
  | verify_alt | 7 | 513k | 45 |
  | plain second guess | 7 | 211k | 3 |
  | verify | 0 | — | — |

  - "verify" repeated the first answer 44/44 times with 0 new before it was cut.
  - Verification wording is closed on both machines. The plain second guess stays as the hole-filler behind NVARC's slot-2 answer.
- **Next on ARC-2:** C1b LoRA passed gate 1 (two-row overfit plus adapter proof-of-effect) on the H100 at 13:09 CT. Training on the 147 teacher targets follows.
