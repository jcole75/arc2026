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
