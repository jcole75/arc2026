<!--
Author: Claude Opus 5.5 (Bubba sub-agent, arc-expert-usage)
Date: 28-September-2026
PURPOSE: Which of Flash-Next's routed experts ARC-3 games actually use, measured on our own recorded
Kaggle game transcripts (training games only), and what that says about Son's prune384 mask. Recovers
Son's exact kept-expert list, compares it with the public coding-calibrated REAP-384 build, describes the
measurement (router hook in the Jethro vLLM server), and ships ARC-calibrated keep-384 / keep-320 lists and
protected-expert lists as JSON under arc3-kaggle/expert_usage/. Measurement and lists only - no pruned
model was built or uploaded. Updated 29-Sep-2026: §8 redoes the count on the real full model (rebuilt on Jethro), adds expert-output-norm (REAP) saliency, and ships the recommended *_full lists.
SRP/DRY check: Pass - builds on docs/2026-09-27-moe-expert-pruning-review.md (method background, sources)
and docs/2026-09-28-jethro-flashnext-bringup.md (serving recipe); reuses ARC3-Inference's
distill/extract_sft.py for transcript reconstruction and board-image rendering instead of re-parsing logs.
-->

# ARC-3 expert usage in Flash-Next — 28-Sep-2026

## Headline

> **Update 29-Sep-2026:** redone on the real full model in §8. Items 1–3 hold (Son's cut removes 1.4% on
> the full model). Item 4 is revised: keep-320 costs 3.6% of full-model weight, and the recommended
> `*_full` lists are no longer a strict subset of Son's 384 (attention-sink experts he cut are protected).

1. **Son's mask is not the public coding mask.** His kept list, recovered exactly, overlaps the public
   REAP-384 (agentic-coding calibrated) list by about 310 of 384 per layer on average — barely above the
   288 that two random masks would share. His own manifest names the mask a frequency count
   (`freq_250_mtp.pt`), not REAP saliency.
2. **On our ARC games, Son's mask fits almost perfectly.** Scoring all 512 original experts on ARC
   transcripts (7.1 million tokens, two passes), the experts Son cut would have received only **1.5%** of
   the original router's weight. The best possible ARC-calibrated keep-384 would cut 1.3%. The public
   coding mask would cut **10.5%** (19% in its worst layer, 39). His mask was almost certainly computed on
   ARC-like traffic.
3. **No cut expert is one ARC leans heavily on.** Across both passes combined, the most-wanted expert
   Son cut (layer 0, expert 55) gets about the router weight of a typical kept expert, no more, and only
   eight of the 6,144 cut experts rank in the top half of their layer. **This count depends on the sample:**
   pass 2 alone had one to six cut experts per layer reaching about average usage through layers 3–31
   (none heavily used). So "near-perfect fit" is firm in direction (cut weight 1.3–1.8% per pass vs ~10.5%
   for the coding mask) but not to the last expert; see §5.
4. **A deeper cut to 320 looks cheap.** Dropping the 64 least-used of Son's 384 per layer removes on
   average 2.3% of the served router weight (0.6–5.4% by layer; early layers cost the most, deep layers
   around 1%). The list is stable between the two independent passes. Untested for quality — this is a
   measurement, not a result.

## 1. Son's kept list, recovered exactly

Son's dataset (`sonphamorg/arc3-flashnext-prune384-v1`, the copy on Jethro) renumbers experts 0..383, so
the file names do not say which original experts survived. But pruning keeps the router rows of kept
experts unchanged. I hashed every row of the 48 pruned routers (plus the draft-token layer's router) and
matched them against the original RadixArk NVFP4 routers at the manifest's exact revision
(`7b719225…`, fetched by byte range from Hugging Face — megabytes, not the weights). **Every row matched,
every layer, no duplicates, original order preserved.** Result: `son_prune384_kept.json` (per layer, plus
the draft-token layer "mtp").

Son's own manifest on the dataset (`prune384-manifest.json`) also names the mask `freq_250_mtp.pt` with a
file hash and prune-script hash. "freq" says frequency; what "250" counts (games, steps, a threshold) is not
stated anywhere I could read — ask Son.

Overlap with the public REAP-384 build
([sh0wie/Qwen3.8-Flash-Next-REAP-384-MLX-4bit](https://huggingface.co/sh0wie/Qwen3.8-Flash-Next-REAP-384-MLX-4bit),
manifest `reap_kept_experts.json`, calibrated on ~686k tokens of agentic-coding traffic):

- kept-set overlap per layer: mean 310 / 384, range 270–344 (chance: 288)
- cut-set overlap per layer: mean 54 / 128, range 14–88 (chance: 32)

The two agree more in early layers and diverge most in layers 39–44.

Caveat: this assumes the MLX build numbers experts the same way as the original checkpoint. The
above-chance overlap and the ARC result below (the REAP cut hits experts ARC uses, Son's does not) are
consistent with that.

## 2. The measurement

**Why not the unpruned model:** it does not fit on Jethro's disk. The disk is 100% full (0 bytes free to
users at 17:00 UTC; 4.4 GB earlier the same hour, filled by another user's activity, not ours). The missing
128 experts per layer would be ~17 GB more, plus the download over Wi-Fi. Memory would have fit (~80 GiB
weights with the n-gram table mapped from disk); disk did not. Cletus was still offline at the time. **Update 28-Sep-2026 ~16:19 ET: Cletus is back online** (Son, #arc-3; verified 18:23 ET: reachable over the tailnet, idle, 117 GB free, 264 GB disk free). With Jethro it can serve the full unpruned Flash-Next split across both boxes. **Update 29-Sep: the two-box split was blocked (cable out of Cletus), but Jethro's disk had room again and the full model was rebuilt and served on Jethro alone — see §8.**

**What I did instead — score all 512 without their weights.** Which experts get picked depends only on the
router and the hidden state entering each mixture layer, not on the experts' own weights. So I served Son's
pruned model and, inside every mixture layer, applied **both** routers to the same hidden states:

- the served (pruned) router → the model's actual picks among Son's 384;
- the **original 512-row router** → which experts the unpruned model *would* pick given those hidden states.

Per layer and expert, the hook accumulates: pick count, summed top-10 router weight (after the model's own
renormalisation), maximum weight, summed full-softmax probability, top-1 count, and an outlier signal (see
§4). It never stores hidden states. As a correctness check it also re-runs the served gate and compares
picks: **13 mismatched tokens out of 340 million token-layers** (bf16 rounding ties).

**Approximation to keep in mind:** the 512-way picks use hidden states from the pruned model. In early
layers those are nearly identical to the unpruned model's; deeper, the missing experts' contributions
compound. Read the 512-way numbers as "what the original router asks for on this trajectory", not as an
exact unpruned run.

**Server:** Son's aarch64 vLLM image, the bring-up recipe with the n-gram table mapped from disk, plus a
patched Flash-Next model file mounted read-only (`tools/make_patch.py` builds it from the image's own file),
eager mode so the hook runs, no draft tokens, 5 GB KV, port 1235, staged entirely in `/dev/shm` because of
the full disk. `tools/serve_eu.sh`. Stopped and cleaned up afterwards.

**Calibration text:** our recorded Kaggle game transcripts under `arc3-kaggle/*/results/*/output/`,
converted by ARC3-Inference's own `distill/extract_sft.py` (the harness's transcript reconstructor and board
renderer; it re-renders the exact board picture each decision saw — pixel-identical to captured requests
per that module's own verification). **Held-out games fenced out before anything else** with its
`--exclude-games vc33,ar25,sb26,re86,su15,tr87,tu93,as66`: 41 plays dropped (ar25, re86, sb26, su15, tu93,
vc33 five each, tr87 eleven; as66 never played), and `tools/build_windows.py` asserts no held-out code
survives. 343 training-game plays over 18 games remained.

Each play was cut into serve-shaped windows (system prompt + up to 30 assistant turns, the harness's history
depth) with the model's own reasoning, tool calls, tool results and **one board image per user turn**
included. Sampled evenly by game (≈ equal tokens per game), 102 windows, sent prefill-only.
Checked on the server's tokenizer that reasoning and images are actually in the prompt: this build renders
the assistant's `reasoning` field (it silently drops `reasoning_content`), and each board image costs ~66
tokens.

- **Pass 1:** 102 windows, **4.81 million tokens**, 18 games, 39 minutes, no failures, no truncation.
- **Pass 2 (stability):** 45 fresh windows not used in pass 1, different sampling seed, **2.26 million
  tokens**, 18 minutes, no failures — see §5.
- Final lists use both passes combined: **7.07 million tokens**.

For scale: the public REAP-384 build calibrated on ~0.69 million tokens.

## 3. Lists (JSON, `arc3-kaggle/expert_usage/`)

| File | What |
|---|---|
| `son_prune384_kept.json` | Son's exact kept experts, original numbering, per layer + draft layer |
| `arc_keep320.json` | **ARC keep-320**: a subset of Son's 384 — protected experts first, then Son's experts ranked by summed router weight on ARC; drops the bottom 64 per layer |
| `arc_keep384.json` | **ARC keep-384** from all 512, ranked by the original 512 router's summed weight on ARC (approximate, §2); protected experts first |
| `protected_experts.json` | per-layer experts that must not be cut (§4) |
| `per_layer_report.json` | per-layer numbers behind this doc |
| `public/reap384_kept_experts.json` | public coding REAP-384 manifest, as downloaded |
| `raw/stats_*.json` | the raw counters (48 × 512 per statistic): pass 1, pass 2, combined |

**All lists cover the 48 main layers only.** Son's mask also prunes the draft-token (speculative decoding)
layer — its kept list is under "mtp" in `son_prune384_kept.json` — but that layer was not measured, so a
keep-320 build needs a separate decision for it (simplest: keep Son's 384 there).

Ranking statistic: summed renormalised top-10 router weight over all tokens (= pick frequency × mean weight
when picked). This is the router half of REAP's saliency; the other half (the expert's output size) is not
available from the fused expert kernel and could not be measured for the cut experts at all.

**ARC keep-384 vs Son:** 364–378 of 384 shared per layer (mean 372). Swapping those ~12 experts per layer
would move the cut router weight from 1.5% to 1.3%. **Not worth a new build**: Son's mask is effectively
the ARC mask already. The value of `arc_keep384.json` is as independent confirmation.

**ARC keep-320 vs public REAP-384:** 269 of 320 shared on average. Every ARC keep-320 layer is a strict
subset of Son's 384, so it can be cut from his existing checkpoint.

## 4. Protected ("super") experts — attention-sink positions, conservatively protected

**What this is not:** a finding that Flash-Next has super experts in particular layers. What was measured:
positions with unusually large mixture-layer output (relative to each batch's median, so the threshold
moves with batch contents), which recur at fixed prompt positions; every expert routed there is protected.

The super-experts paper ([arXiv 2507.23279](https://arxiv.org/abs/2507.23279)) finds a handful of experts
that produce extreme activations at a few positions (attention-sink tokens) and whose removal wrecks the
model. The hook flags tokens whose mixture-layer output is more than 20× the batch median and credits the
experts routed at them. Findings:

- Outlier tokens appear in seven layers (4, 6, 10, 14, 16, 26, 30; stray single tokens in a few others), at
  counts that are near-exact multiples of the 147 requests — i.e. the same fixed positions in every prompt,
  the attention-sink signature.
- In each of those layers the same ~10–11 experts are routed at every outlier token (the whole top-10 for
  that position), so the measurement cannot single out the one expert responsible. **All of them are
  protected** — conservative, and costs nothing: all are among Son's kept experts, and ARC keep-320 keeps
  them.
- The per-layer maximum output here is modest (tens, not thousands). Flash-Next's hyper-connection design
  may carry its outliers elsewhere; this signal is weaker than the paper's. Treat the protected list as a
  floor, not a proof of safety.
- The single most-used expert in every layer is also protected.
- What cannot be checked here: whether Son's cut removed an expert that would have fired at an outlier
  position in the unpruned model. The 512-way router shows no cut expert ranking high anywhere, which makes
  it unlikely.

## 5. Stability

Two independent passes (different windows, different seed) were compared before combining:

- Ranking of Son's 384 by router weight: rank correlation between passes 0.98 on average (lowest layer 0.95).
- ARC keep-320: 313 of 320 experts per layer agree between passes on average (304–318).
- The keep-320 chosen from pass 1, scored on pass 2, drops 2.6% of router weight vs 2.3% for pass 2's own
  best choice — it transfers to unseen games-windows with little loss.
- Protected lists identical in 46 of 48 layers (layers 6 and 7 differ by one expert).
- Pass 2 alone was somewhat less kind to Son's mask (1.8% cut weight vs 1.3% in pass 1; a few cut experts in
  layers 6–14 reached about average usage) — still far below the coding mask (10.8%). The combined figure is
  1.5%.

## 6. What this means

- Son's mask is ARC-calibrated in effect, whatever "freq 250" was. There is no ARC gain left in re-choosing
  which 384 to keep. The coding mask would have been the wrong one for us.
- The next lever is depth, not selection: **keep-320** from `arc_keep320.json` is the candidate to test,
  with the same 16-game shape Son used. It would free roughly another sixth of the expert memory for KV.
  Quality has to be measured on the hard seven before trusting it.
- Vision was included (board picture every user turn) but is a small share of tokens; experts that serve
  only image tokens are not separately protected. A keep-320 test must keep the picture on.

## 7. Limits

- 512-way numbers come from the pruned model's hidden states (§2).
- Router-weight ranking only; no expert-output norms, so this is not full REAP.
- Prefill over recorded transcripts (the model's own past reasoning teacher-forced), not live decoding.
- Kaggle transcripts come from a mix of harness arms (September), all Flash-Next.
- The draft-token layer was not measured (served without draft tokens); Son's mask prunes it too.

## Reproduce

Tools in `arc3-kaggle/expert_usage/tools/`: `fetch_routers.py` (original routers by byte range),
`make_patch.py` (hook), `serve_eu.sh` (server), `build_windows.py` (calibration windows), `drive_prefill.py`
(sender), `analyze.py` (lists). Transcript conversion:
`ARC3-Inference/distill/extract_sft.py --keep-unsolved --granularity game --exclude-games vc33,ar25,sb26,re86,su15,tr87,tu93,as66`.
Arm the hook by writing a tag into `/stats/ARM`; counters land in `/stats/stats_<tag>.pt`.

## 8. Redone on the full, unpruned model (28/29-Sep-2026, evening)

*Added by the two-spark-full-flashnext-expert-count sub-agent (Claude Opus 5.5).*

**Why this section exists:** §2's numbers came from the pruned model with the original router replayed
on its hidden states. The plan was to split the full model across both Sparks; the 200G cable turned out
to be unplugged at Cletus, so that could not run (`docs/2026-09-28-two-spark-full-flashnext.md`). Instead
the full checkpoint was **rebuilt on Jethro** from Son's pruned files plus a byte-range download of only
the cut experts (every shard hash-identical to the original release) — and it fits one Spark. So these
numbers are real routing on the real 512-expert model, not a replay.

**Same calibration set as §2, same fence.** The exact 102 + 45 windows from this morning (18 training
games; vc33, ar25, sb26, re86, su15, tr87, tu93, as66 excluded and asserted absent before sending — 0
hits), board image on every user turn. Pass 1: 4.81 M tokens, 93 min. Pass 2: 2.26 M tokens, 42 min. No
failures, no truncation. Combined: 7.07 M tokens.

**New: the other half of REAP.** The hook (`tools/make_patch_full.py`) re-runs the served NVFP4 expert
kernel once per routing slot with a one-hot weight on every 8th token (0.88 M token-samples per layer),
so each routed expert's own output norm is measured. Check: the per-expert outputs, re-mixed with the
router weights, reproduce the kernel's normal output to within 0.5% (bf16 rounding) in every layer.

### Results (combined passes; "weight lost" = share of the full router's top-10 weight on ARC that a mask removes; "contribution lost" = same for router weight × expert output norm)

| Mask | weight lost, mean (worst layer) | contribution lost, mean (worst) |
|---|---|---|
| Son's prune384 | **1.4%** (3.5%, layer 0) | 1.2% (2.8%) |
| ARC keep-384, this run (`arc_keep384_full.json`) | 1.3% (3.7%) | 1.0% (2.1%) |
| ARC keep-320, this run (`arc_keep320_full.json`) | 3.6% (9.0%, layer 0) | 2.9% (5.8%) |
| Public coding REAP-384 | 10.4% (19.3%, layer 39) | 7.8% (13.1%) |
| Plain-REAP keep-384 (variant) | 6.0% | 4.1% |

1. **This morning's workaround was right.** Its estimate of what Son's cut removes (1.5%) vs the real
   full-model figure (1.4%); per-layer expert rankings agree almost perfectly (rank correlation 0.998
   mean, 0.995 worst). The §2 approximation caveat can be retired.
2. **Son's mask is still effectively the ARC mask.** The best ARC keep-384 shares 370 of 384 experts per
   layer with Son's (worst layer 360) and would save only ~0.1 points of router weight. No new 384 build
   is worth it. Only six of Son's 6,144 cut experts rank in the top half of their layer by weight.
3. **Keep-320 is still the next lever, but costs more than §1 said** once measured against the full model:
   3.6% of full-model weight on average (Son's cut 1.4% plus ~2.2% more), up to 9% in layer 0; early
   layers cost the most, deep layers 1–2%. It is **no longer a strict subset of Son's 384**: 318 of 320
   per layer on average come from his 384, plus 0–9 per layer he cut — the protected experts below. The
   rebuilt full checkpoint on Jethro has them, so a keep-320 can still be cut locally.
4. **Plain REAP ranks badly for ARC.** REAP's criterion is the average over only the tokens an expert
   receives, which on this traffic promotes rarely-routed experts with large outputs: a keep-384 by plain
   REAP loses 6% of router weight, four times Son's. The shipped lists therefore rank by
   **frequency-weighted** REAP (routing frequency × REAP saliency = the expected contribution a cut
   removes). Plain-REAP lists are kept as `*_reapmean.json` variants, not recommended.
5. **Attention-sink positions use experts Son cut.** The outlier-position signal (§4) now fires in layers
   4, 6, 10, 14, 16, 24, 26, 30 and 47, and in seven of them the full model routes those fixed positions
   partly to experts Son cut (1–6 per layer; 24 in total). This is the thing §4 said could not be checked.
   Son's pruned model plays well, so none of them is catastrophic on its own, and they carry little total
   weight — but they are protected (forced in) in both new lists. Layer 47 also has one expert whose peak
   output is over ten times the layer's typical peak (expert 143, kept by Son) — the one clear
   "super-expert"-style signal in the model; protected.
6. **Some experts are never used by ARC:** 6 in layer 0, 1 in layer 1, and 3–8 in each of layers 42–47.

**Stability (pass 1 vs pass 2):** keep-384 lists share 376 of 384 per layer (worst 370); keep-320 share
313 of 320 (worst 304); pass-1's keep-320 scored on pass-2 windows loses 4.0% vs 3.6% combined; protected
lists identical in 45 of 48 layers. **Versus this morning's lists:** keep-384 shares 376 per layer, keep-320
shares 310 (worst 298) — the difference is mostly the newly protected sink-position experts.

### Files added (`arc3-kaggle/expert_usage/`)

| File | What |
|---|---|
| `arc_keep384_full.json`, `arc_keep320_full.json` | **Recommended ARC lists**, full model, frequency-weighted REAP, protected first |
| `arc_keep384_full_reapmean.json`, `arc_keep320_full_reapmean.json` | plain-REAP variants (not recommended, see 4) |
| `protected_experts_full.json` | per layer: all protected, by outlier position, by peak norm, top-weight expert |
| `per_layer_report_full.json` | every number above, per layer |
| `raw/stats_full_v1.json`, `raw/stats_full_v2.json`, `raw/stats_full_combined.json` | raw counters (48 × 512) |
| `raw/progress_full_v*.jsonl` | per-window token counts and timings |
| `tools/rebuild_full.py`, `make_patch_full.py`, `serve_full.sh`, `analyze_full.py` | reproduce |

Morning lists (`arc_keep320.json` etc.) are left as they were; superseded by the `_full` lists.

**What the experts ARC doesn't use are for:** see `docs/2026-09-29-what-the-idle-experts-do.md` (41 non-ARC domains through the full model: mostly other-language and general-knowledge experts; deep never-used ones are Chinese experts; varied digit strings are the one ARC-adjacent risk).

**Limits that remain:** prefill over recorded transcripts, not live play; draft-token layer not measured
(keep Son's 384 there); expert output norms on a 1-in-8 token sample; keep-320 quality untested — measure
it on the hard seven before trusting it.
