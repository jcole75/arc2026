<!--
Author: Claude Opus 5.5 (Bubba sub-agent "arc2-chopped-27b-ensemble")
Date: 08-October-2026
PURPOSE: Record of Son's "chop Qwen3.8-27B, then ensemble" idea for the Kaggle ARC Prize 2026
  ARC-AGI-2 competition (approved by the Boss in #arc-3, 8-Oct 17:26 ET): which smaller build of
  the 27B was picked and why, what was measured, how the new notebook uses the two attempts, why
  the NVARC + 27B combination does not fit one 12-hour run, and what is left to do before a
  submission. Notebook source: tools/arc2/build_q38_w4_vote.py + tools/arc2/q38_vote_cell.py.
SRP/DRY check: Pass — the earlier Jethro record (2026-10-07-arc2-notebooks-on-jethro.md) and the
  SSD notebooks README hold the survey and NVARC notes; this file only adds the chop/ensemble work.
-->

# ARC-AGI-2: chopped Qwen3.8-27B + voting — 8-Oct-2026

## Status in one line
**9-Oct-2026 20:40 ET — launch on Ronen's account (scizical) blocked, nothing pushed, no hours
spent.** Quota refreshed on all three accounts (30 h each). Notebook rebuilt and identical to the
staged copy in `ours/ronen-w4-vote/` (kernel id scizical/arc2-qwen38-w4-vote). Model and wheelhouse
sources are readable by Ronen's token, but scizical has NOT entered ARC-AGI-2 (competition list
shows not entered; data download returns 403), so the competition data cannot attach. Accepting
the rules is a browser click only Ronen can make; re-uploading the competition files as a dataset
was ruled out (rules problem). Next: Ronen joins ARC-AGI-2 and accepts its rules, then push from
`ours/ronen-w4-vote/` with his token and check the log shows four L4s.

Earlier (8-Oct): notebook built and checked offline, **not yet run on Kaggle**: the Boss's weekly Kaggle GPU quota
is spent (30 h used of 30 h; refresh 2026-10-10 00:00 UTC = Fri 9-Oct 20:00 ET). The push was
refused by Kaggle with "Maximum weekly GPU quota of 30.00 hours reached", so nothing was created
or spent. Nothing submitted.

## Facts checked today
- Rules (Kaggle rules page, read via the CLI): **one submission per day**, two final submissions
  selectable; GPU notebook ≤ 12 h; internet off. Final submission deadline 2-Nov-2026.
- Today's submission slot is already used: `arc2-public3389-plus:v4` was submitted 8-Oct 18:20 UTC
  (pending at the time of writing). The 7-Oct repeat of the 27B notebook ended in ERROR.
- Our FP8 notebook (markbarney/arc2-qwen38-xhigh) actually samples at temperature 1.0/top-p 0.95/
  top-k 20 (model-card settings), not temperature 0. No per-request token cap: one request per task
  could think up to the full 131k context.
- Its save run (6-Oct, real 4×L4): vLLM 0.19.0, TP4, FP8 KV cache on Triton attention, MTP 6
  speculative tokens (mean acceptance length ~5), **KV cache only 344,352 tokens**, ~500 tokens/s
  aggregate at 16 requests in flight; the commit check printed 49,152 tokens in 129 s = 381 tokens/s
  and **0 of 16 answers parsed** — every request used its whole 3,072-token budget inside the
  thinking block. Same symptom as Jethro on 7-Oct (thinking never closes, empty answer).
- Reading: the 27B run was limited by thinking that never reaches an answer, plus 16 long requests
  overflowing a 344k-token KV cache. Raw speed alone does not fix the first problem.

## Chop: which build
Picked **josephayanda/qwen3-8-27b-gptq-w4a16** (Kaggle Models, version 2): a pinned mirror of
pearsonkyle/Qwen3.8-27B-GPTQ-W4A16 — GPTQ 4-bit weights, group 128, compressed-tensors format,
runs on vLLM's Marlin kernels on Ada (sm_89). Kept in bf16: embeddings, lm_head, vision tower, the
linear-attention (Gated DeltaNet) layers (they are in the checkpoint's quantization ignore list),
and the MTP draft head, so MTP speculative decoding still works. 19.4 GB vs 30.9 GB for the
official FP8. Card-reported quality vs bf16: same tool-selection accuracy, KL divergence 0.002–0.02.
Why this one: already on Kaggle Models (internet-off works), pinned revision, 4-bit format with
mature L4 kernels, MTP head included. No FP4 on L4, so NVFP4 builds are out; Hugging Face has
several AutoRound/AWQ INT4 builds but none mirrored on Kaggle with a pinned revision.
Also seen, not used: `nischaydnk/thinkingcap-qwen38-27b-fp8` (uploaded 7-Oct; a "think less"
fine-tune; BottleCap's official ThinkingCap is for Qwen3.6, so this 3.8 build's provenance is
unclear), `dangkhoa2016/z-lab-qwen3-8-27b-dflash2` (DFlash2 drafter; would need a newer vLLM than
the 0.19 wheelhouse).

Expected speed (estimate, not measured): bytes read per decode step drop from ~27 GB to ~16 GB and
each L4 frees ~3 GB more for KV (≈ +25–30% KV room). At 16 requests with MTP the step is not purely
memory-bound, so expect roughly 1.2–1.5× the FP8 tokens/s. The commit run measures it with the
exact same probe as the FP8 run (16 parallel low-effort requests, 3,072 tokens) for a direct
comparison against 381 tokens/s.

## Ensemble: how the two attempts are used
New cell (tools/arc2/q38_vote_cell.py), server flags unchanged:
1. **Capped thinking + forced answer.** The client renders the chat template itself (checked
   byte-for-byte against the checkpoint's chat_template.jinja) and calls /v1/completions. Thinking
   gets 36k tokens; if no `</think>` by then, it appends a short "out of time, commit to the best
   rule" line plus `</think>` and asks only for the JSON answer. If thinking ended but the answer
   was cut, it continues the answer. Every sample ends in a grid.
2. **Several samples per task.** 16 lanes pull work fewest-samples-first (shortest prompt first on
   ties), up to 6 samples per task; a task stops early once it has ≥2 samples and every test output
   has a grid with ≥2 votes. New samples stop 25 min before the 680-min deadline.
3. **Voting.** Per test output: a naturally finished sample votes 1.0, a forced one 0.6; for
   single-output tasks the sample's own second guess adds half weight. attempt_1 = top grid,
   attempt_2 = runner-up, else the public notebook's rule-based fallback. A complete valid
   submission is written before the first sample and refreshed every 10 samples.
Budget (estimate): ~650 tokens/s × ~10.5 h ≈ 25M tokens; one round over 120 tasks at the cap is
≤ 4.3M, so ~5 rounds worst case — enough for 3–6 samples per unsettled task.

**NVARC + 27B in one run: does not fit.** The NVARC notebook (our arc2-public3389-plus) already
plans to the full 12 h minus 10 min (`global_end_time = time.time() + 12*3600 - 600`), one task per
L4, ~1,200 s per task; the 27B needs all four L4s in tensor parallel. Splitting the GPUs cuts both
in half and risks dropping below the ~31 NVARC already scores. Not built. A cheap middle option for
later: let NVARC finish first and use the 27B only for tasks where NVARC's two attempts are
identical — but that needs NVARC to free up time, which it does not today.

## Checks done (all on the Mac Mini, no GPU)
- Notebook built by script from the audited FP8 notebook by exact string replacement (model path
  search, model source, last cell); fails loudly if an anchor moves.
- Dead-server test (6 eval tasks): every sample fails cleanly, submission still complete, Kaggle
  format check passes.
- Scripted-answer test: forced-close path, natural path, prose/fenced JSON, `<|im_end|>` stripping,
  vote weights (wrong 1.3 beat right 1.1 exactly as the weights say), two-output task, format check
  — all correct.
- A live test against LM Studio's local Qwen3.8-27B was abandoned: the request sat in prompt
  processing and briefly held up the FarmGuardian bird model on the same LM Studio; cancelled at
  17:38 ET, bird model answering again at 17:40 ET. Don't test on the Mini's LM Studio.
- Jethro not used: NVARC full-rest104 job holding its GPU at 96% (103 GB RAM free); a speed number
  there would be contaminated and not comparable to 4×L4.

## Not yet proven (the commit run must show these)
- vLLM 0.19 (H100 wheelhouse) loads compressed-tensors W4A16 for this hybrid architecture on L4,
  with MTP and FP8 KV on Triton. Biggest risk.
- `skip_special_tokens: false` returns `</think>` in the raw completion text on vLLM 0.19. Guard:
  if a reply stops on its own without the tag, its tail is parsed as the answer before forcing;
  the commit check prints one raw reply tail and how many of 16 replies contain the tag.
- The commit check asserts ≥12 of 16 small tasks get a parsed answer (low effort, 2k cap, two
  samples), plus the format test — so a notebook that thinks forever cannot pass its commit.

## Next steps
1. After quota refresh (Fri 9-Oct 20:00 ET): `python3 tools/arc2/build_q38_w4_vote.py`, then
   `kaggle kernels push -p "<SSD>/kaggle/arc-prize-2026-arc-agi-2/ours/qwen38-w4-vote"` (first push
   creates markbarney/arc2-qwen38-w4-vote with machine shape NvidiaL4; check the log for 4× L4 in
   the first minutes). One save run, ~45 min of L4×4 (= ~1.5 h of quota at the double rate).
2. Read the `[check]` lines: tokens/s vs 381, parsed count, MTP acceptance.
3. Only then the Boss/Son decide whether to spend a day's submission on it.

Local paths: notebook `/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/ours/qwen38-w4-vote/`;
FP8 save-run logs `.../ours/qwen38-xhigh/save-output/`; template/config of the GPTQ build
`.../ours/q38-tmpl/`.
