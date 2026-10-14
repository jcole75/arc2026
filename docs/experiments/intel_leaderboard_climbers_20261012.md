# What the 30→60 climbers changed: public evidence (2026-10-12, research agent + ARC-2 session)

No climber (Tufa Labs, _hans, Dawid Kopiczko, ARC Raiders, matu997, masspeaks, yuritosci, Yi-Chia Chen, Kajetan
Schweighofer) has published a method; no public notebook scores above ~34. Public, measured or concrete items:
- 27B alone on the LB: Hiểu Vy 26.81 (Flash-Next 8.61; their best is an NVARC fine-tune), Adarsh agent 15.69 → 21.5,
  others 8–14 (discussion 748082). Our 10-04 note "27B-only band 42–60" is unverified and conflicts with these.
- Flash-Next alone ~25 (mikelou1); licence (Qwen Community 1.0, not OSI) may make it prize-ineligible (746307).
- SGLang 27B FP8 config (745787): fp8_e4m3 KV, EAGLE 3 steps/4 draft tokens, mamba ssm fp32, forced "stop thinking and
  commit a grid" after 49k tokens. Anil Thomas (45.14): xhigh median ~64k tokens. Darren (Domdolus Tolus, 51.67) says
  their speed comes from fixing a bug in the serving library itself.
- CPMP (nvbanana, 77): "We got 70+ before Qwen 3.8, and this model reshuffled everything."
- NVARC + 342K synthetic LoRA did not help on the LB (30.83 base vs 29.03 / 27.92); same-code noise ±2–4.
- Kaggle model page: the public NVARC 4B model shows "best public score 38.61" (ours), so no 60+ team uses it.
- **Discredited (checked 10-12 19:30 CT):** 745846's "hidden test tasks are training-sized" was measured on the visible
  `arc-agi_test_challenges.json`, which is a placeholder: all 240 of its tasks are copies of training tasks (same ids,
  identical train pairs; 259 outputs, median max area 184.5, 7.1% multi-test, matching the training split). It says
  nothing about the hidden set. The only known facts about the hidden set remain ~240 tasks and its scores.
Agent's inference of the three likely levers: (1) NVARC + Qwen3.8 combined for complementary coverage, (2) a
code-executing harness that verifies a Python transform on the training pairs, (3) much higher L4 throughput
(serving-bug fixes, speculative decoding, fp8 KV, thinking budget, cheap-first order).
Sources: Kaggle discussions 748082, 745787, 746149, 748419, 747515, 745846, 746307, 724647; notebook
dmitriigluzdov/fine-tuning-nvarc-on-342k-synthetic-arc-tasks; github kschweig/transductARC, Tufalabs/duck-harness.

## 2026-10-13 sweep (three research agents + own reads)
- No climber in the 45–77 band has published a recipe anywhere (English, CJK, X, Reddit, GitHub, HF, Discord mirrors).
  Best public notebook is still 33.89. First-hand Kaggle statements only:
  - mikelou1 (#40): Qwen-only went ~25 → **36**, "~50 ± 10% submission running"; refuses to open-source.
  - Cho Royou (#8/9 team, matu997: 31 → 42 → 50.8 → 54.3 over 10-03..10-11): "Qwen3.8-27B is enough"; would LoRA a 4B.
  - Darren (Domdolus, 65): "optimized 4xL4 pipelines for fast generation… fixing a library issue" (petition thread);
    estimates ~250k tokens/task, ~700 tok/s needed.
  - Anil Thomas (45): xhigh median ~64k tokens; no-think is poor.
  - yuritosci (29 → 48 on 10-11): asks whether Codex/Claude-generated synthetic puzzles are allowed for training.
  - Timeline: one- or two-entry teams landing at 45–58 in one shot (nvnn 45, Csaky 58, Enes Kulak 45) ⇒ a
    reproducible recipe, not months of tuning.
- Maki0924 (Japanese team, GitHub log): NVARC fast + 27B-FP8 on vLLM 0.19 (135–187 tok/s on L4x4), vote merge →
  LB 28–29; same failures as ours (forced answers overwrite NVARC; 27B verifying NVARC candidates doesn't help).
- Imbue code-evolution recipe (imbue.com/blog/2026-02-27-arc-agi-2-evolution; repo darwinian_evolver): population of
  Python transform fns, ≤16 iterations, early stop at two passing solutions; mutator sees all pairs + parent code +
  per-example accuracy + diff rendering; NL rule first, then code; fitness 90% per-cell correctness (0.2 identity,
  1.0 exact) + 7% LLM-judged transfer + 3% simplicity; submit two best distinct outputs. Kimi K2.5 12 → 34,
  Gemini 3 Flash 34 → 61. Our C13 arm is a 3-round version of this; the per-cell fitness and diff rendering are
  the parts to copy next.
- Trackers: arc.markbarney.net/news (daily wire) and /api/kaggle/arc-prize-2026-arc-agi-2/board; arc3.huikang.dev.
- Serving: HF Qwen3.8-27B discussion #160 (SGLang EAGLE 3 steps / 4 draft, fp8 KV, replay-SSM spec) is single
  RTX PRO 6000 bf16, 77–80 tok/s single stream: not transferable to L4.

## 2026-10-13 Kaggle deep read (agent 3): what the 58–65 teams actually run (public artifacts)
1. **Richard Csaky (58.33 in 2 entries):** Flash-Next MoE with ARC-calibrated, pruned (448/512 experts per layer),
   requantized routed experts as public "expert overlay" datasets (`richardcsaky/arc-expert-gptq-arc-v1`, 68 GB, and
   `arc-expert-int3-g16-v1`) over keithtyser's Flash-Next NVFP4 base; vLLM loader/model patches in his ARC-3 notebook
   (`richardcsaky/arc-agi-3-milestone-2-submission`); flags: modelopt_fp4, moe-backend marlin, int4_per_token_head KV,
   max-num-seqs 35, ~830 tok/s aggregate (RTX PRO 6000). GPTQ/int3 Marlin experts are the L4-compatible path. This
   contradicts our Flash-Next closure (fit): pruned int3 experts ≈ 40 GB + ~7 GB attention ≈ 12 GB per L4.
2. **ARC Raiders (65.14) = keithtyser (chiefkeith) + NT + Cho Royou:** Duck/TAAF (Tufa's REPL harness) on Qwen3.8-27B
   FP8; public ARC-3 notebooks `keithtyser/duck-qwen3-8-27b-fp8`, wheels `taaf-duck-qwen38-serving-v1`. Cho Royou:
   "27B is enough; what we might need later is RL finetuning."
3. **Majkel1337 (62.08):** SFT+RL on Qwen3.8-27B "works well although scores grow slowly"; Flash-Next QLoRA unstable.
4. **Domdolus Tolus (65.14):** unspecified vLLM library fix for L4 generation speed.
5. **Yi-Chia Chen (77):** per Tong Hui Kang, a much better fine-tuned model (tokenizer transplant, full-vocab +
   on-policy distillation, GPTQ W4A8 + DFlash draft, from her AIMO work).
6. Public agent template `madarshbb/arc-qwen-3-8-27b-agent` (15.69, direct mode): duck-style REPL with verified-program
   voting, but thinking_token_budget 40,960 and max_tokens 49,152 — capped, which explains the low score.
Reading: the 60+ tier = Qwen3.8 (27B FP8 or pruned Flash-Next) + a code-executing harness with verification + fast
serving; some add SFT/RL. No evidence of NVARC+27B ensembling among climbers.
- ARC-3 session (10-13 14:00 CT) on the two stacks: never ran either. Csaky's ARC-3 entry scored 28.12 (10-01) and
  38.62 (10-08) there; a REAP-pruned 448-expert NVFP4 Flash-Next notebook (cihanatak) scored 8.02, so 448/512 pruning
  is unproven for quality. keithtyser's Flash-Next NVFP4 runtime was benchmarked by ARC-3 in September; a duck
  harness source copy is at /media/jcole75/8T/arc2026-data/kaggle-duck-bundle-20260930/src/ARC3-Inference. On a
  static ARC-2 task the duck harness reduces to a python sandbox with retained functions + a scheduler; the
  game-specific parts are inert, so ARC Raiders' 65 comes from the model/serving and their task wrapper, not the
  harness itself. ⇒ For ARC-2 the transferable piece is exactly what C13 builds: program + sandbox + verification.

## 2026-10-13 20:45 CT sweep of the top-25 teams' public Kaggle assets (by member)
Members resolved from the leaderboard; 40 usernames checked (datasets/kernels/models since 09-15).
- **Nobody in the top 25 publishes an ARC-2 harness with a score.** Scored public notebooks are ARC-3 or June-era.
- Richard Csaky (60.0): Flash-Next routed-expert re-quant overlays (int3 g16 and ARC-calibrated GPTQ, 68 GB each,
  built 09-29/30, with manifest/verify/build-stats JSON) + three 258 MB "arc-arena" runtimes ("blocks2-p37-int3",
  "blocks2-p50-int3": pruned blocks). Runtime text says "20 public games" (ARC-3), but the overlay is the reusable
  blueprint for low-bit pruned Flash-Next.
- Tufa (driessmit1, 10-05): Qwen3.6-27B FP8 multimodal snapshot + vLLM 0.19 / torch 2.10 / flashinfer 0.6.6 cp312
  wheelhouse (H100-targeted, no sm89 wheels). jeroencottaar: duck harness notebook (June).
- ARC Raiders (keithtyser): Flash-Next NVFP4 model (51k downloads) + runtime + a 15 MB "ARC3-Inference" tool-agent
  source (python sandbox, serving_setup.py); Blackwell-only serving.
- shiiin9 (45.8): ARC-3 forks whose inputs show a public Intel AutoRound W4A16 Flash-Next + an albucino drafter.
- Arcnights (48.75, quarkliu): llama.cpp sm89 runtime archive + Q4_K_M 27B GGUF (10-02/03): the one L4-feasible
  public 27B path besides ours; llama.cpp was 2.8–3.75× slower than vLLM W4A16 in our 3090 study.
- Everyone else in the band (_hans, Ruehlman, Kopiczko, Domdolus, Majkel, matu997, masspeaks, Schweighofer,
  yuritosci, fshindo, ARCward, Anil Thomas, nvnn, Kulak): nothing public since 09-15. Domdolus's June assets were a
  LoRA-fine-tuned Nemotron; masspeaks has a TTT/TTA writeup history.

## 2026-10-13 21:20 CT sweep of ranks 26–57 (34.03–42.92; 31 teams, 36 usernames)
- No ARC-2 notebook in the band has a public score ≥ 34; the scored ones are NVARC-4B replays (mikelou1 perfpatch
  32.22; Emre Cirak 30.56). 13 teams have nothing public at all; 12 more have nothing ARC-relevant or newer than 2025.
- Odd Dice (36.53): public Kaggle Models "for offline Kaggle serving" = RedHatAI Qwen3.8-27B DSpark drafter
  (09-21), incoai DFlash2 drafter (block-diffusion; vLLM PR #52816 / SGLang DFLASH), FlashInfer 0.6.18.post1 cu129
  JIT cache, standalone CPython 3.12.15. The only hard 27B-on-L4 runtime signal in the band; our 10-04 DFlash2 test
  on L4 was closed by measurement, DSpark untested.
- 復活の混テキスト (38.47): Qwen3.6 duck ARC-3 kernels (Aug) only. Galaxy A55 (34.17): ARC-3 agent package (09-21).
- Hiểu Vy's "finetune from NVARC" remains discussion-only; no NVARC fine-tune or TTT data is public anywhere.
