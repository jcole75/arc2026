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
