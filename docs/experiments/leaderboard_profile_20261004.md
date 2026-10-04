# Leaderboard profile, 2026-10-04 (08:55 CDT)

Public LB = ~50% of the hidden test set; final standings on the other half. CPMP (nvbanana) notes the 85%
bonus threshold applies to the private set. Our best 32.36 is rank 85; rank 14 is 36.25.

## Top of the board (entries, last submission)

| # | team | score | entries | note |
|---:|---|---:|---:|---|
| 1 | Tufa Labs | 83.61 | 43 | 3rd in 2025 (with MindsAI); Duck harness (ARC-3) = 27B writing Python in a REPL, SGLang serving; 83.x already on 2026-09-23 |
| 2 | rabbithole | 80.56 | 106 | "interesting run" per Greg Kamradt; long entry history |
| 3 | nvbanana | 76.67 | 134 | NVIDIA / NVARC lineage (2025 winner at 24%); CPMP on the team; at 39% in early Sep |
| 4 | _hans | 60.42 | 9 | arrived with a finished method |
| 5 | Yi-Chia Chen | 55.28 | 14 | same |
| 6 | ALbert RUehlman | 45.97 | 4 | same |
| 7–10 | Khaotic Sethesis, Anil Thomas, Majkel1337, Dawid Kopiczko | 42.6–45.8 | 16–149 | the "27B done well" band |
| 11–18 | Nguyen … iga | 34.0–39.6 | 12–186 | |
| 19–94 | public-recipe cluster | 32.2–33.9 | | NVARC forks (us: 32.36) |

## What ARC Prize measured for the base Qwen3.8-27B (semi-private, 2 attempts, own chat template)

| effort | ARC-AGI-2 | cost/task | implied output tokens/task |
|---|---:|---:|---:|
| xhigh | **42.4%** | $0.4469 | ~175k (≈ 85k per attempt, matching our 83k median) |
| low | 22.8% | – | small |
| medium | 13.2% | – | more than low (template has no medium guidance) |
| none | 1.5% | – | – |

Matt Mazur: the Kaggle jump followed the model's release. Our own measurements agree with the top line:
direct xhigh at 98k on holdout30 = 18–20/50 outputs, task-macro 11.0/30 = 36.7% per run, union of two runs
24/50; NVARC-93k = 11/50 (22%). Medium = 1/50 here vs 13.2% there; low untested in the direct protocol
(arm queued on the GH200).

## Reading the bands

- **42–46 with few entries:** the base 27B run close to ARC Prize's protocol inside 12 h on L4x4 — xhigh,
  ~1–2 attempts per task, smallest-first, high concurrency — probably plus an NVARC-style model in the time
  that remains (NVARC ∪ direct = 23–24/50 on holdout30 vs 11 and 18–20 alone). This band is reachable with
  what we already have if the 27B gets the clock instead of the residual.
- **55–60 with few entries:** something on top of direct prompting that converts more attempts: verification
  of candidate programs against the train pairs (our ARCsmith agent: 16/50 in 3 h at c15 on the GH200, i.e.
  a higher per-attempt rate than direct but slow on L4), multi-sample voting, or a light fine-tune.
- **76–84 (100+ entries, weeks of iteration):** almost certainly a 27B *fine-tuned* on ARC-style data
  (NVIDIA repeated its 2025 recipe at 27B scale; Tufa Labs has the compute and the TTT/AIRV lineage), with
  test-time training, AIRV-style augmentation voting and a search/verification harness, served through SGLang
  or vLLM at high throughput. Our own 27B continuation (numericchars, 16-token vocab) scored 0/50; theirs is
  the version of that idea that works, and it is not reproducible in a month on one GH200.

## What this changes for us

1. The 27B direct solver is better than NVARC per output on our clean panel and ARC Prize's; it has been the
   fallback because of L4 throughput. It should become the primary: run from minute 0 on every task,
   smallest-first, 16 streams, deadline-aware caps; NVARC fills what the 27B does not reach or runs on 2 GPUs
   beside a TP=2 server (needs a Kaggle timing canary).
2. Cheap levers to measure now (GH200 queue): low effort × 8 attempts with voting (if low ≈ 23% at a tenth
   of the tokens, sampling beats one xhigh attempt), uncapped xhigh (32% of our attempts hit the 98k cap),
   pass@k at xhigh (union already 24/50 at 4 attempts).
3. Throughput is the whole game on L4x4: aggregate tok/s at c16 (v5 canary receipt), TP=2 vs TP=4, MTP
   acceptance, prompt trimming. Every 2× in throughput ≈ one more attempt per output.
4. The agent (code + train-pair verification) is the route from the 40s to the 50s if it can be made cheap
   enough; revisit with the 27B's own answers as the first draft.

## Datapoint 2026-10-04 (discussion 745787, user pointer)

CPMP (nvbanana, now 4th): "We got 70+ before Qwen 3.8, and this model reshuffled everything. Next 4 weeks
will be hot on LB." So the 70s were reached with trained systems before the 27B existed (NVIDIA's own
NVARC-scale pipeline), and the 27B is what moved everyone else; the 42–60 band is 27B-driven, and the top
teams presumably combine both. Darren Martin (466th) asks whether anyone gets >500 tok/s aggregate on L4x4
with the 27B or Flash-Next: nobody has answered with a number; the ARC-3 crowd runs Flash-Next on RTX Pro 6000.
