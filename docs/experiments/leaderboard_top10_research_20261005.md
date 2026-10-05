# Top-10 leaderboard research, ARC Prize 2026 ARC-AGI-2 (2026-10-05, 13:00–14:30 CDT)

Read-only research. Nothing was posted, followed, submitted or logged into. Times are US Central (CDT) unless
marked UTC.

Sources:
- Kaggle public endpoints (anonymous, no login), used for team members, profiles, past leaderboards and the
  full ARC-AGI-2 discussion forum (84 topics).
- The ARC-AGI-2 history feed behind arc3.huikang.dev.
- Hugging Face, GitHub, arXiv and the web.

Every factual claim has a source in the per-team sections or in the Sources list at the end. VERIFIED means a
primary source (Kaggle API, GitHub commit, HF card, the person's own page or post) says it. SPECULATIVE means it
is my inference.

Companion docs: `leaderboard_profile_20261004.md`, `score_limiters_20261004.md`, `serving_study_20261004.md`,
`intel_20261005.md`.

---

## 1. Key findings (read this first)

1. **All four 75+ teams are labs or professionals with RL/agent infrastructure.** None is a one-off notebook
   tweaker:
   - Tufa Labs (Zurich lab, 48 B200s).
   - rabbithole (Lionrock AI Lab / China Merchants Research Institute + SUSTech, authors of the "L0"
     code-as-action RLVR agent framework).
   - Yi-Chia Chen (AIMO Proof Pilot winner, SGLang/spec-decode engineer).
   - nvbanana (NVIDIA: CPMP + Darragh Hanley, AIMO-2 winner with NemoSkills).
2. **NVIDIA has published the ARC agent data it built** (VERIFIED, HF, posted 2026-05-26):
   - `nvidia/Nemotron-SFT-ARC-AGI-v1`: 304k exact-match-verified multi-turn tool-use traces. The tools are
     `arc_python_executor`, which tests `transform(grid)` on all train pairs, and `commit_solution`, which
     accepts only 100% train-pair passes.
   - `nvidia/Nemotron-RL-ARC-AGI-v1`: 10k transductive and 10k python-inductive RL prompts with an exact-match
     reward.
   - The card states CC BY 4.0 and that ARC-AGI-1/2 eval IDs are excluded.
   - Darragh Hanley has a NeMo-Skills branch `arc2-code-exec-dynamic-headers` (2026-05-07).
   - This is the clearest public view of the "code + train-pair verification + commit gate" recipe the top
     teams are likely running, and **we can use the data ourselves** (Section 5, technique 2).
3. **The top-4 jumps do not line up with the Qwen3.8-27B release in the same way.**
   - Qwen3.8-27B weights came out on 08-14.
   - rabbithole went 50→70 on 08-23.
   - nvbanana was already at 71 on 08-18, i.e. before Qwen3.8 ("We got 70+ before Qwen 3.8", CPMP).
   - Tufa started on 08-22 (32.5), sat at 41–50 until 09-14, then went 58→71→83 on 09-15→09-22. That was 6
     days after it forked slime/miles/verl/sglang/vllm on 09-09. The pattern fits RL post-training of the 27B
     on B200s (SPECULATIVE).
   - Yi-Chia went 55→77 on 10-04, right after the ARC-AGI-3 Milestone-2 deadline freed his time.
4. **The 40+ band went from 4 teams (09-28) to 10 teams (10-04).** Two things happened on 10-01:
   - ARC-AGI-3 Milestone 2 closed (winners tweeted 10-01 14:11 CDT). _hans, Majkel1337 and Yi-Chia all moved on
     both boards the same days.
   - ARC Prize published Qwen3.8-27B = 42.4% at xhigh (10-01 15:08 CDT).

   No public notebook above 33.89 exists, so the 42–60 band is private work: 27B xhigh plus something.
5. **Anil Thomas (#9) is at NVIDIA and has public NeMo-RL branches for ARC-AGI-2** (VERIFIED, commits):
   - A verifier-guided proposer→executor GRPO environment on NVARC data.
   - A closeout note: SFT on Kimi traces *hurt* the Nano executor (27/150 → 4/150), and pass@16 was 34% while
     the consensus pick got 20.7%.
   - A 2026-10-04 commit adding a Qwen3.8-27B GRPO arm. Its note says all 31 format failures at 16k output
     were "budget exhaustion inside the thinking block".
   - Independent evidence that (a) thinking-budget control and (b) selection are big levers, and that naive
     SFT on teacher traces can backfire.
6. **Dawid Kopiczko (#7, 50.97)** was 8th in ARC Prize 2024 (public LB). He is first author of "Data Repetition
   Beats Data Scaling in Long-CoT SFT": many epochs on a few hundred long-CoT samples beat one epoch on many.
   That makes a small, many-epoch SFT of the 27B on verified ARC traces a plausible recipe for the 50s band
   (SPECULATIVE).

---

## 2. Leaderboard state and history

Snapshot taken 2026-10-05 13:02 CDT via the Kaggle leaderboard API. Last-submission times are converted to CDT.
History comes from the tracker feed `tonghuikang--arc3-leaderboard-monitor-get-history.modal.run?comp=arc2`,
which is the arc3.huikang.dev/leaderboard/?comp=arc2 page. The tracker gives the best public score per day plus
the minutes taken by a submission that day.

| # | team | score | subs | last sub (CDT) | members (Kaggle user, tier) |
|---:|---|---:|---:|---|---|
| 1 | Tufa Labs | 83.61 | 44 | 10-04 13:49 | Dries Smit (driessmit1, Expert), IsaiahP (pressman1, GM), Stefano Viel (stefano1283), Jeroen Cottaar (jeroencottaar, GM) |
| 2 | rabbithole | 80.56 | 107 | 10-04 11:34 | Xie Zejian (xiezejian, Master), Cookize Song (cookizesong), Yuhua Ke (yuhuake240506) |
| 3 | Yi-Chia Chen | 77.22 | 15 | 10-03 23:58 | threerabbits (Master) |
| 4 | nvbanana | 76.67 | 135 | 10-04 15:14 | CPMP (cpmpml, GM), Darragh (darraghdog, GM) |
| 5 | _hans | 60.42 | 9 | 10-03 16:18 | deepdreamer (Expert) |
| 6 | ALbert RUehlman | 55.00 | 5 | 10-04 00:27 | albertruehlman |
| 7 | Dawid Kopiczko | 50.97 | 29 | 10-04 19:05 | dawkopi (Master) |
| 8 | Khaotic Sethesis | 45.83 | 150 | 10-04 16:37 | Kha Vo (khahuras, GM), Seth Moudry (sethmoudry, Expert) |
| 9 | Anil Thomas | 43.06 | 17 | 10-04 11:03 | anlthms (GM) |
| 10 | Majkel1337 | 43.06 | 33 | 10-04 17:12 | majkel1337 (Expert) |

Rank 11 is 39.58. Public notebooks top out at 33.89, the "LB33.89 minimal perfpatch" NVARC forks (`kaggle kernels
list --competition arc-prize-2026-arc-agi-2`).

### Score history (best public score by date, from the tracker; minutes = runtime of a submission that day)

- **Tufa Labs**
  - 08-22 0.00 → 08-24 32.50 → 08-29 40.83 → 09-09 43.75 → 09-10 45.00 → 09-13 48.61 → 09-14 49.86
  - **09-15 58.33 → 09-16 71.11 → 09-17 73.06 → 09-22 83.06** → 10-03 83.61
  - Runs take 705–735 min, i.e. the whole 12 h every time.
- **rabbithole**
  - 05-31 7.92 → 06-01 15.28 → 06-04 19.58 → 06-10 20.42 → 07-09 21.53
  - **07-10 34.03 → 07-11 38.19** → 07-21 40.69 → 07-29 44.86 → 08-05 47.78 → 08-20 50.42
  - **08-23 70.42** → 09-01 73.33 → 09-06 76.67 → 09-08 76.94 → 09-28 79.72 → 10-03 80.56
  - About 720–740 min per run.
- **Yi-Chia Chen**
  - 04-16 30.97 (flat until September) → 09-06 39.03 → 09-08 40.69 → 09-09 48.89 → 09-14 54.72 → 10-02 55.28
  - **10-04 77.22**
  - 620–720 min per run.
- **nvbanana**
  - 05-31 49.17 → 06-15 50.56 → 07-06 55.14 → 07-16 57.22 → **07-20 65.83** → 07-25 67.50
  - 08-18 71.25 → 08-23 72.08 → 09-21 74.17 → 09-27 75.42 → 10-01 76.67
  - 520–630 min per run, recently 417–569. Greg Kamradt put them at 39% on 2026-04-30.
- **_hans**: 08-26 28.06 → 08-28 30.14 → **10-02 46.39 → 10-03 60.42**. About 680–700 min.
- **ALbert RUehlman**: 09-04 4.17 → 09-05 25.00 → 09-29 28.06 → **10-03 45.97 → 10-04 55.00**. About 645–690 min.
- **Dawid Kopiczko**: 07-05 5.83 → 07-30 27.36 → 08-03 32.36 → 09-29 35.56 → **10-04 42.64 → 10-05 50.97**.
- **Khaotic Sethesis**: 05-19 26.94 → 08-09 28.89 → **10-01 45.83**.
- **Anil Thomas**: 09-15 27.08 → 09-19 31.11 → 09-28 35.69 → 09-29 36.81 → **10-03 43.06**.
- **Majkel1337**: 06-20 29.03 (flat until) 09-28 29.58 → **10-03 42.92** → 10-04 43.06.

### Board-wide counts (from the same feed)

| date | top 5 | teams ≥40 | ≥35 | ≥32 |
|---|---|---:|---:|---:|
| 07-01 | 50.6, 35.1, 34.4, 33.9, 33.9 | 1 | 2 | 49 |
| 08-22 | 71.2, 50.4, 37.2, 34.9, 34.6 | 2 | 3 | 93 |
| 09-15 | 76.9, 72.1, 58.3, 55.1, 37.2 | 4 | 8 | 130 |
| 09-28 | 83.1, 79.7, 75.4, 55.1, 37.5 | 4 | 10 | 141 |
| 10-05 | 83.6, 80.6, 77.2, 76.7, 60.4 | **10** | 18 | 166 |

### External timeline

| date (CDT) | event | source |
|---|---|---|
| 2026-04-21/22 | Qwen3.6-27B and Qwen3.6-35B-A3B on HF | HF API |
| 2026-05-26 | NVIDIA posts Nemotron-SFT-ARC-AGI-v1 and Nemotron-RL-ARC-AGI-v1 | HF API |
| 2026-08-02 | Qwen announces Qwen3.8-Max and that Qwen3.8-27B goes open next week | x.com/Alibaba_Qwen/status/2084100707423289643 |
| 2026-08-14 | Qwen3.8-27B open weights (Apache 2.0) | orcarouter.ai blog; HF lastModified 08-14 |
| 2026-08-18 | Dries Smit (Tufa) uploads Qwen3.8-27B-FP8 to Kaggle | Kaggle dataset |
| 2026-08-24 | Qwen3.8-Flash-Next on HF: 125B total / 6B active + 51B n-gram embeddings + 4B MTP | HF card |
| 2026-08-30 | Yi-Chia pushes SGLang patches for Qwen3.8 GDN state commit after MTP verify, and a QSA NaN fix | github.com/ycchen-tw/sglang |
| 2026-09-09 | Tufalabs forks slime, miles, verl, sglang, vllm, flashinfer, flash-attention, transformers, transformer-engine | GitHub API |
| 2026-09-30 / 10-01 | ARC-AGI-3 Milestone 2 closes; winners tweeted 10-01 14:11 | x.com/arcprize/status/2105737436450201734 |
| 2026-10-01 15:08 | ARC Prize: Qwen3.8-27B = 42.4% ARC-AGI-2 at xhigh, $0.45/task | x.com/arcprize/status/2105751611570069908 |
| 2026-10-04 00:37 | Anil Thomas commits "add a Qwen3.8-27B executor arm" (GRPO) | github.com/anlthms/RL branch arc6 |

---

## 3. Team-by-team

### 3.1 Tufa Labs — #1, 83.61

**People**
- **Jeroen Cottaar** (Kaggle GM, Eindhoven)
  - PhD Applied Physics (TU/e), about 13 years of Bayesian ML at ASML; now an AI researcher at Tufa.
  - Wins: 1st Santa 2025, 1st Ariel 2025, 2nd Ariel 2024, 2nd Geophysical Waveform Inversion.
  - AIMO2 17th; AIMO3 38.5 points.
  - He maintains Tufa's ARC-AGI-3 public kernels: "Tufa Labs duck harness [June 30 milestone winner]", the
    TAAF duck harness and the simplified submission approach.
  - Said "We will not be open-sourcing for the second milestone prize" (ARC-3 forum, topic 742801).
- **Dries Smit** (Expert)
  - PhD in multi-agent RL (Stellenbosch); InstaDeep 2020–25 (Mava MARL framework, Laila LLM agent).
  - 1st in the ARC-AGI-3 preview competition and 1st in ARC-AGI-3 Milestone 1.
  - On 2026-08-18 he uploaded the Kaggle dataset "Qwen3.8-27B-FP8 HF 017b9c7a", a repackaged official FP8
    checkpoint with 1 MTP layer, 4 days after release and 4 days before Tufa's first ARC-AGI-2 submission.
- **Isaiah Pressman** (Kaggle GM; 5 golds, best rank 8)
  - Self-play RL specialist.
  - Orbit Wars 1st of 4,729 (Jul 2026): a 200M transformer trained with PPO self-play for 15B steps on
    2,400 B200-hours.
  - Earlier: Lux AI and Hungry Geese deep-RL solutions.
- **Stefano Viel** (EPFL MSc)
  - At Tufa on "synthetic environment generation, post-training LLMs, RL".
  - His fork README references a private `Tufalabs/re-arc-3` package.
- Not on the ARC-AGI-2 team, but on Tufa's ARC-AGI-3 team: dlorah, infinitecreativity.
- In ARC Prize 2025, Jack Cole was on the team "MindsAI & Tufa Labs" (3rd, 12.64 private) together with
  driessmit1, pressman1, moeosman and michaelhodel. He is not on the 2026 team.

**ARC history**
- ARC Prize 2025, 3rd (12.64%): "a heavily-engineered test-time-training pipeline… test-time fine-tuning,
  augmentation ensembles, tokenizer dropout, and novel pretraining" (ARC Prize 2025 technical report).
- ARC-AGI-3 2026: #1 at 55.89. The Duck harness is Qwen 27B FP8 writing Python in a REPL with image+text
  observations (Duck harness post, 07-01).
- Their ARC-3 score went 18.8 → 45.3 → 55.9 between 09-23 and 10-03 (sibling ARC-3 history feed), the same
  window as their ARC-2 plateau at 83.

**Lab**
- Stated main focus: "Reasoning LLMs (RLVR, GRPO, SDPO)".
- Compute: 6× DGX B200, with 2× GB300 NVL72 expected (tufalabs.ai).
- Paper: "A Predictive Law for On-Policy Self-Distillation From World Feedback" (arXiv 2605.30070).
- Earlier: LADDER (arXiv 2503.00735) and Self-Rewarding Self-Improving (arXiv 2505.08827).
- No public ARC-AGI-2 kernels, HF models or commits. The 09-09 forks have no public commits.

**Approach**
- VERIFIED:
  - Qwen3.8-27B FP8 packaged for Kaggle before the first submission.
  - An LLM-writes-Python REPL harness exists in-house (Duck).
  - RLVR/GRPO is the lab's core focus, with B200 scale.
  - The RL/serving stacks were forked 09-09.
  - Every run uses the full 12 h.
- SPECULATIVE:
  - **Phase 1** (08-24 to 09-14, 32→50): stock Qwen3.8-27B FP8 with MTP on SGLang. Probably a Duck-style code
    harness verified on train pairs, plus sampling and voting. The ~41 on 08-29 matches ARC Prize's 42.4 for
    the stock model.
  - **Phase 2** (09-15 to 09-22, 50→83, four steps in a week): an RL- or self-distillation-tuned Qwen3.8-27B,
    i.e. GRPO with exact-match or train-pair rewards, trained on generated ARC environments (re-arc style), and
    probably iterated as checkpoints improved.
  - 83.06 → 83.61 is tuning.
  - Whether the 2025 TTT/AIRV pipeline is still inside is unknown.

### 3.2 rabbithole — #2, 80.56

**People (VERIFIED)**
- All three are on the L0 paper (arXiv 2506.23667) under "Lionrock AI Lab, China Merchants Research Institute of
  Advanced Technology" (Shenzhen; GitHub org `cmriat`), which works with SUSTech Statistics & Data Science.
- **Xie Zejian** (Kaggle Master; SUSTech research scholar; GitHub `fecet` per his Kaggle profile)
  - Papers:
    - L0: RLVR with code-as-action REPL agents
    - Orcust: stepwise-feedback RL for GUI agents
    - HSAP: sequence parallelism
    - "Pitfalls of Verbalized Confidence Priors for Calibrating Large Reasoning Models" (2026-09-26)
    - "Anytime-valid LLM leaderboards"
  - Kaggle LLM Science Exam: 19th ("SUSTech BDI"). AIMO3 test notebook (03-2026).
- **Zhuoyang "Cookize" Song**: CMRIAT, co-first author of L0, HSAP, BatchWeave.
- **Yuhua Ke**: L0 co-author and a PEFT-for-MLLMs study.
- Lab infra on GitHub:
  - `cmriat/l0`: 364 stars.
  - `Etha`: weight redistribution for disaggregated RL, pushed 2026-09-30.
  - July 2026 forks of FlashQLA, flash-linear-attention and DeepGEMM. Flash-linear-attention is the kernel
    family behind Qwen3.8's Gated DeltaNet layers.
- Their first ARC competition: none of the three is on the ARC 2024 or 2025 leaderboards.

**Forum**
- CPMP on 07-12: "2nd team has clearly moved beyond what could be done with knob fitting on our last year
  solution".
- 07-30: "2nd team now at 44%".
- 08-23: "2nd team made a big jump over 70%… I have no clue about what they do" (topic 724647).

**Approach**
- VERIFIED: an agentic RLVR lab with its own REPL-agent RL framework (L0), distributed RL infrastructure, GDN
  kernel forks and recent work on confidence calibration of reasoning models.
- SPECULATIVE:
  - The 07-09→07-11 jump (21.5 → 38.2) had no open Qwen release behind it, so it was their own method. Likely
    an RL- or TTT-trained small model, or a code-execution loop on Qwen3.6.
  - 08-23 (50 → 70) came 9 days after Qwen3.8-27B. That fits moving their RL/agent pipeline onto the 27B,
    i.e. L0-style code-as-action with RLVR.
  - Confidence calibration probably drives the choice of the 2 attempts.
  - 107 full-length submissions mean systematic sweeps.

### 3.3 Yi-Chia Chen (threerabbits) — #3, 77.22, solo, 15 subs

**Person**
- NTU/Waseda double-degree student; Kaggle Competitions Master (1 gold, 5 silver).
- Results:
  - **AIMO Proof Pilot winner** (Jun 2026, aimoprize.com/updates).
  - Eedi 3rd ("Waseda Pochi").
  - ARC Prize 2024: 26th (28.00).
  - ARC Prize 2025: 260th private.
  - ARC-AGI-3 2026: #2 (48.59).
- Correction to our brief: his Kaggle 32B GPTQ and DFlash draft models (2026-06-24) belong to the Proof Pilot
  entry. They are OLMo-3-32B on-policy distilled, served with SGLang + DFlash on one RTX PRO 6000 in a
  prove/verify/refine/select loop, not ARC.
- HF `ycchen`:
  - `gpt-oss-120b-dflash`
  - `Crystal-Math-Preview` (07-28)
  - Nothing after July.
- GitHub `ycchen-tw`:
  - **08-30: two SGLang patches for Qwen3.8.**
    - `perf/gdn-sparse-track-scatter` speeds up the GDN state commit after MTP verify by 8.5× in the
      all-invalid case, bitwise identical.
    - `fix/qsa-compact-page-tail` fixes NaN rows in Qwen sparse-attention paged decode.
  - Starred `jerber/arc-code` (Berman's code-harness for ARC-AGI-3) on 09-18.
  - Earlier work:
    - `agent-factory-3`: async LoRA RL on gpt-oss-120B with DFlash rollouts.
    - `sglang-dflash`.
- An ARC-3 forum participant (Tong Hui Kang) believed his ARC-3 edge is "a significantly better finetuned
  model" (ARC-3 topic 742935). Unverified.

**Approach**
- VERIFIED: he serves Qwen3.8 hybrid models in SGLang with MTP speculation, and his patches target exactly the
  slow and NaN paths you hit when doing so. He has OPD/RL and verify-refine-select loop experience.
- SPECULATIVE:
  - 09-06→09-15 (31 → 55): stock Qwen3.8-27B served fast (MTP, quantized, patched SGLang) at xhigh, plus
    verification or selection.
  - 10-04 (55 → 77): the result of his ARC-3 work becoming available to ARC-2 after Milestone 2. Either his
    own on-policy-distilled or RL-tuned Qwen3.8-27B, or a code-verify loop, or both.
  - 15 submissions overall → careful offline evaluation.

### 3.4 nvbanana — #4, 76.67

**People (VERIFIED)**
- **CPMP** (Jean-François Puget): NVIDIA Director of competitive ML and KGMON lead; Kaggle GM with 29 golds;
  NVARC co-author.
- **Darragh Hanley**: NVIDIA Senior LLM Technologist; Kaggle GM with 28 golds.
  - Won AIMO-2 with NemoSkills (34/50 on 4×L4 with TensorRT-LLM FP8 + ReDrafter speculative decoding;
    arXiv 2504.16891).
  - 2026 forks are inference-speed work: vllm-moe skip-softmax and sparse-KV, Model-Optimizer EAGLE for
    gpt-oss.
  - **NeMo-Skills branch `arc2-code-exec-dynamic-headers` (2026-05-07, "Add per-row code execution
    headers")**: per-task code headers prepended to sandboxed code execution during generation, i.e.
    large-scale tool-integrated ARC-AGI-2 generation.
- Ivan Sorokin is not on the team. He is on CPMP's ARC-3 team "NVARC3".

**ARC history**
- NVARC, ARC Prize 2025 winner, 24.03 private. Per the paper (github.com/1ytic/NVARC):
  - 103k synthetic puzzles from LLM-written summaries → mixed → input/output programs.
  - Qwen3-4B with a 16-token vocabulary, full fine-tune on 3.2M samples.
  - Per-task LoRA TTT (r=256).
  - Batched DFS decoding.
  - Rescoring by count + mean log-probability over 8 augmentations.
  - A TRM branch that added about 1 task.

**Forum (VERIFIED quotes, topics 704408, 729509, 724647, 745787)**
- "It is the same code as previous N submissions, with new model weights" (06-05).
- "I tried other recursive models but did not get better results than with TRM" (07-26).
- "Maybe we can reach the grand prize bar (85%). We did not think it was possible till now" (07-26).
- "We got 70+ before Qwen 3.8, and this model reshuffled everything" (10-04).
- Their time gating is per puzzle, and runs average about 10 h (topic 738313).
- The name nvbanana was inspired by "nanobanana".

**NVIDIA ARC data (VERIFIED, HF, posted 05-26 / 06-04)**
- **Nemotron-SFT-ARC-AGI-v1**
  - 304,491 successful runs over 72,980 problems, tagged `Nemotron_3_Ultra`.
  - Two blends:
    - wide: 67.5k records, about 35k mean output tokens
    - deep: 207.6k records, about 21k tokens
  - Each blend is split into reasoning/tools subsets; the small reasoning+tools file is 2.0 GB.
  - Teacher models: Kimi-K2.5 (45%), Qwen3-235B-Thinking (35%), DeepSeek-V3.2, Qwen3-Next and others.
  - Seeds: ARC-AGI-2 training, NVARC augmented puzzles, arc-dataset-collection; eval IDs blacklisted.
  - Tools:
    - `arc_python_executor`
    - `commit_solution`, gated on 100% train-pair pass
    - `explicit_solution_with_augmentations`
    - `arc_nlp_executor`
  - License per card text: CC BY 4.0. HF metadata says "pending legal review".
- **Nemotron-RL-ARC-AGI-v1**
  - Two subsets, each with 10k train and 514 validation rows:
    - `transductive`: boxed grid answer
    - `python_inductive`: `transform()` executed with a 30 s timeout
  - Binary exact-match reward via NeMo Gym.

**Approach**
- VERIFIED: NVARC lineage; same code with new weights through June; TRM tried; 70+ before Qwen3.8; NVIDIA
  built an ARC tool-agent dataset and RL environments; Darragh built ARC-AGI-2 code execution into
  NeMo-Skills.
- SPECULATIVE:
  - **39 → 72 (April to August)**: NVARC-style transduction + TTT, with models retrained on much larger and
    harder SDG, probably larger than 4B and/or RL-tuned, plus possibly a small inductive code channel.
  - **Since Qwen3.8 (74 → 76.7, faster runs)**: adding a 27B tool-using agent with a train-pair commit gate
    as a high-precision channel, while TTT supplies the fallback.
  - CPMP's "reshuffled everything" suggests they are still integrating it, so expect them to rise.

### 3.5 _hans (deepdreamer) — #5, 60.42, 9 subs

- VERIFIED (Kaggle profile API):
  - Tsinghua University student in Beijing; LinkedIn /in/hanssheng; joined Kaggle 2017.
  - Competitions Expert: 2 silver, 1 bronze, best rank 803.
  - No ARC 2024/2025 entries under this username.
  - ARC-AGI-3: rank 29–31 (33.00), with only 3 subs, all on 10-02 to 10-04.
- SPECULATIVE: an NVARC-type baseline (28–30) through September, then 46 → 60 on 10-02/10-03, the days after
  the ARC-3 Milestone 2 deadline. He appeared on the ARC-3 board at the same time, so he is probably running
  one Qwen3.8 serving and agent stack across both tracks. The ~60 sits about 18 points above plain xhigh, so
  there is a verification or selection layer, or a combination with NVARC. Only 9 subs → offline evaluation.

### 3.6 ALbert RUehlman — #6, 55.00, 5 subs

- VERIFIED: Kaggle profile says Student, University of Illinois Urbana-Champaign; LinkedIn /in/albert-ruehlman
  (Information Systems, Gies). Joined Kaggle 2023-12, Contributor tier, 3 competitions.
- No public notebooks, datasets, models, GitHub or HF. Not on ARC 2024/2025 or ARC-AGI-3.
- SPECULATIVE: 28 → 46 → 55 on 10-03/10-04, five submissions in total. Qwen3.8-27B xhigh plus a second
  component, built offline. This is a fresh entrant with no visible history, and probably has outside compute.

### 3.7 Dawid Kopiczko — #7, 50.97, 29 subs

- VERIFIED:
  - Dawid J. Kopiczko (dkopi.github.io; Twitter @dawkopi = his Kaggle username).
  - Author of VeRA (ICLR 2024), Bitune, and "What Layers When" (arXiv 2510.13876, layer skipping).
  - **"Data Repetition Beats Data Scaling in Long-CoT SFT"** (arXiv 2602.11149, v2 Aug 2026): 128 epochs on
    400 samples gave +12–26 points on AIME/GPQA, and token accuracy works as the stopping signal.
  - ARC Prize 2024: **8th public (36.00)**.
  - AIMO3 and the Nemotron reasoning challenge entered; ARC-AGI-3 5.55.
  - HF `dakopi` holds about 67 distilled "32b_think" trace datasets.
- SPECULATIVE: 35.6 → 42.6 → 51.0 on 10-04/10-05, consecutive days → Qwen3.8 xhigh, then an improvement.
  The two candidates are (a) a small-set, many-epoch SFT of the 27B on verified ARC long-CoT traces, which is
  his paper's recipe, or (b) layer-skipping or compute reduction to fit more tokens into 12 h.

### 3.8 Khaotic Sethesis — #8, 45.83, 150 subs

- **Kha Vo**: Kaggle GM (10 golds), Sydney.
  - Says he placed 6th of 1,400 in ARC Prize 2024 with Unsloth fine-tuning. I could not see him on the CLI
    leaderboard under his own name.
  - Santa 2025 3rd.
  - ARC 2025: "Interstellarc - Phase One", 127th.
  - Kaggle dataset "The big book of TARCs" and a visualization of all 1,120 tasks.
- **Seth Moudry**:
  - AIMO3 26th (43.5).
  - ARC 2024: 112th.
  - Notebooks: "ARC-AGI with HRM Model" and "AIMO2 Benchmarking vLLM for QwQ L4".
  - `aimo3-grpo`: Dr.GRPO with attention-only LoRA on gpt-oss-120b, 9% fewer tokens per attempt.
  - Opened forum topic 729509, "What's Nvbanana cooking?".
- SPECULATIVE: flat at 27–29 from May to September (NVARC tuning, 150 subs), then 45.8 on 10-01. That is
  Qwen3.8 xhigh tuned for token efficiency on L4, which is Seth's AIMO specialty.

### 3.9 Anil Thomas — #9, 43.06, 17 subs

- VERIFIED:
  - Kaggle GM (10 golds, best rank 2); NVIDIA (commits signed @nvidia.com); ex-Nervana and Luminide.
  - ARC Prize 2024: 27th (28.00).
  - Public NeMo-RL fork `anlthms/RL`, branches `async_arc*` and `arc6`:
    - An ARC-AGI-2 NeMo-Gym environment using NVARC data with eval-seed quarantine.
    - A proposer → executor "verifier-guided multi-turn" loop: a prose rule is applied to each train input
      and the diffs are fed back.
    - Async GRPO on Nemotron Nano v3 using 4×GB200.
  - Closeout on 09-05:
    - The Nano executor reached 18–21%.
    - SFT on Kimi traces and gold rationales made it worse (27/150 → 4/150) even though validation loss fell.
    - pass@16 any-correct was 34% versus a modal-consensus pick of 20.7%.
  - Commit `6823beafa9` (10-04): Qwen3.8-27B executor GRPO (TP4, 4 nodes, lr 1e-6, DAPO clip-higher,
    max_new_tokens 16384). Its config note says the 27B "solved 100/150 [executor split] at 16k output
    tokens… all 31 format failures were budget exhaustion inside the thinking block". This is the executor
    sub-task, not end-to-end ARC.
  - Forum 10-04 (topic 745787):
    - xhigh median about 64k tokens; "if you turn off thinking, the results are abysmal".
    - About 350 tok/s on 4×L4 FP8.
    - Back-of-envelope estimate of about 30 for pure 27B.
    - Teams above 45 are "doing something super-clever".
- SPECULATIVE: 43 is Qwen3.8 xhigh (≈ ARC Prize's 42.4) plus an NVARC fill. A GRPO-tuned 27B executor or
  proposer could land before the deadline.

### 3.10 Majkel1337 — #10, 43.06, 33 subs

- VERIFIED (GitHub Michal1337 ↔ Kaggle via an exact leaderboard-score match):
  - Michał Gromadzki: ML engineer at Samsung R&D Poland; PhD student at Warsaw University of Technology.
  - Pokémon TCG AI 12th of 6,807 (self-play PPO on 4×H200).
  - Nemotron reasoning challenge 21st.
  - Kaggriculture 17th (ended 09-30).
  - ARC-AGI-3 34th (32.97, starting 09-26).
  - His repos show Claude Code use.
- SPECULATIVE: flat at 29 from June until his other competitions ended, then 42.9 on 10-03. That is Qwen3.8
  xhigh with an NVARC fill, from the same stack he uses on ARC-3.

---

## 4. Cross-cutting patterns

1. **There are three bands, and the mechanisms differ.**
   - **42–46, "27B done right"**: Anil, Majkel, Khaotic, Dawid at 42.6. Stock Qwen3.8-27B at xhigh with
     enough throughput to give about one full attempt per output, plus an NVARC fill. Anil's own estimate and
     ARC Prize's 42.4 both point here.
   - **50–60, "27B + a second idea"**: _hans, ALbert, Dawid at 51. Few submissions, offline-validated, mostly
     appeared 10-02 to 10-05. Likely candidates:
     - verification of code against the train pairs
     - better selection or voting
     - budget forcing to fit more attempts
     - a light SFT
   - **76–84, trained systems**: all four teams own RL or SFT pipelines and cluster compute. nvbanana got to 70
     without Qwen3.8, through NVARC-scale transduction. Tufa and rabbithole show step changes days after
     tooling or model events, consistent with fine-tuning or RL of the 27B. Yi-Chia's 10-04 step follows a
     month of SGLang/MTP engineering.
2. **Tool use with a train-pair commit gate is the shared idea.**
   - NVIDIA's public SFT data is built around it (`commit_solution` accepts only 100% train-pair passes).
   - Darragh built code execution for ARC-2 into NeMo-Skills.
   - Tufa's in-house harness is a Python REPL.
   - rabbithole's L0 is a code-as-action RL agent.
   - Yi-Chia's last win was a verify/refine/select loop, and he starred Berman's code-harness.
   - Anil built a verifier-guided loop.
   - None of the top-4 is known to be doing pure transduction with the 27B.
3. **Serving engineering matters but does not explain the 75+ band on its own.**
   - Yi-Chia and Darragh are serving specialists.
   - The public forum's best pure-27B datapoint is about 33 (NguyenThanhNhan: one xhigh pass, forced commit
     at 49k, SGLang EAGLE/MTP + fp8 KV).
4. **Selection is a large hidden lever.** Evidence:
   - Anil: pass@16 34% vs consensus 20.7%.
   - NVARC: count + augmentation log-probability.
   - Our own holdout30: oracle 33/50 vs vote 26/50.
5. **Final-standings caveats.**
   - The public LB is 120 of 240 tasks, and CPMP notes the 85% bonus is judged on the private half.
   - 107–150-submission teams carry more public-LB selection risk than 5–15-submission teams.

---

## 5. Techniques to test in the remaining 4 weeks (ranked by expected points per GPU-day for us)

Hardware: one GH200 96 GB, one RTX 3090, Kaggle 4×L4 (submissions only; 1/day). Our current state: best 32.36;
direct 27B xhigh is 18–20/50 on holdout30 (union of 2 runs 24/50); ARCsmith agent is 16/50 in 3 h at c15 on the
GH200.

### 1. A code-verified agent channel with a train-pair commit gate, run first on every task

- **Evidence:**
  - NVIDIA SFT data tools.
  - Darragh's NeMo-Skills ARC-2 code-exec branch.
  - Tufa Duck/REPL.
  - rabbithole L0.
  - Yi-Chia verify loops.
  - The 2025 report calls refinement loops the dominant theme.
- **What to build:** answers that pass all train pairs go into attempt 1 with high precision. Fall back to
  direct xhigh or NVARC for the rest. Our ARCsmith already does this; the gap is throughput on L4.
- **Changes:**
  - Cap each code round with a thinking budget.
  - Commit early on a 100% train pass.
  - Use the commit gate as the selection signal.
- **Cost:** GH200 1–2 days to retune caps and concurrency on holdout30, then 1 Kaggle canary.
- **Expected:** this is the most-cited mechanism behind 50+.

### 2. LoRA-SFT the 27B on a small, filtered slice of `nvidia/Nemotron-SFT-ARC-AGI-v1` (reasoning+tools)

- **Data:**
  - The card states CC BY 4.0, which is compatible with open-sourcing.
  - Eval IDs are excluded, so our public-eval holdout30 stays clean, but re-check task-ID overlap.
  - The small reasoning+tools file is 2.0 GB. Download it to `/media/jcole75/8T/arc2026-data` after checking
    the mount.
- **Why:**
  - The traces are 21–35k tokens versus our 85k xhigh attempts, so this teaches both the tool protocol and
    shorter reasoning.
  - Kopiczko's paper says a few hundred to a few thousand examples × many epochs beats scale.
- **Risks:**
  - Anil saw SFT on Kimi traces hurt a Nano executor (27 → 4/150 while validation loss fell).
  - Mitigations: on-policy filter (keep traces whose tool calls our harness can replay), low LR, early stop on
    holdout30 solves rather than loss, and compare to the base at equal tokens.
- **Cost:**
  - GH200 LoRA on 27B at 16–32k sequence length, about 500–2,000 traces × 5–20 epochs ≈ 1–2 GPU-days.
  - Then 0.5 day of holdout30 evaluation.
  - Then a Kaggle dataset for the merged FP8 or NVFP4 weights; check quantization and MTP-head
    compatibility.

### 3. Thinking-budget control and early commit (budget forcing)

- **Evidence:**
  - Anil: every 27B format failure was budget exhaustion in thinking.
  - NguyenThanhNhan forces a commit at 49k.
  - Our 32% of attempts run past 98k.
- **Plan:** already queued on the GH200 (`thinking_token_budget` 49k/65k arms, `intel_20261005.md`). Extend it
  with DeepConf-style early abort and consensus stop.
- **Cost:** about 1 GH200-day.
- **Expected:** 1.3–2× more attempts per 12 h at a small per-attempt loss, i.e. a direct route into the 42–46
  band.

### 4. Selection: augmentation-likelihood rescoring and commit-gate priority

- **Evidence:** NVARC's count + mean log-probability over 8 augmentations; Anil's 34% vs 20.7%; our 33 vs 26.
- **Plan:** score 27B and agent candidates with NVARC-93k under 8–16 views (already proposed in
  `intel_20261005.md`), with train-pair-verified programs ranked first.
- **Cost:** under 1 GH200-day, offline on existing candidates.
- **Expected:** +2–5 points.

### 5. RFT / short GRPO of the 27B with exact-match reward, using `nvidia/Nemotron-RL-ARC-AGI-v1` prompts and our own verified traces

- **Evidence:**
  - Tufa's RL forks and step changes.
  - rabbithole's RLVR lab.
  - Anil's Qwen3.8-27B GRPO config: 16 generations × 32 prompts, lr 1e-6, no KL, clip-higher 0.28, 16k
    tokens.
- **On one GH200,** full GRPO of the 27B at 16k rollouts is slow (on the order of 10–20 steps/day). The
  practical variant is rejection-sampling fine-tuning: sample on the GH200, keep exact-match or
  train-pair-verified traces, SFT, repeat 1–2 rounds. Our `arcsmith_rft_prep_20260930.md` exists.
- **Cost:** 3–6 GH200-days per round.
- **Expected:** this is probably what separates 60 from 80, but it is the riskiest item for the time left.
  Start only after items 1–3 are in a submission.

### 6. Keep NVARC as a parallel fallback, as nvbanana does

- **Evidence:**
  - nvbanana reached 70+ on transduction + TTT + augmentation rescoring alone.
  - Our union NVARC ∪ direct = 23–24/50 vs 18–20.
- **Plan:** give NVARC a fixed slice (fast pass, about 1.5 h, or 1 GPU alongside a TP=2/TP=3 27B server) and
  never let it starve the 27B.
- **Cost:** a timing canary on Kaggle.

### 7. Throughput levers seen on top teams' stacks

- SGLang with MTP (EAGLE, 3 steps / 4 draft tokens), fp8_e4m3 KV and float32 mamba SSM. NguyenThanhNhan's
  config is public.
- Yi-Chia's GDN-after-MTP-verify patch: an 8.5× kernel speedup in the all-invalid case. Test whether it
  matters on L4 at our concurrency.
- Our `serving_study_20261004.md` already measured MTP-2 > MTP-3 > DFlash2 on L4 under KV pressure, and that KV
  capacity is binding.
- **Cost:** 1 vast 2×L4 day for the SGLang+patch arm.

### 8. Qwen3.8-Flash-Next as a faster decoder (exploratory)

- 125B total / 6B active + 51B offloadable n-gram embeddings. The ARC-3 Milestone 2 winners all run it.
  Sorokin's vLLM fork has Flash-Next fp8-KV work.
- On L4 the weight reads per token are far lower than the dense 27B's, but the expert weights need about 70 GB
  across 4 GPUs. ARC-AGI-2 accuracy is unknown, with no ARC Prize result.
- **Cost:** 1 GH200 holdout30 arm plus 1 Kaggle canary. Only worth it if it reaches at least 27B per-attempt
  accuracy.

Not recommended for the last month: new large-scale synthetic data generation or TRM pretraining. NVARC's TRM
added about 1 task, and CPMP found nothing better than TRM.

---

## 6. Sources

### Kaggle (public, anonymous API and pages)
- Leaderboard and team members: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard (API
  `competitions.LeaderboardService/GetLeaderboard`, competitionId 133469)
- Profiles (API `users.ProfileService/GetProfile`): https://www.kaggle.com/driessmit1 ,
  https://www.kaggle.com/pressman1 , https://www.kaggle.com/stefano1283 , https://www.kaggle.com/jeroencottaar ,
  https://www.kaggle.com/xiezejian , https://www.kaggle.com/threerabbits , https://www.kaggle.com/cpmpml ,
  https://www.kaggle.com/darraghdog , https://www.kaggle.com/deepdreamer , https://www.kaggle.com/albertruehlman ,
  https://www.kaggle.com/dawkopi , https://www.kaggle.com/khahuras , https://www.kaggle.com/sethmoudry ,
  https://www.kaggle.com/anlthms , https://www.kaggle.com/majkel1337
- Past leaderboards: https://www.kaggle.com/competitions/arc-prize-2025/leaderboard ,
  https://www.kaggle.com/competitions/arc-prize-2024/leaderboard ,
  https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard ,
  https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/leaderboard ,
  https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/leaderboard
- Forum topics (ARC-AGI-2): https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/724647 ,
  /729509 , /704408 , /738313 , /745787 , /735058 , /733930 , /743880 , /742796 , /745846 , /709522 , /743581
- ARC-3 topics: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801 , /744792 , /742935
- Dries Smit FP8 dataset: https://www.kaggle.com/datasets/driessmit1/qwen3-8-27b-fp8-hf-017b9c7a
- Jeroen Cottaar Santa 2025: https://www.kaggle.com/code/jeroencottaar/santa-2025-1st-place-solution
- Public notebooks: `kaggle kernels list --competition arc-prize-2026-arc-agi-2 --sort-by dateRun`

### Leaderboard history
- https://arc3.huikang.dev/leaderboard/?comp=arc2 (feed:
  https://tonghuikang--arc3-leaderboard-monitor-get-history.modal.run?comp=arc2)

### Tufa Labs
- https://tufalabs.ai/ , https://tufalabs.ai/team/ , https://tufalabs.ai/research/ ,
  https://tufalabs.ai/research/duck-harness/ , https://tufalabs.ai/research/orbit-wars/
- https://github.com/Tufalabs , https://github.com/Tufalabs/duck-harness
- https://driessmit.github.io/
- https://medium.com/@dries.epos/1st-place-in-the-arc-agi-3-agent-preview-competition-49263f6287db
- https://scholar.google.com/citations?user=lNz2ENAAAAAJ
- https://github.com/IsaiahPressman , https://github.com/stefanoviel , https://stefanoviel.com/ ,
  https://github.com/jcottaar/ariel2 , https://www.linkedin.com/in/jeroen-cottaar-78701114/
- https://arxiv.org/abs/2605.30070 , https://arxiv.org/abs/2503.00735 , https://arxiv.org/abs/2505.08827
- https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution
- ARC Prize 2025 technical report: https://arxiv.org/html/2601.10904v1

### rabbithole
- L0: https://arxiv.org/abs/2506.23667
- https://arxiv.org/abs/2606.30460 , https://arxiv.org/abs/2509.17917 , https://arxiv.org/abs/2609.32470 ,
  https://arxiv.org/abs/2609.32248 , https://arxiv.org/abs/2406.05130
- https://github.com/cmriat , https://github.com/Cookize

### Yi-Chia Chen
- https://aimoprize.com/updates/
- https://github.com/ycchen-tw/sglang/tree/perf/gdn-sparse-track-scatter ,
  https://github.com/ycchen-tw/sglang/tree/fix/qsa-compact-page-tail
- https://github.com/ycchen-tw/agent-factory-3 , https://github.com/llm-jp/experiments/issues/436
- https://www.eedi.com/news/from-wrong-answers-to-real-insights-how-we-used-a-kaggle-challenge-to-map-student-misconceptions
- DFlash: https://arxiv.org/abs/2602.06036 , https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2 ,
  https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/

### nvbanana / NVIDIA
- https://github.com/1ytic/NVARC (nvarc_2025.pdf)
- https://arcprize.org/blog/arc-prize-2025-results-analysis
- https://trelis.substack.com/p/nvarc-2025-arc-prize-winners
- https://developer.nvidia.com/blog/nvidia-kaggle-grandmasters-win-artificial-general-intelligence-competition/
- https://huggingface.co/datasets/nvidia/Nemotron-SFT-ARC-AGI-v1 ,
  https://huggingface.co/datasets/nvidia/Nemotron-RL-ARC-AGI-v1
- https://github.com/darraghdog/Skills/tree/arc2-code-exec-dynamic-headers
- https://arxiv.org/pdf/2504.16891 , https://x.com/NVIDIAAIDev/status/1910383538027061764
- https://x.com/GregKamradt/status/2049872125851529411
- https://github.com/1ytic/vllm/tree/codex/qwen-flash-next-fp8-kv-cache , https://arxiv.org/abs/2606.15007

### Ranks 5–10
- https://www.linkedin.com/in/hanssheng/ , https://www.linkedin.com/in/albert-ruehlman/
- https://dkopi.github.io , https://arxiv.org/abs/2602.11149 , https://arxiv.org/abs/2510.13876 ,
  https://github.com/dkopi/data-repetition
- https://khavo.ai/ , https://github.com/voanhkha , https://github.com/sethmoudry/aimo3-grpo
- https://github.com/anlthms/RL/pull/3 , https://github.com/anlthms/RL/tree/arc6 (commit 6823beafa9),
  https://github.com/anlthms/RL/tree/async_arc4 (commit 8319522d99)
- https://github.com/Michal1337 , https://github.com/Michal1337/pkmn-kaggle ,
  https://github.com/Michal1337/nemotron-kaggle , https://arxiv.org/abs/2601.20006

### Models and dates
- https://huggingface.co/Qwen/Qwen3.8-27B , https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- https://www.orcarouter.ai/blog/qwen-3-8-27b-release-date , https://epoch.ai/models/qwen-3-8-27b
- https://x.com/Alibaba_Qwen/status/2084100707423289643
- https://arcprize.org/results/alibaba-qwen3-8-27b , https://x.com/arcprize/status/2105751611570069908 ,
  https://x.com/arcprize/status/2105737436450201734
- https://arcprize.org/competitions/2026

## Addendum (main session, 2026-10-05 15:00 CDT): Flash-Next closed for ARC-2 on 4×L4
The ARC-3 session gave the GH200 serve recipe for `primitive-ai/Qwen3.8-Flash-Next-NVFP4` and its numbers:
- **Speed on one GH200:** ~290–320 aggregate tok/s at ≤8 sequences (MTP-3, 16 GiB of weights offloaded to host
  RAM, n-gram table in CPU RAM). Our 27B NVFP4 does ~700 tok/s at 16 streams on the same machine.
- **Fit on 4×L4:** ~79 GB of 4-bit non-n-gram weights at TP=4 leaves ~4 GB per GPU for KV, activations and
  graphs. That is about one 85k-token context, against ~30 concurrent streams for the 27B. The ~100 GB BF16
  n-gram table also needs host RAM.
- **Kernels:** native NVFP4/MXFP8 paths are SM100/SM120 only; the ARC-3 competition stack is SM120-only.
- **Accuracy:** no public ARC-AGI-2 number.

Verdict: not a throughput lever on our hardware. No GH200 test spent. Its RTX PRO 6000 speed (750–900 tok/s
at 10 streams) does not carry over to 4×L4.
