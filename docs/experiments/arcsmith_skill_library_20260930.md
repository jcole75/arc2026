# ARCsmith skill library: distillation and cross-model transfer test (2026-09-30)

User idea: give the agent reusable knowledge (Voyager-style skills, playbook,
worked examples) instead of solving each task from scratch. Earlier attempts
don't settle it:
- **Sept 13–14:** Hodel's arc-dsl offered as an *optional* module had zero
  uptake.
- **Aug 30:** WikiSkill was tested on a panel with a 7/8 baseline, so it had
  no headroom to show a gain.

## Library (distilled by Claude from the agent's own verified solvers)
- **Mined:** 397 distinct correct, train-verified solvers for 78 non-holdout
  tasks (38 ARC-2 training, 40 public eval) from `eval_out` records, in
  `work/skill_library_20260930/mined_solvers.json`.
- **Distilled** by 4 parallel agents, then merged:
  `work/skill_library_20260930/merged/`
  - `arc_skills.py`: 80 pure-Python helpers with a self-test.
  - `rewrites.py`: 47 of 47 solver rewrites reproduce all train outputs.
  - `API.md` (~2k tokens) and `PLAYBOOK.md` (685 words).
  - `examples.json` (47 worked examples) and `retrieval.py`.
- **Caveats:** retrieval is weak with 47 examples. Some mined solvers were
  written for rotated views, so the examples use the verified rewrites.

## Transfer test (label-free harness, scored host-side)
- **Panel:** holdout30. Each task folder has `task.json` (no test outputs) and
  `check.py` (train-pair check that writes `predictions.json`).
- **Arms:**
  - base: prompt only.
  - skills: adds the library, API, playbook and 3 retrieved examples, with
    instructions to read them first.
- **Solvers:**
  - Claude Haiku 4.5 (subagents)
  - codex gpt-5.6-sol at low reasoning effort
  - grok-4.7-build-fast
  - agy gemini-3.6-flash-low
  - 15-min cap per task
- **Files:** runs in
  `scratchpad/haiku_transfer/runs/<family>/<arm>/<task>`, scorer
  `scratchpad/haiku_transfer/score.py`.
- **Results so far** (paired tasks, i.e. both arms produced predictions; scored host-side):

| Solver | Paired tasks | Base outputs / task-macro | Skills outputs / task-macro | Gained / lost tasks |
|---|---:|---|---|---|
| codex gpt-5.6-sol low | 30 | 26 / 16.17 | 26 / 16.67 | +3 / −3 |
| grok-4.7-build-fast | 21 | 29 / 20.0 | 26 / 18.0 | +0 / −2 |
| Haiku 4.5 | 30 | 0 / 0 | 2 / 1.5 | +2 / −0 |
| agy gemini-3.6-flash-low | 0 | (base 17 tasks: 10/50) | pending (quota reset) | — |

- **Tokens:** codex used a median of about 33.5k tokens per task in base and
  about 34k with skills, so no saving.
- **Train-pass counts:** codex 29 → 25. The library didn't reduce overfitting.
- **Haiku** passed all train pairs on 13 base tasks but got 0 test outputs,
  which is severe overfitting.
- **Contamination caveat:** codex and grok score 50–70% on holdout30,
  versus about 18% for the 27B agent. They may have seen the public eval
  tasks.
- **Run failures:**
  - grok: 8 skills runs failed with HTTP 402 (quota).
  - agy: quota exhausted; rerun scheduled.
  - claude -p: no credits, so Haiku ran as subagents.
  - An edit to the running shared runner crashed drivers mid-run; fixed with
    a frozen copy.
- **Interim conclusion:** the distilled library (80 helpers, playbook, 3
  retrieved examples from a 47-example pool) does not improve strong solvers
  and helps a weak solver only marginally. Likely limits: a small, weakly
  retrieved example pool, and little headroom on possibly-seen tasks.

## RAT-style retrieval of programs (2026-09-30)

Idea (user): retrieve similar tasks with the 2025 RAT encoder and surface the programs attached to
them. Program-carrying corpora: ARC-GEN generators (`/home/jcole75/arc-gen`, 900 tasks: ARC-1
training + 891/1000 ARC-2 training), RE-ARC verifiers (400, Hodel DSL), BARC seeds (160, readable
numpy solvers with concepts/description). Seek64 NeurIPS-2025 code-golf solutions (400 ARC-1) exist
in `projects/neurogolf2026/external` but are golfed and unreadable, so they are not used.

Retrieval quality (`scripts/rat_retrieval_check.py`, `scripts/rat_concept_check.py`;
results in `work/rat_retrieval_check/*`). Embedding = mean-pooled encoder states, cosine.

| test | CodeT5-large layerdo (RAT) | T5Gemma2 1B-1B longmix step1537500 | chance |
|---|---|---|---|
| RE-ARC k=4: leave-one-out same generator top-1 | 68.4% | 86.4% | 0.2% |
| ARC-1 original -> RE-ARC generator top-1 / top-5 | 51.3 / 74.8% | 40.3 / 64.0% | 0.25% |
| ARC-GEN k=4: leave-one-out top-1 | 98.3% | 97.3% | 0.08% |
| ARC-2 training original -> ARC-GEN generator top-1 | 98.4% | 97.3% | 0.11% |
| ConceptARC leave-one-out same concept top-1 / top-5-any | 49.4 / 76.7% | 52.8 / 74.4% | 5.7% |

ARC-GEN numbers measure near-duplicate matching (its generators reproduce the originals'
distribution), not skill similarity. ConceptARC (concept shared with a *different* task) is the
relevant proxy for novel ARC-2 tasks: both encoders roughly 50% top-1 against 5.7% chance, i.e. tied.
CodeT5 is about 5x faster, so the index uses CodeT5.
ARC-GEN note: some generators loop forever on unlucky samples; the corpus build uses a 2 s alarm per call.

Index (`scripts/build_skill_retrieval.py`, output `work/skill_retrieval_arc2eval/`): 900 skills,
4,500 items (original + 4 ARC-GEN samples each); skill score = max cosine over its items; top-3 per
query rendered to RETRIEVED.md. For the ARC-2 eval tasks, top-1 cosine is 0.70/0.84/0.91 (5th/50th/95th
percentile). Most neighbours are ARC-2-training tasks with only an ARC-GEN generator (BARC/RE-ARC
cover ARC-1 training ids). There is mild hubness: 5b37cb25 appears in 20 of 120 top-3 lists.

### Transfer test: retrieved programs (codex gpt-5.6-sol low, holdout30, 2 replicates)

| arm | rep1 outputs / macro | rep2 outputs / macro | tokens (rep1) |
|---|---|---|---|
| base | 26 / 16.17 | 25 / 15.83 | 993k |
| retrieved (top-3 RETRIEVED.md) | 28 / 17.00 | 23 / 14.33 | 1.06M |

- **Mean effect: none.** Both arms total 51 outputs over the two replicates.
- **Per-task effect is consistent:**
  - Retrieval solves 16b78196 and 2d0172a1 in 2/2 runs; base never solves them.
  - Retrieval hurts 36a08778 (2 -> 1) and 7b0280bc (1 -> 0) in both runs, i.e. a distracting neighbour.
- **Pass@2 unions (two runs pooled per task):**

  | pooled runs | outputs | macro |
  |---|---|---|
  | base + base | 29 | 17.67 |
  | retrieved + retrieved | 30 | 18.50 |
  | base + retrieved (mean of 4 pairings) | 31.0 | 19.4 |

  A retrieval-conditioned attempt works as a diversity source (about +2 outputs over a second plain attempt), not as uplift.
- **Where it could apply:** ARCsmith parallel sessions or the second attempt (for example, give 1 of 2 sessions RETRIEVED.md). It does not transfer to NVARC: NVARC was already trained with the ARC-GEN addon, so neighbour-augmented TTT would mostly repeat pretraining data.
