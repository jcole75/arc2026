# C5 Codex teacher pilot — 2026-10-10

**Complete: 44 / 50 verified targets (88%).** All 50 programs reproduce every
training pair exactly; all predicted test grids are exact on 44 tasks. The delivered
cost is **2,549.86 generated tokens per verified target**, including
preparatory calls and repairs. Calls used the existing ChatGPT login; no paid API key,
cloud instance, GPU job, Kaggle kernel push, or submission was used. All times are US Central.

Canonical artifacts: `/media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50/`.
The parent `DELIVERY.json` points here. Parent-level run artifacts preserve the
preparatory cohort and are not the final training export. Scripts are in `scripts/teacher/`.

## Selection and exclusion

Read-only source: `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/rft_traces_arc2train_xhigh_a1_gh200_20261005`.
Regrading the saved submission reproduced **893 correct / 1,076 first-output records**,
with 183 unsuccessful outputs across 173 tasks. Twelve records across 11 tasks are
HTTP 400 errors. They were excluded from teacher eligibility: the completed responses
are **893 correct / 1,064 outputs**, leaving **171 wrong outputs in 162 tasks**.

Rank completed-failure tasks by ascending SHA256 of canonical
`{"seed":20261010,"task":task_id}`; take the first **50 tasks / 55 test outputs / 158 training pairs**.
No difficulty or teacher-score filter is used. The final panel has no missing source
trace files. Each wrong source output has a trace, record, and prediction hash.
All 120 evaluation task IDs are excluded, with an empty intersection. Evaluation
solutions were never opened. This measures recovery on training-split failures.

| Frozen item | SHA256 |
|---|---|
| Final panel file | `c30da7798d63f0ab59f7dfd90d43b5f272157fed89aa99f4f9c472412ad622c9` |
| Final ordered 50-task ID list | `eaf8f2562b07471ace6b2175bd8e88b7c431beb7f19a6511eeb949624fccfaa2` |
| Completed-failure ID list (162 tasks) | `3f4118c96e625c8e53ba739bddb00de388b067f304159a7553c124a2c8dea08b` |
| Training challenges file | `779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5` |
| Training solutions file | `9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9` |
| Source records file | `0a1381b10d35fc5d7e3bbf1110c23b8df90419ad00ff43f6c26a47791cd2445a` |
| Source submission file | `4cb30e52f0d5b2872a34cf80e465ef02f9baa550e693b5d5df9d896dfa394000` |
| Excluded evaluation ID list | `de177061609276f360f78795a498f7105922bd672581eb629d64ddbe19cf020f` |

File hashes use raw bytes. Hashes of task content, ID lists, programs, explanations,
and predictions use canonical JSON: sorted keys, compact separators, UTF-8.
All individual hashes and original wrong-output indices are in `manifest.json`.

The initial cohort included five missing trace files in four selected tasks:
`b9630600`, `05a7bcf2`, `b74ca5d1`, `f3b10344`. Their records show HTTP 400 errors and
zero model execution time. Before any gold host grading, eligibility was corrected
to completed responses. The same hash order retained 46 identical, ungraded candidates
and added `83302e8f`, `8fbca751`, `4ff4c9da`, `85c4e7cd`. This correction used only
source-run metadata, never teacher results. All 54 teacher tasks and 65 unique turns,
including the four excluded preparatory tasks, are included in end-to-end cost.

## Teacher and host protocol

Teacher: **gpt-6.1-sol, low effort, Codex CLI 0.162.1**. The first prompt uses the
promptopt `efficient` paragraph, spaced JSON, and a standalone explanation /
Python `transform(grid)` / predicted-grid response contract. Further test inputs
are chained. There is no second-guess turn. At most one training-only repair is
allowed. The final cohort used **50 first turns, 3 repairs, and 5 chain turns**.
The ungraded reuse did not make any new model calls for its 46 tasks.

Generation reads only the frozen panel's demonstrations and unlabeled test inputs.
It never opens host solutions or student traces. Each task has an empty working
directory and a separate local Codex home linked to the user's ChatGPT login.
User configuration is ignored; API-key variables are removed; shell, browser,
apps, skill search, code mode, computer use, image generation, and sleep tools are
disabled. Every turn is checked for tool events. All 50 final candidates passed
isolation/completion checks, with zero tool events and complete usage receipts.

Host grading begins only after generation is sealed. Candidate Python runs in
Bubblewrap without repository, home, dataset, or network access, with CPU/memory/time
limits. It reproduces every demonstration, preserves inputs, and repeats deterministically.
The host separately checks all training-split query labels and agreement between
program execution and the teacher's predicted grids. No gold-based repair, replacement,
or teacher call occurred after grading. Raw candidates and their hashes remain frozen.

Three explanation color aliases were normalized with a fixed ARC palette, using
only their explicit integer labels: `891232d6` and `1478ab18` change `blue (8)` to
`azure (8)`; `6d1d5c90` changes `gray cells (6)` to `magenta cells (6)`. Original text,
normalization edits, and both explanation hashes are preserved. Programs and predictions
are unchanged by this export operation.

## Results

| Check | Result |
|---|---:|
| Exact demonstration programs | 50 / 50 tasks; 158 / 158 pairs |
| Demonstration pass without repair | 47 / 50 tasks |
| Exact teacher test predictions | 44 / 50 tasks; 49 / 55 outputs |
| Exact frozen programs on test inputs (diagnostic) | 47 / 50 tasks; 52 / 55 outputs |
| Program and teacher-grid agreement | 47 / 50 tasks |
| **All acceptance checks passed** | **44 / 50 targets; 140 training pairs; 48 test outputs** |
| Rejected targets preserved | 6 |
| Original-student-premise / standalone audit | 20 / 20 passed |

Three rejections have correct programs and incorrect directly generated grids:
`e39e9282`, `7d419a02`, `6165ea8f` (its second query). Three have a wrong generalized
rule despite perfect demonstration fit: `dc46ea44`, `963c33f8`, `8fbca751`.
The strict yield stays 44, and all six remain in `audited_targets.jsonl` with separate
checks; only the 44 accepted rows appear in `verified_targets.jsonl`.

The first 20 final-cohort rule/program pairs were manually reviewed before gold
scoring for standalone references, missing premises, truncation, and full-grid lookup
tables. Four additional accepted programs were reviewed to cover the first 20 verified
targets. Remaining available explanations were read, and the literal-grid AST scan
found no fixture grids. `audit.py` then compared these 20 accepted targets with the
hash-matched original student prompt premises, exporting neither wrong answers nor
student reasoning. Its 20 / 20 checks passed at 2026-10-10T21:54:39-05:00. C1 must still choose
its training representation and perform its adapter/likelihood and task-disjoint pilot checks.

## Cost and timing

**Corrected accounting:** CLI `turn.completed.usage` is cumulative over the thread,
including resumed turns. Costs use differences between successive counters and
include all internal model requests in the first turn. Reused turns are deduplicated
by thread, prompt hash, and start time. `host/cost_ledger.jsonl` keeps each raw cumulative
counter beside its incremental cost. All 54 final session `token_count` receipts were
independently compared with the ledger and matched exactly.

Concrete check: `14754a24` has 1,851 output tokens after its first turn and 3,196
cumulative tokens after repair. Repair cost is 1,345, and the task costs 3,196,
rather than the incorrect sum 5,047. The provisional end-to-end figure 141,666
was corrected to **112,194 generated tokens**; the earlier 3,219.68-per-target figure
was corrected to **2,549.86**. No grading outcome changed. Promptopt's sums of resumed
or forked raw counters should receive a separate cost audit; no eval120 run or
upstream promptopt result was modified here.

| Tokens | Final 50-task cohort | End-to-end, including preparation |
|---|---:|---:|
| Input, including cache hits | 1,375,170 | 1,730,244 |
| Cached input | 777,856 | 989,568 |
| Uncached input | 597,314 | 740,676 |
| Cache-write input | 0 | 0 |
| Generated output, including reasoning | 90,314 | 112,194 |
| Reasoning portion of output | 25,910 | 30,400 |

Per verified target: **2,549.86 generated tokens end-to-end**;
**2,052.59** for the final cohort alone;
**41,873.59** input-plus-output tokens including cache hits;
**19,383.41** uncached-input-plus-output tokens. Incremental paid API spend is $0;
GPU time is 0 seconds. Existing subscription use is counted in tokens, not assigned an API dollar price.

Preparatory generation: 2026-10-10T21:34:06-05:00 to 2026-10-10T21:41:15-05:00 (429 seconds).
Replacement generation: 2026-10-10T21:42:40-05:00 to 2026-10-10T21:43:55-05:00 (75 seconds).
Start-to-final-generation wall time, including the gap, is 589 seconds (9 min 49 s).
First host grading completed at 21:44:25 CT; program-test diagnostics and corrected
cost accounting were added without teacher calls. Final host summary: 2026-10-10T21:52:59-05:00.
Delivery verification: 2026-10-10T21:57:41-05:00.

## Reproducible commands

Executed from `/home/jcole75/arc2026` on `dev`. Writes outside the workspace used
explicitly authorized external-volume access. The initial sandbox mount view was
read-only; the actual 8T mount and write probe succeeded at 21:27:58 CT.

```bash
git status --short --branch
TZ=America/Chicago date -Is
findmnt -T /media/jcole75/8T/arc2026-runs
codex --version
codex login status
bwrap --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --proc /proc --dev /dev --unshare-all --die-with-parent /usr/bin/python3 -I -c 'print("sandbox_ok")'
mkdir -p /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
# Retry the same initial panel from its saved read-only snapshot after marking missing traces.
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 --snapshot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/host/source_snapshot.json
python3 scripts/teacher/generate.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 --concurrency 6 --max-repairs 1 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/generation.log 2>&1
# Final completed-response cohort, using the same snapshot and rank order.
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --snapshot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/host/source_snapshot.json
python3 scripts/teacher/generate.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --reuse-from /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 --concurrency 6 --max-repairs 1 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50/generation.log 2>&1
python3 scripts/teacher/grade.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --preparatory-out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50/grading.log 2>&1
python3 scripts/teacher/audit.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50/standalone_audit.log 2>&1
python3 scripts/teacher/test_teacher.py
python3 -m py_compile scripts/teacher/*.py
git diff --check -- scripts/teacher docs/experiments/teacher_pilot_20261010.md
```

The first two preparation commands used the archived initial implementation. Current
`prepare.py` excludes transport errors from its first selection and refuses to replace
a frozen manifest. Grade/audit were refreshed after diagnostics and corrected cost
metadata; generation was never repeated after label exposure. Host side scripts issue
`ssh -o BatchMode=yes -o ConnectTimeout=15 ubuntu@192.222.56.189 'python3 -'` with
read-only export code. Source hashes and export code are in `prepare.py` / `audit.py`.
Every actual model command, prompt hash, event stream, response, and raw usage counter
is preserved under `turns/`; model/effort, 600-second per-turn timeout, tool flags,
script hashes, CLI version, and reuse provenance are in `generation_settings.json`.

Verification: **7 focused tests passed** (selection/exclusion, program/grid agreement,
immutability/determinism, feedback/I/O rejection, runtime isolation, palette aliases,
cumulative usage). Syntax compilation and whitespace checks passed. Final delivery QA
validated JSONL counts and hashes, all 158 demonstration checks, evaluation exclusion,
20 audited target hashes, and the 65-turn / 54-thread cost ledger. No GPU was used,
so no schedule START/FINISH entries or GPU lock were needed. GH200 access remained
read-only; no schedule, reservation, service, container, or ARC-3 path was modified.
No Hugging Face or Kaggle credential was copied remotely. Outputs are outside git.

## Per-task results

Train reports exact demonstration pairs; test reports exact directly predicted outputs.
All token columns are incremental costs, including that task's repairs and chain turns.
Full per-pair errors, program-test exactness, and field hashes are in the manifest.

| Task | Train | Test | Program/grid agree | Verified | Output tokens | Input tokens | Cached input |
|---|---:|---:|---|---|---:|---:|---:|
| `a2d730bd` | 3/3 | 1/1 | pass | pass | 3,298 | 41,625 | 31,232 |
| `44d8ac46` | 4/4 | 1/1 | pass | pass | 813 | 15,703 | 0 |
| `e39e9282` | 3/3 | 0/1 | fail | fail | 1,776 | 29,944 | 14,720 |
| `25d487eb` | 3/3 | 1/1 | pass | pass | 892 | 15,173 | 0 |
| `5a5a2103` | 2/2 | 1/1 | pass | pass | 1,737 | 17,479 | 10,880 |
| `891232d6` | 4/4 | 1/1 | pass | pass | 3,278 | 51,863 | 25,472 |
| `1478ab18` | 3/3 | 1/1 | pass | pass | 872 | 14,236 | 0 |
| `d364b489` | 2/2 | 1/1 | pass | pass | 671 | 14,378 | 10,880 |
| `dc46ea44` | 3/3 | 0/1 | pass | fail | 931 | 15,433 | 10,880 |
| `6c434453` | 2/2 | 1/1 | pass | pass | 553 | 14,380 | 0 |
| `c92b942c` | 4/4 | 1/1 | pass | pass | 688 | 14,911 | 10,880 |
| `7d419a02` | 3/3 | 0/1 | fail | fail | 2,366 | 38,908 | 29,952 |
| `963c33f8` | 3/3 | 0/1 | pass | fail | 5,911 | 40,909 | 28,672 |
| `ce602527` | 4/4 | 1/1 | pass | pass | 1,286 | 17,657 | 0 |
| `73ccf9c2` | 3/3 | 1/1 | pass | pass | 711 | 18,671 | 0 |
| `bf32578f` | 3/3 | 1/1 | pass | pass | 770 | 14,116 | 10,880 |
| `696d4842` | 3/3 | 1/1 | pass | pass | 1,724 | 24,292 | 10,880 |
| `b20f7c8b` | 3/3 | 1/1 | pass | pass | 2,445 | 21,212 | 10,880 |
| `4258a5f9` | 2/2 | 1/1 | pass | pass | 513 | 14,099 | 10,880 |
| `a09f6c25` | 3/3 | 2/2 | pass | pass | 4,126 | 69,355 | 53,760 |
| `855e0971` | 4/4 | 1/1 | pass | pass | 969 | 18,901 | 0 |
| `98c475bf` | 4/4 | 1/1 | pass | pass | 1,860 | 23,704 | 10,880 |
| `b1fc8b8e` | 5/5 | 2/2 | pass | pass | 1,243 | 29,189 | 13,824 |
| `af726779` | 3/3 | 3/3 | pass | pass | 2,075 | 55,296 | 34,944 |
| `d017b73f` | 4/4 | 1/1 | pass | pass | 1,047 | 13,669 | 10,880 |
| `256b0a75` | 3/3 | 1/1 | pass | pass | 3,054 | 48,948 | 34,816 |
| `1190bc91` | 3/3 | 1/1 | pass | pass | 1,919 | 14,380 | 10,880 |
| `18419cfa` | 3/3 | 1/1 | pass | pass | 2,399 | 21,328 | 10,880 |
| `d56f2372` | 3/3 | 1/1 | pass | pass | 554 | 17,770 | 0 |
| `b7249182` | 3/3 | 1/1 | pass | pass | 918 | 16,103 | 10,880 |
| `14754a24` | 4/4 | 1/1 | pass | pass | 3,196 | 70,191 | 51,840 |
| `e2092e0c` | 3/3 | 1/1 | pass | pass | 1,567 | 17,619 | 10,880 |
| `97c75046` | 3/3 | 1/1 | pass | pass | 1,808 | 14,596 | 10,880 |
| `cad67732` | 3/3 | 1/1 | pass | pass | 1,729 | 30,418 | 25,728 |
| `50c07299` | 3/3 | 1/1 | pass | pass | 827 | 18,268 | 0 |
| `ac3e2b04` | 4/4 | 1/1 | pass | pass | 1,282 | 17,658 | 0 |
| `551d5bf1` | 2/2 | 1/1 | pass | pass | 2,386 | 45,442 | 33,280 |
| `6165ea8f` | 3/3 | 1/2 | fail | fail | 3,515 | 65,049 | 51,328 |
| `db7260a4` | 5/5 | 1/1 | pass | pass | 1,167 | 16,216 | 10,880 |
| `1e5d6875` | 2/2 | 1/1 | pass | pass | 2,626 | 29,343 | 25,088 |
| `94133066` | 3/3 | 1/1 | pass | pass | 1,439 | 39,981 | 30,464 |
| `8e301a54` | 3/3 | 1/1 | pass | pass | 671 | 14,994 | 10,880 |
| `95a58926` | 3/3 | 1/1 | pass | pass | 1,501 | 21,322 | 10,880 |
| `3ad05f52` | 3/3 | 1/1 | pass | pass | 3,837 | 26,886 | 10,880 |
| `6d1d5c90` | 3/3 | 1/1 | pass | pass | 384 | 13,726 | 0 |
| `d749d46f` | 3/3 | 1/1 | pass | pass | 1,729 | 31,370 | 15,232 |
| `83302e8f` | 3/3 | 1/1 | pass | pass | 2,845 | 49,460 | 24,448 |
| `8fbca751` | 3/3 | 0/1 | pass | fail | 2,033 | 29,814 | 24,832 |
| `4ff4c9da` | 3/3 | 1/1 | pass | pass | 3,785 | 44,710 | 21,504 |
| `85c4e7cd` | 4/4 | 1/1 | pass | pass | 588 | 14,475 | 0 |

## Delivery and recommendation

**Go:** 44 verified targets exceed the required 20 / 50 threshold. Use only
`verified_targets.jsonl` for C1. The 20-row original-premise/standalone audit is saved;
C1's adapter overfit, applied-logprob, and task-disjoint validation remain its next checks.
The full completed-failure set has 162 tasks, with **112 remaining** beyond this pilot;
expansion is eligible and recommended. Full expansion was not launched by this 50-task
pilot. Keep the twelve transport errors in a separate source-run repair queue.

For a future ungraded expansion, execute each demonstration-verified frozen program
to construct its test predictions before opening gold labels. This addresses the three
observed direct-grid construction failures without a gold-feedback loop. The existing
50-task pilot remains frozen at its strict 44-target yield.

| Artifact | Rows / role | SHA256 |
|---|---|---|
| `audited_targets.jsonl` | 50 audited attempts | `5f2f3241d3d2f8aa376aa80dd6a931e53feae03c5c1d89aeb4cea05daa328c19` |
| `verified_targets.jsonl` | 44 verified targets | `ff86b727d667c8cea438d95a1cd4b0ed89b79b1150099de004e1f5e3192f5729` |
| `host/grades.jsonl` | 50 independent grades | `e65b521bffe55686e56e06dd574915d0681adf70d7ad0b79d5ffb76a7bb93c77` |

`manifest.json` has IDs, split, source/dataset/field hashes, both required checks,
additional integrity checks, and per-task token costs. `summary.json`, `COMPLETE.json`,
`host/cost_ledger.jsonl`, `host/standalone_audit20.json`, and `host/delivery_qa.json`
provide completion and audit receipts. Raw model outputs and run files are not in git.

The initial staged C5 implementation was captured by concurrent shared-checkout
commit `b706550e` (C2 documentation) before its C5 commit command ran. No unrelated
work was reverted. Subsequent scoped commits: `7257f1f0` (completed-response cohort /
all-call costs), `3820b685` (raw explanation preservation / palette normalization),
and the final C5 completion commit. Explicit-path `git commit --only` preserves
concurrent staging; no push was performed.
