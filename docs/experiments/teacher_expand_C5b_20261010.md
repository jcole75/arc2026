# C5b teacher expansion — 2026-10-10

**Complete: 103/112 new verified targets (91.96%); 147/162 merged targets
(90.74%).** C1 receives 459 demonstration pairs and 170 verified test outputs
across 147 task-level rows. Expansion cost: **235,905 generated tokens**, or
**2,290.34 per new verified target**. Incremental paid API spend: **$0**; GPU
time: **0 seconds**. No training was run. All times are US Central.

Canonical C1 delivery:
[/media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/all_verified_targets.jsonl](/media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/all_verified_targets.jsonl).
The parent DELIVERY.json points to this export. all_verified_manifest.json
contains row hashes and provenance. expand112/ contains its own manifest,
every task's checks and token costs, raw responses, and verified_targets.jsonl.
The original pilot50/ remains unchanged.

## Selection and protocol

The exact 50-task pilot prefix was removed from the seed-20261010 SHA-256 ranking
of 162 completed-response training failures. Every remaining **112 tasks / 346
demonstration pairs / 134 test inputs** was selected, with no missing source traces.
Source snapshot, dataset hashes, eligibility, and ranking match C5. The source
has 893 correct/1,064 completed first outputs, 171 wrong outputs in 162 tasks,
and 12 transport-error records excluded. All 120 evaluation IDs remain excluded,
with an empty intersection; evaluation solutions were never opened.

| Frozen item | SHA-256 |
|---|---|
| Ordered expansion IDs | 98dea1b2bae65f409ca877361325bbc6fcfc47f5b592c252654e778ad888760b |
| Expansion panel file | bfa0d97e5655858d07a5c9070b036d36cbbebaddae7a134293bd5b4fc469beda |
| Eligible completed-failure IDs, sorted | 3f4118c96e625c8e53ba739bddb00de388b067f304159a7553c124a2c8dea08b |
| Excluded eval120 IDs, sorted | de177061609276f360f78795a498f7105922bd672581eb629d64ddbe19cf020f |
| Source snapshot file | 00e0a152971ec509c00c1c36eb954ccff562a981bf9aa692c73c92ef70dd22a5 |

Teacher: **gpt-6.1-sol / low / Codex CLI 0.162.1**, efficient prompt, existing
ChatGPT login, tool-free JSON, separate empty working directories, and chained
additional test inputs. API-key variables are removed and user configuration is
ignored. Bubblewrap host execution exposes no repository, home, dataset, or network.

A shared budget of **at most two retries per task** covers demonstration, format,
static-integrity, and label-free program/predicted-grid checks. There were
**112 first turns + 17 demonstration repairs + 22 chain turns = 151 turns**.
Fourteen tasks retried: 11 used one retry, three used both; 13 recovered and
e5062a87 exhausted the budget. No agreement repair was needed. All predictions
remain directly generated; none were substituted from programs or gold labels.
Candidates were sealed before grading, and a grading-start receipt permanently
blocks subsequent generation. No teacher call or gold-based repair occurred
after host test grading.

## Yield and remaining failures

| Check | Expansion | Frozen pilot | Merged |
|---|---:|---:|---:|
| Verified task-level targets | **103/112** | **44/50** | **147/162** |
| Exact demonstration programs | 111/112 | 50/50 | 161/162 |
| Exact demonstration pairs | 345/346 | 158/158 | 503/504 |
| Exact directly predicted test outputs | 123/134 | 49/55 | 172/189 |
| Exact program test outputs | 123/134 | 52/55 | 175/189 |
| Program/grid agreement, tasks | 111/112 | 47/50 | 158/162 |
| Demonstration pass without repair | 98/112 | 47/50 | 145/162 |
| Demonstration pairs in accepted rows | 319 | 140 | 459 |
| Test outputs in accepted rows | 122 | 48 | 170 |

Whole-task acceptance excludes partial successes: f18ec8cc passes query 0 but
fails query 1, so neither query becomes a target. All 162 pass/fail records are
preserved in all_task_results.jsonl. Fifteen tasks still lack a verified target:

| Failure category | Expansion | Pilot | Tasks |
|---|---:|---:|---|
| Demonstration fit | 1 | 0 | e5062a87: demonstration index 1 fails after both retries |
| Wrong generalized rule despite demonstration fit | 8 | 3 | Expansion: 52df9849, a6953f00, 0d87d2a6, f8cc533f, 25094a63, 9aec4887, 85fa5666, f18ec8cc. Pilot: dc46ea44, 963c33f8, 8fbca751 |
| Correct program, incorrect directly generated grid | 0 | 3 | Pilot: e39e9282, 7d419a02, 6165ea8f |

The last category contains solved programs with invalid target grids; the pilot
retains its strict 44-target yield. Expansion had **zero tool events, generation
errors, or usage-receipt gaps**.

## Cost and timing

Costs use differences of thread-cumulative CLI counters, including internal
requests and resumes. The combined **216-turn** ledger independently matched
**all 166 final session token_count receipts**, including pilot preparation once.

| Tokens | Expansion | Final cohorts together | Including pilot preparation |
|---|---:|---:|---:|
| Input, including cache hits | 3,387,169 | 4,762,339 | 5,117,413 |
| Cached input | 2,158,336 | 2,936,192 | 3,147,904 |
| Uncached input | 1,228,833 | 1,826,147 | 1,969,509 |
| Cache-write input | 0 | 0 | 0 |
| Generated output, including reasoning | 235,905 | 326,219 | 348,099 |
| Reasoning portion of output | 70,993 | 96,903 | 101,393 |

Generated tokens per accepted target: **2,290.34 expansion**, **2,219.18 final
cohorts**, **2,368.02 end-to-end**. Subscription usage is reported as tokens,
without assigning an API dollar price.

Selection froze at **22:17:40 CT**. Generation: **22:17:42–22:31:46 CT**,
**844 seconds (14 min 4 s)**. Host grading: **22:32:05–22:32:12 CT**.
Original-prompt audit: **22:32:19 CT**. Independent merge audit: **22:32:50 CT**.

## Audit and delivery

The first 20 expansion rule/program pairs were read before test grading, plus
five additional accepted pairs to cover the first 20 verified targets. Expansion's
original-student-prompt premise audit passed **20/20**, providing **40/40** with
C5. No wrong student answers or reasoning were exported. All 147 accepted rows
passed independent host execution again, standalone/message alignment, full
fixture literal scans, raw event checks, source/dataset hashes, coverage, and eval
exclusion. One fixed-palette export correction changes d753a70b's blue (8) to
azure (8); raw text/hash and the edit remain preserved, with no program/grid change.

Merged rows concatenate the verified exports **byte for byte**. Each row has
canonical sorted compact UTF-8 JSON SHA-256 and raw-line SHA-256 excluding LF,
plus task/program/explanation/prediction/check receipts. The fast C1 consumer
verifier checked all 147 row hashes and frozen source exports.

| Artifact, relative to parent run directory | Rows / role | SHA-256 |
|---|---|---|
| expand112/verified_targets.jsonl | 103 verified targets | 3078682b309a919cec71cdb6596ad60ae6f89050e337657a7a40ef3b4767294b |
| expand112/manifest.json | 112 task checks / costs | ccdcc78d700790d5ffe55658102fbd6625794614df0b92ae0f4d2e63ef302268 |
| all_verified_targets.jsonl | **147 C1 targets** | b019a2dc21371df86d32a7a2a7ff2fb8a4f97501b1afa19b41110c3725a9083f |
| all_verified_manifest.json | 147 row receipts / provenance | be6fdc9bdcae16cccfc81af6759c3ba87b0c8af10cd80d75b4056425f025834f |
| all_task_results.jsonl | 162 pass/fail rows | 478d32b52895153dd8071205708a7f4b9b9012d584024183302f47f2ed6e0d33 |
| merged_cost_ledger.jsonl | 216 model turns | aa4b54f1c1c346e340cce28dbf6ab451d9be1b42abef056052bebd6a7dbb702e |

all_verified_summary.json, merged_delivery_qa.json, MERGE_COMPLETE.json, and
expand112/COMPLETE.json provide receipts. C1 consumes the merged JSONL; its
representation, balancing against correct first attempts, adapter-application
proof, and task-disjoint pilot remain C1 work.

## Commands and checks

Executed from /home/jcole75/arc2026 on dev. Generation is intentionally blocked
now that host grading has occurred.

~~~bash
git status --short --branch
git log -6 --oneline
git diff --cached --stat
git branch --show-current
TZ=America/Chicago date -Is
findmnt -T /media/jcole75/8T/arc2026-runs
df -h / /media/jcole75/8T
codex --version
codex login status
bwrap --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --proc /proc --dev /dev --unshare-all --die-with-parent /usr/bin/python3 -I -c 'print("sandbox_ok")'
mkdir -p /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112 --snapshot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50/host/source_snapshot.json --pilot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --count 112
python3 scripts/teacher/generate.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112 --concurrency 6 --max-repairs 2 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112/generation.log 2>&1
python3 scripts/teacher/grade.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112/grading.log 2>&1
python3 scripts/teacher/audit.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112/standalone_audit.log 2>&1
python3 scripts/teacher/merge.py --pilot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --expansion /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112 --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/merge.log 2>&1
python3 scripts/teacher/verify_delivery.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
python3 scripts/teacher/test_teacher.py
python3 scripts/teacher/test_merge.py
python3 -m py_compile scripts/teacher/*.py
git diff --check -- scripts/teacher docs/experiments/teacher_expand_C5b_20261010.md
~~~

The restricted sandbox showed the 8T mount read-only. Authorized external access
confirmed the actual read-write mount and a temporary .c5b_write_probe write/removal.
The saved snapshot avoided fresh SSH selection export. A read-only rehearsal of
merge.audit_cohort(pilot50) and merge.audit_cost_ledger([pilot50]) reproduced 44
verified rows and the original 65-turn / 54-thread / 112,194-generated-token cost.
Every actual model command, prompt, event stream, response, timestamp, counter,
and script hash is preserved in the run files. audit.py used read-only
ssh -o BatchMode=yes -o ConnectTimeout=15 ubuntu@192.222.56.189 'python3 -',
exporting premises only from the named training trace directory.

**Verification:** ten teacher tests and four merge tests passed. Syntax,
whitespace, full merge auditing, and consumer receipt checks passed. No cloud
instance, paid API, GPU job, Kaggle push/submission, or remote credential copy
occurred. GH200 access was read-only; no GPU lock or schedule START/FINISH entry
was needed. No ARC-3 path or reservation was modified. No decision costing more
than one GPU-hour arose, and nothing remains blocked.

Scoped commits: 62e478db (full complement gate / label-free retries), 6bf2c82e
(merged target and token-receipt auditor), followed by the completion commit
"C5b: deliver 147 verified teacher targets and the C1 receipt verifier".
Explicit-path git add and git commit --only preserve unrelated shared-checkout
work. No git push was performed.
