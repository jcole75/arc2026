# Fresh actors in the ARC-2 turn workbench

An external actor receives one compact observation, emits one JSON action batch,
and ends. The parent executes the batch on demonstrations and prepares the next
observation for a fresh actor. The journal retains the program, branches, ledger,
verifier receipts and raw actions; old reasoning never enters the next prompt.

The native llama.cpp path enforces token limits and records actual generated
tokens. The external agent tool exposes neither a generation cap nor token
usage. This path records unknown usage as `null`, limits logical turns, and
reports prompt/action bytes separately. A native charged-token value of zero is
an unused meter, not evidence that the actor used no tokens.

Local Codex actor rollout metadata can sometimes supply usage after generation.
`standalone/arc2_actor_usage.py` reads first-task lifecycle and provider accounting
records, checks actor/model identities and reconciles response counters. Output
tokens already include reasoning. Exact totals require terminal accounting for
every mapped actor; otherwise retain the known partial usage separately. Freeze
quality first, link every logical turn to its recorded actor, and pin the
resulting cost sidecars and recovery policy in the query gate before scoring.
This supplements the original unknown bridge usage and does not enforce a cap.

Place a panel containing complete demonstration pairs and input-only queries at
`/absolute/study/PANEL.json`, then initialize a separate cohort:

```bash
python3 -m standalone.arc2_external_study --cohort /absolute/study/luna seed \
  --panel /absolute/study/PANEL.json --max-turns 6
```

For each pending episode, give its prepared prompt to one fresh actor. The actor
may read only that prompt and the induction skill, and write one strict
`{"actions":[...]}` response. It must not execute programs, access solutions,
read other episodes, retrieve old candidates, or retain an earlier turn's private
reasoning. Use the same model and effort across the cohort. Record the actual
actor identity and place its response at the reported proposal path:

```bash
python3 -m standalone.arc2_external_study --cohort /absolute/study/luna dispatch \
  --case case00 --turn 1 --agent actor-identity
python3 -m standalone.arc2_external_study --cohort /absolute/study/luna settle \
  --case case00 --turn 1
```

`settle` validates the proposal, runs the existing training-only sandbox,
records a receipt and either returns the next prompt or freezes the episode.
Invalid batches consume a logical turn and leave semantic state unchanged.
The first active all-training-pass program freezes; exhausted episodes abstain.
Every intended task must finish before `ALL_GENERATION_FROZEN.json` exists.

If the bridge committed but a pending file remains, use its `recover` command.
If the parent stopped after bridge commit but before its receipt, repeat
`settle`: it recovers the authoritative journal without another actor call.
Do not replace an unreturned actor silently; explicitly abandon its pending
turn with the bridge and preserve the unknown usage.

An optional continuation must be preregistered before any query scoring. After
the complete original cohort freezes, the parent can copy it to a distinct
sibling cohort and raise its cumulative logical-turn allowance:

```bash
python3 -m standalone.arc2_external_study --cohort /absolute/study/luna_continued continue \
  --source /absolute/study/luna --max-turns 12
```

The shared query gate must still be closed and include a pending
`luna_continuation` decision. This command adds the continuation to the intended
generation list under the shared gate lock before preparing extra actor turns.
It preserves passing cases, original files, prior actor identities and spent
turns. An explicit journal amendment reopens only exhausted abstentions in the
copy. Restarting the command retains subsequent progress. Continuation results
report inherited and additional elapsed time; they are cumulative repairs,
not an independent matched-budget comparison.

Before query execution, audit candidate generality and generation completeness,
stop all generators, and seal every intended native and external cohort. The
mixed-usage host scorer requires `all_generation_stopped: true`, the panel hash,
all frozen-cohort hashes and the `GLOBAL_QUERY_GATE.json` hash. That gate lists
every intended `generation_studies` entry. It refuses an omitted or changed
cohort before reading the supplied solution file:

```bash
python3 -m standalone.arc2_score_frozen_study --study /absolute/study \
  --solutions /absolute/host-only-solutions.json
```

Query results are terminal evaluation artifacts. Do not return them to actors or
change selection after scoring. Native token efficiency, unmetered actor
quality and operational wall time remain distinct measurements.

When recovered accounting has been admitted, run the separate terminal join:

```bash
python3 -m standalone.arc2_cost_comparison --study /absolute/study
```

It validates the seal, admission, quality hashes, actor mappings and metadata
snapshots before producing `HOST_COST_COMPARISON.json`. It leaves original frozen
cohorts and `HOST_SCORES.json` intact. Incomplete usage yields no exact token
efficiency. Cumulative continuations inherit earlier costs; overlapping cohort
totals must not be added together.

An optional top-two policy must be hash-frozen in the query gate before scoring.
It scans a fixed cohort priority and keeps the first two distinct program hashes
that passed every demonstration. Freeze its selected portfolios in
`TOP2_SELECTIONS_FROZEN.json` and include that file's hash as
`top2_selections_sha256` in the study seal. Query outcomes cannot influence the
choice. The scorer reports any-of-two exact matches and the first attempt's
pixel accuracy; it does not merge cells from different attempts. These union
results retain the generation costs of their constituent studies.
