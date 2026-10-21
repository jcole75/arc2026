# Running the persistent ARC-2 board game

The [design and experiment status](../plans/arc2_board_game_20261020.md) describe
the board tools, fixed panel, guarded server configuration and measured results.
Run commands from `/home/jcole75/arc2026`. Each study needs a new output directory
and a fixed, input-only panel: each task contains full `train` input/output pairs
and `test` entries containing exactly `input`. The loader rejects query labels.

## Native Qwen turns

Reserve and supervise a local llama.cpp server before starting the client. The
current 3090 configuration uses the recorded Qwen3.8-27B UD-Q4_K_XL weights,
three slots with 32,768 context tokens each, q8 K/V caches and MTP-2. Its phase
receipts record the exact server argv, model hash, GPU ownership, RAM admission
and cleanup. Client concurrency must fit the admitted server capacity. The
client command below assumes that server is allocated to this run.

Set the panel and study paths for the new run, then run:

```bash
ARC2_BOARD_STUDY=/media/jcole75/8T/arc2026-runs/new-board-study
ARC2_BOARD_PANEL=/absolute/input-only-panel.json
mkdir -p "$ARC2_BOARD_STUDY"
cp "$ARC2_BOARD_PANEL" "$ARC2_BOARD_STUDY/PANEL.json"
python3 -m standalone.arc2_board_study \
  --panel "$ARC2_BOARD_STUDY/PANEL.json" \
  --output "$ARC2_BOARD_STUDY/native_qwen" \
  --base-url http://127.0.0.1:18095 \
  --model qwen3.8-27b-ud-q4-k-xl \
  --concurrency 3 --turn-tokens 16384 --task-tokens 65536 \
  --turns 16 --prompt-tokens 16384 --context-tokens 32768
```

The 16,384-token per-turn cap includes reasoning and action JSON. A full turn
reserves 4,096 tokens for actions. The next turn receives the complete current
boards, saved notes, remaining allowances and previous action error. Earlier
reasoning stays in the on-disk runner journal and is absent from the new prompt.
An invalid batch commits no board changes. A planned budget stop freezes the
current query boards with a host-finalization receipt; it is distinct from a
model-issued `finish` and from an infrastructure failure.

Re-running the exact client command resumes its saved episodes. Existing
preregistration and limits must match. An interrupted call without a returned
usage receipt retains its full reserved allowance as unknown usage. Recovery
does not refund that reservation or repeat the lost call. Keep each episode's
`TURN_RUNNER.json`, `journal.json` and immutable `panel.json` together.

## Fresh Luna actors

`standalone.arc2_board_external_study` supplies a persistent cohort coordinator:

```bash
python3 -m standalone.arc2_board_external_study --cohort "$ARC2_BOARD_STUDY/luna" \
  seed --panel "$ARC2_BOARD_STUDY/PANEL.json" --max-turns 16
python3 -m standalone.arc2_board_external_study --cohort "$ARC2_BOARD_STUDY/luna" \
  prepare --case case00
```

The prepared prompt and proposal paths are fixed per case and turn. Create a
fresh actor for that prompt, then record its actual identifier with
`dispatch --case case00 --turn 1 --agent ACTUAL_ACTOR_ID`. After it writes the
proposal, `settle --case case00 --turn 1` consumes the exact bytes and applies
the batch. `prepare` returns a pending actor instead of replacing an unsettled
call. Once all cases finish or reach their planned turn limit, `finalize
--freeze` validates receipts, writes the complete summary and exports the
cohort. Finalization is not permission to score query answers.

The board runner exposes `prepare_external`, `dispatch_external` and
`settle_external` in `standalone.arc2_board_study`. A coordinator uses them once
per logical turn:

1. Call `prepare_external(episode, task, max_turns=16)` to obtain fresh messages.
2. Create a fresh `gpt-6-luna` actor at max effort using those messages, record
   its identity through `dispatch_external`, and collect one strict
   `{"actions":[...]}` response.
3. Pass that response and dispatch ID to `settle_external`, which applies the
   batch and saves its receipt or error.
4. Call `prepare_external` again for the next actor until the episode finishes
   or its planned allowance is exhausted.

For example, the API setup for one task is:

```python
from pathlib import Path
from standalone.arc2_board_study import (
    load_panel, prepare_external, dispatch_external, settle_external,
)

study = Path("/absolute/new-board-study")
task = next(iter(load_panel(study / "PANEL.json").values()))
episode = study / "luna" / "case00"
prepared = prepare_external(episode, task, max_turns=16)
# Coordinator creates the actor and records its actual identity:
# dispatched = dispatch_external(episode, task, prepared, actor=actual_actor_id)
# Coordinator collects the actor's strict JSON batch:
# settled = settle_external(episode, task, dispatched["dispatch_id"], batch)
```

The coordinator owns cohort completeness, actor attribution and elapsed-time
records. Actors receive their own prepared observation and action rules; they
do not read other cases, solutions, earlier candidates or old reasoning.
External dispatch has no enforced generation-token cap or direct usage meter.
Provider metadata recovery can supplement unknown usage later, with exact actor
attribution; it cannot establish that a 16K cap was enforced. See the
[accounting and sealing workflow](arc2_external_actor_workflow.md).

## Inspect and evaluate

The read-only viewer expects `PANEL.json` and `native_qwen` and/or `luna` cohorts
under the study root:

```bash
python3 -m standalone.arc2_board_viewer --study "$ARC2_BOARD_STUDY" --port 7884
```

It shows boards, demonstrations, notes and saved move history. Practice-board
matches measure reproduction of visible examples; board play has no shared
program training-pass metric. Query boards receive no correctness feedback or
expected-output-size hints.

After all intended generators have stopped, the board exporter validates each
finished journal and answer receipt:

```bash
python3 -m standalone.arc2_board_frozen_study \
  --panel "$ARC2_BOARD_STUDY/PANEL.json" \
  --cohort "$ARC2_BOARD_STUDY/native_qwen"
```

External export additionally requires the coordinator's complete cohort summary
and uses `--external`. Cohort export alone is not permission to open solutions:
the host workflow also freezes selection priorities, resolves the global query
gate and seals every intended cohort before separate scoring. Report exact task
and query accuracy, output tokens, unknown reservations, and elapsed-time scope
separately. Query results remain terminal evaluation records.
