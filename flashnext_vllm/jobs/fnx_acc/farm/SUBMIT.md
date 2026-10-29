# Idea-farm box batch: required env (Lattice 10-28)

A farm-v1 attempt failed because FNX_ACC_TP=1 was left out, so the server tried DP2 x TP2 (4 GPU workers) on a one-GPU box and timed out. Every farm box submission must include:

    --machine rtx6000x1 --prefer-us
    FNX_ACC_ARMS=int8dense_fp8kv FNX_ACC_TP=1 FNX_ACC_KEEP=256 FNX_ACC_UNEVEN=1 FNX_ACC_MASK=keep256_reap.json
    FNX_ACC_CHALLENGES=arc-agi-2_training_challenges.json FNX_ACC_TARGETS=h_farm_b<N>_targets.json
    FNX_ACC_VARIANTS=h_variants_farm_v1.json FNX_ACC_HARNESS=direct_arm_r64farm.py FNX_ACC_STRIP=["--resume"]
    FNX_ACC_SERVER_ENV={"ARC2_FNX_SKIP_EXPERTS":"4","ARC2_FNX_SKIP_MIN_ROWS":"8"}
    FNX_ACC_SEED=20261028 FNX_ACC_LANES=48 FNX_ACC_CAP=65536 FNX_ACC_CONTEXT=98304 FNX_ACC_WINDOW=10800
    FNX_DP2_INDEXER=bf16 BUDGET_SECONDS=15600 (box --hours 4.5)

Score with: python3 scripts/farm_box_score.py <box dirs in b1..b4 order>

## Budget-rescue arm (R06, 10-29)

This server runs `--reasoning-parser qwen3` with no `--reasoning-config`. When an `--adaptive-cap` request reaches its
`thinking_token_budget`, vLLM closes thinking with a bare `</think>` mid-sentence and Flash-Next then stops almost at once,
leaving no grid. In farm c2 that lost 16 of T06's 28 no-answer outputs; the Kaggle s56 stacks pass the stop sentence
(`s56k_config.REASONING_CONFIG`) and are not affected. `h_variants_budget_rescue.json` = c2 `T06` and `R06` = T06 +
`--budget-rescue`: such a reply answers again at once, from its own reasoning plus "I must stop thinking now and give my
final answer." as one raw completion inside the answer room the budget held back. The arms share the server, so the pair
measures the client fix alone. Eval split as in farm c1:

    FNX_ACC_CHALLENGES=eval120_challenges.json FNX_ACC_TARGETS=h_farmc1_b<N>_targets.json
    FNX_ACC_VARIANTS=h_variants_budget_rescue.json

## Server reasoning config (opt-in, 10-29): `FNX_ACC_REASONING_CONFIG=1`

The server-side fix, and the setting the Kaggle entry already runs: add `FNX_ACC_REASONING_CONFIG=1` to the env block.
fnx_acc then passes `fnx_boot.REASONING_CONFIG` to vLLM (`--reasoning-config {"reasoning_parser": "qwen3",
"reasoning_start_str": "<think>", "reasoning_end_str": "\n\nI must stop thinking now and give my final answer.\n</think>"}`),
byte-identical to the server_start argv in Son's r64 bundle build log and to `s56k_config.REASONING_CONFIG`. The budget
itself is the client's (`--adaptive-cap 65536 --adaptive-answer-tokens 4096`, as in the entry), so no arm args change.
Off by default: queued and earlier jobs keep their argv. It changes every arm on the box, so a batch with it does not
pair with batches without it (c1, c2); fnx_acc refuses it together with a `--reasoning-config` in `FNX_ACC_SERVER_ARGS`.
Rebuild the bundle (`python3 flashnext_vllm/jobs/fnx_acc/make_job.py`) so `_job/fnx_boot.py` carries it. Tests:
tests/test_fnx_reasoning_config.py.

## Select-mode arms (S1 / S2, 10-28)

`h_variants_select.json` = farm v2 `baseline` + `S1` (arc2_loop `--mode select`, xhigh, 65,536 cap, 1 pass, `--tail-resume` to 98,304 total with a 4,096-token forced answer, like the baseline's tail) + `S2`
(same, 2 passes). Every arm runs at `--temperature 0.6` (Lattice 10-28: 0.6 vs the default 1.0 was 83 vs 60 of 172 on Flash-Next, so an unmatched temperature would swamp the select-mode effect). Eval split as in farm c1, so swap two env values in the block above and keep the rest:

    FNX_ACC_CHALLENGES=eval120_challenges.json FNX_ACC_TARGETS=h_farmc1_b<N>_targets.json
    FNX_ACC_VARIANTS=h_variants_select.json

Rebuild the bundle first (`python3 flashnext_vllm/jobs/fnx_acc/make_job.py`) so `_job/` carries the current arc2_loop.py.
Score with `python3 scripts/farm_box_score.py <box dirs> --targets farm/h_farmc1_b{1..4}_targets.json
--solutions data/arc-agi-2_evaluation_solutions.json`. S2 sends two requests per output, so it needs about twice the
lanes of S1 inside the same window.
