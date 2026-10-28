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
