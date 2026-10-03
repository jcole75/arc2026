# Qwen-27B LOO direct-grid full public120 second sample

Repeat the full120 direct-grid screen with base seed 20261023 and otherwise
identical frozen settings. Average held-out training pixel accuracy from the two
samples per task. This measures routing-feature stability and produces the
prospective ranking. It does not use ARC query outputs and cannot hard-reject
low-score tasks; the scheduler must retain at least 20% below-cutoff exploration.
