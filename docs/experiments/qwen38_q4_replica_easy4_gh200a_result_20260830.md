# Qwen3.8 Q4 four-replica easy4 systems gate

Status: **complete; do not promote**.

Four independent Q4_K_XL / Q8-KV 65K llama.cpp replicas ran the four historical
primary-exact tasks `16b78196`, `16de56c4`, `36a08778`, and `4a21e3da`.

| Metric | Value |
|---|---:|
| Official top-2 points | 0.0 / 4 |
| Fully solved tasks | 0 |
| Error queries | 7 / 7 |
| Stub `NotImplementedError` solver rate | 0.714 |
| Wall seconds | 1803 |

The Kaggle-shaped replica topology still leaves the unimplemented transform stub
on tasks the NVFP4 production primary already solves. This is a code-emission
failure, not a panel-difficulty failure.

Do not expand this four-replica recipe. The remaining question is whether a
**single** full-GPU replica still stubs; that is a systems isolation, not a
coverage experiment.
