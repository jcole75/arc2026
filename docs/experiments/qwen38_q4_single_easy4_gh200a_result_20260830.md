# Qwen3.8 Q4 one-replica easy4 isolation

Status: **complete; promote as a systems result**.

A single full-GPU Q4_K_XL / Q8-KV 65K llama.cpp replica wrote executable
solvers on the same four historical primary-exact tasks that four concurrent
replicas left as `NotImplementedError` stubs.

| Metric | Four replicas | One replica |
|---|---:|---:|
| Official top-2 points | 0.0 | 2.5 |
| Fully solved tasks | 0 | 2 (`16de56c4`, `4a21e3da`) |
| Stub solver rate | 0.714 | 0.0 |
| Error queries | 7 / 7 | 0 / 7 |
| Wall seconds | 1803 | 3834 |

The four-replica-on-one-GH200 zero was GPU contention, not an inability of Q4
llama.cpp to emit code. One GH200 replica is the right analog of one L4, not
four servers sharing one die. Next coverage measurement is the same one-replica
recipe on the label-free dev15 panel.
