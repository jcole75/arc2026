# Actual four-L4 feasibility plan for first-candidate thinking repair

**Date:** 2026-09-10  
**Status:** read-only plan; no Vast, Kaggle, GPU, provider, or lifecycle action was performed.

The target is the frozen seed-20260910 `first candidate -> thinking repair`
arm. The plan reuses its prepared bundle and the already tested Qwen3.8-27B
NVFP4 TP4/MTP2 serving profile. It does not change the solver policy, prompt,
panel, seed, output allowance, or scoring protocol.

## Decision

The hardware path is feasible, but the existing stopped instance is not
currently admitted for a run. The saved budget guard was conservative and
returned `allowed=false` (`charged_dollars=5.472`, future retained-storage
reservation `$1.232068`, one-hour compute reserve `$1.28`, projected
`$7.984068`). That receipt is a historical provider-UTC bucket, not an exact
current Chicago-day invoice, so the owner must obtain a fresh guard and live
instance response before any state transition. This agent performed no such
transition.

If the fresh guard says `allowed=true`, the exact proposed envelope is at most
60 minutes on the retained four-L4 instance. The historical all-in rate was
`$1.3772/hour` (`$1.28/hour` compute plus `$0.0972/hour` storage), so the
maximum one-hour incremental charge would have been about `$1.38`; this is
inside the approximately `$2` compute/storage remainder beneath the user's
`$5` total target. The rate, however, is stale and must not be used as current
authorization. The hard admission condition is:

```text
fresh projected total <= $5.00
and fresh incremental compute + future storage <= $2.00
and the exact instance is stopped/owned, has four L4s, and has the pinned model
```

## Frozen solver artifact

Use the prepared bundle unchanged:

```text
/media/jcole75/8T/arc2026-runs/opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910_prepared/bundle
```

The bundle's relevant hashes are:

| file | SHA-256 |
| --- | --- |
| `PLAN.json` | `74621f3cfcc9bebbe56c72b752c5cc3b5700e1b60555bb8b513a3dcb710bcaca` |
| `SERVER_COMMAND.json` | `8bb4b544a3eed302f766c69cadaf4df46d4c9f84a6b0bdeff724397b8c67277e` |
| `COMMANDS.json` | `5497940a875649a13e2ba6f11ca5730a81f458ca74e3feefc7de431bd6c192cf` |
| `SHA256SUMS` | `6e4daabc0bbd9a93c541f96dba9eef02fc07d433962146fb58b3543e8622cf94` |
| `challenges.json` | `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0` |

The frozen contract is seed `20260910`, panel `random15`, 15 tasks/23 query
inputs, concurrency 15, solver context `262144`, output allowance `32768`,
`xhigh`, solver-tool-first, and a `990.0` second startup-inclusive solver
cutoff with a `59.046848` second records/shutdown reserve. It has no per-task
timeout or agent-step cap. The first six unchanged solver steps are followed
by the existing same-session thinking repair (`no_write_rescue_timeout=inf`,
rescue max steps `0`, rescue `xhigh`, and rescue-only thinking disabled). The
bundle records `query_labels_deployed=false`, `teacher_stage=false`, and
`terminal_artifact_recovery=false`.

The current GH200 source command in `COMMANDS.json` is an operational
template, not a reason to alter the bundle for L4. At deployment, bind its
model endpoint to the freshly admitted L4 served ID and record that endpoint
mapping in a new server receipt. Keep all solver flags and input files
byte-identical; if the L4 runtime requires PRoot, use the already validated
PRoot/relay transport as a deployment adapter and record that runtime change
separately from the solver arm.

## What the saved L4 evidence establishes

The saved Vast v3 synthetic receipt proves that four L4s can load and serve
the 27B NVFP4 model with vLLM `0.27.1`, compressed-tensors, TP4, MTP2,
8-GiB KV allocation, and 8,192 maximum batched tokens. Its command and result
receipts are:

```text
/media/jcole75/8T/arc2026-runs/vast_l4_vllm_v3_20260907/COMMAND.json
/media/jcole75/8T/arc2026-runs/vast_l4_vllm_v3_20260907/RESULTS.json
```

That run used a 65,536-token server limit and reached readiness 270.31 seconds
after its `STARTED` marker. It is useful warmup evidence, but it does not prove
the 262,144-token profile or the RLM sandbox path. The earlier smoke failed at
the Python 3.10 `array.array[int]` annotation in FlashInfer; the saved repair
is only a postponed-annotation change, with the before/after hashes recorded
in `eval_out/vast_l4_vllm_20260907/PY310_PATCH.json`.

The private Kaggle v5 diagnostic did load the same model and MTP weights on
four actual L4s using the full-context TP4 profile. Its saved settings are
four 23,034-MiB L4s, TP4, MTP2, server context 262,144, max 15 sequences,
8-GiB KV per GPU, and 8,192 batched tokens. `SERVER_READY` arrived at
770.4 seconds and parsed model admission at 814.0 seconds. This establishes
that the profile can load on four L4s, but it is a different image/provider
and used the PRoot bridge; it does not prove the stopped Vast disk is ready.
The run's aggregate wall and task score are intentionally not used here.

The pinned model manifest is
`eval_out/vast_l4_vllm_20260907/MODEL_MANIFEST.json`: the main shard is
22,568,192,096 bytes with SHA-256
`c473512c70eace07e2256fe9fd76596ac03e3295bee7d54cfb72676416afcc05`, and the
MTP shard is 849,400,392 bytes with SHA-256
`1d8268aa85ace093a561e3e7b63b9d390dac1cd55a90cd55b5ec509c3c9da9fe`.
The remote path and revision in the saved setup receipt are
`/workspace/models/Qwen3.8-27B-NVFP4` and
`57926baca9a82b4d6906b43f2750d55315f5b10f`. Both must be rechecked live.

## Minimal runnable profile after fresh admission

Use the tested full-context server shape from the saved L4 solver admission
plan, with a fresh local port and served-model identity recorded before the
runner starts:

```text
model: /workspace/models/Qwen3.8-27B-NVFP4
runtime: vllm==0.27.1, compressed-tensors
tensor_parallel_size: 4
speculative_config: {method: mtp, num_speculative_tokens: 2}
max_model_len: 262144
max_num_seqs: 15
max_num_batched_tokens: 8192
kv_cache_memory_bytes: 8589934592 per GPU
prefix caching: enabled
reasoning parser: qwen3
tool parser: qwen3_coder
custom all-reduce: disabled on PCIe-only TP4
```

The full command template is preserved in
`docs/experiments/opencode_l4_solver3_budgeted_launch_plan_20260909.md`.
vLLM 0.27.1 uses `--no-enable-log-requests`; do not revive the rejected
`--disable-log-requests` spelling from the earlier Kaggle attempt.

Admission must fail closed unless all of these are freshly recorded: four L4
rows and driver/CUDA details; exact model revision and both shard hashes;
vLLM version and Python environment; the FlashInfer Python-3.10 repair and
CUDA linker visibility; `/health` HTTP 200; `/v1/models` with the planned
served ID; and one label-free OpenAI tool-schema request. The previous L4
runtime had a Bubblewrap namespace failure, while the PRoot path passed the
model-free policy canary. Therefore a fresh first-candidate run must either
prove its existing sandbox transport on this host or use the already prepared
PRoot/relay adapter, with that transport change explicitly marked as
infrastructure provenance. No query labels or query outputs may be copied to
the instance.

## Time envelope

Use a one-hour outer host budget and preserve the frozen solver's internal
clock. A practical schedule is:

| phase | ceiling | acceptance |
| --- | ---: | --- |
| provider/model/GPU/hash preflight | 5 min | exact owned instance, four L4s, model and runtime present |
| full-context server startup | 20 min | `/health`, `/v1/models`, command line, and GPU rows recorded |
| label-free model admission | 1 min | one parsed tool-schema request, no ARC data |
| frozen RLM arm | 17.48 min | existing 990-s solver cutoff plus 59.046848-s reserve |
| immutable capture and cleanup | 5 min | runner/server exit state, records, manifest, terminal receipt |
| contingency inside hard cap | 11.52 min | only bounded shutdown/archive work; no second attempt |

The known full-context Kaggle startup (814 seconds through admission) fits the
20-minute gate. If the server is not admitted by that gate, classify the run as
infrastructure setup failure and do not spend the RLM window. If the runner
reaches its existing cutoff, retain the censored records and do not extend it.
The outer 60-minute limit is a billing/cleanup guard, not a new solver timeout.

At the historical all-in rate, the planned 43.5-minute active envelope would
cost approximately `$1.00`; the 60-minute hard cap would cost approximately
`$1.38`. These are estimates only. A fresh budget receipt, not this document,
must establish that the retained-disk reserve and compute charge remain below
the user's `$5` total limit.

## Confirmed versus stale

**Confirmed from saved artifacts:** the frozen bundle hashes and label-safe
panel; model revision and shard hashes; vLLM 0.27.1 package target; four-L4
TP4/MTP2 profile; historical 65k Vast serving; full-context four-L4 Kaggle
model loading and tool admission; the prior Python-3.10 FlashInfer patch; and
the existing first-candidate solver budget.

**Requires live confirmation:** instance 50192591 current status, ownership,
price, billing bucket, future storage charge, public endpoint, image and
driver; retained model files and hashes; vLLM/FlashInfer/ninja/CUDA linker
state; current sandbox binaries; available GPU memory; server readiness and
served-model ID; and the endpoint/port mapping needed by the frozen runner.
The historical SSH endpoint and saved `smoke_pid` are not reusable identity.

## Recommendation to the dispatcher

Treat this as **conditionally runnable, not currently admitted**. First obtain
a fresh budget-guard receipt and dynamic instance/runtime admission. If every
gate passes, run the unchanged seed-20260910 first-candidate bundle once under
the 60-minute outer cap, using the full-context TP4 profile and the minimal
PRoot/relay transport adapter only if required. Archive all receipts and keep
host scoring separate. If the live guard remains denied or the full-context
server/sandbox gate fails, do not start the arm; preserve the failure receipt
and revisit the runtime separately.

### Read-only source receipts

- `eval_out/vast_l4_vllm_20260907/SETUP_RECEIPT.json` SHA-256
  `426009c3898a36f1a99b3f6a850fb05cc9e3759e8f4f940d7d60df5d50ad3b77`.
- `eval_out/vast_l4_vllm_20260907/PY310_PATCH.json` SHA-256
  `706276ea987bb252d804de70566eef683c0be69715cf6b7e795e82f7985b7640`.
- `eval_out/vast_l4_vllm_20260907/MODEL_MANIFEST.json` SHA-256
  `26198f72434740f7ca475c1cb19b633285e6f9f5d1033dfe73ebff091ec33949`.
- `docs/experiments/opencode_kaggle_l4_v5_execution_results_20260909.json` SHA-256
  `1cacc9f23316639c653f75574425056dbe460baa555f0485d794b092aedf3dcb`.
- `docs/experiments/opencode_l4_rlm_solver3_landlock_preparation_20260909.md`
  SHA-256 `b9a90d8af8e322d15bc780ce2c0f00c618b486db38da66550702702d0970dc78`.
