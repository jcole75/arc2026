# Active L4 baseline integrity audit

**Inspection:** 2026-09-08T05:40:13Z, read-only SSH to
`root@ssh8.vast.ai:32590` (Vast replacement instance). No process, bundle, or
remote file was changed.

## What is running

The active command is the four-L4 Qwen3.8-27B run at
`/workspace/l4-v530-original-random15-20260908-v3`. The vLLM process serves
`/workspace/models/Qwen3.8-27B-NVFP4` as
`qwen38-l4-tp4-context262144-v2` on `127.0.0.1:8042`, with tensor parallel 4,
`max_num_seqs=15`, and server `max_model_len=262144`. The runner uses
concurrency 15, OpenCode `xhigh`, client context/output limits `65536/32768`,
`stage-timeout=1200`, `deadline-seconds=3186`, `final-buffer-seconds=60`,
`airv-mode=single`, `single-code-only`, `prompt-only-test-inputs`, and
`sandbox-network-mode=proot` with `--proot-allow-bash`.

At inspection time, all four L4s were busy (96–99% GPU utilization, about
17.4 GiB of 23.0 GiB used). The runner had been alive for about 22 minutes.
`pilot/records.json` still contained zero records and its merge metadata had
zero filled answer slots and 46 empty slots. That is an in-progress state, not
an accuracy result.

## Panel and provenance

The 15 task IDs in the active `PANEL_MANIFEST.json` match the local frozen
`eval_out/opencode_random_eval15_20260907/MANIFEST.json` exactly. The panel
has 23 queries, challenge hash
`d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`, manifest
hash `b053334984c414d5ff6a611b2e4fe170aae820519ef6ac6ec724b2686e01cd02`,
protocol `arc-label-free-fixed-panels-v1`, and
`query_labels_in_bundle=false`. The selection seed is the frozen
`202609072127` recorded in the local manifest and in the PLAN selection text;
the PLAN's separate scalar `seed=20260909` is a run/provenance field, not the
panel-selection seed. The active runner's generation environment independently
exposes only `ARC_OPENCODE_SAMPLING_SEED=20260909` in
`/proc/12689/environ`, confirming the generation seed without treating it as
the panel-selection seed.

The bundle PLAN identifies the model as “Qwen3.8-27B NVFP4 existing GH200
service,” while the inspected deployment is Qwen3.8-27B NVFP4 on four L4s at
port 8042. The weights/model family and served model ID are consistent; the
hardware description is a provenance discrepancy. The PLAN also says
`dispatch_status: staged only; not dispatched` and
`promotion_gate_satisfied: false`, although the runner is currently active.
The PLAN is stale as an execution-status record. The authoritative local
dispatch receipt binds this execution to the four-L4 instance:

* [`DISPATCH_RECEIPT.json`](../../eval_out/opencode_original_random15_l4_matched_20260908/DISPATCH_RECEIPT.json)
  SHA-256 `c8eb1c70011b5935942eef805984d7342ea25699681ad48ae70a33a4a24991e9`
  reports `status=running_verified`, instance `50192591`, host
  `162.210.22.189`, tensor parallelism 4, `concurrency=15`, and remote root
  `/workspace/l4-v530-original-random15-20260908-v3`.

This receipt is the deployment record; the copied GH200 wording in PLAN is not
evidence that the run was dispatched on a GH200 or under its promotion gate.

Remote hashes captured during inspection:

| Artifact | SHA-256 |
| --- | --- |
| PRoot v5.3.0 static binary | `d1eb20cb201e6df08d707023efb000623ff7c10d6574839d7bb42d0adba6b4da` |
| OpenCode binary | `c9485f62576606dbde6404647405df2401fada964b7f669f799dc125dbbeff99` |
| Active bundle fallback runner | `2e6c825ef5773ea88ecb25323f401159d2c36647482aed7fde3532620b63b6de` |
| Active bundle `opencode_arc_runner.py` | `4911ce8fc274d96729e0132d3bd46bb6f37595d05303fb8faaf99d7920e8d1d4` |

## Stale native-read workaround

Every inspected active scratch `opencode.json` has:

```json
{"bash":"allow","edit":"allow","read":"deny",
 "external_directory":"deny","webfetch":"deny","websearch":"deny"}
```

The active bundle's `PROOT_HARDENED_SHELL_TOOL_NOTICE` explicitly tells the
model that native read is disabled and to use shell reads. Its
`enforce_proot_agent_permissions` implementation unconditionally sets
`permission["read"] = "deny"` whenever the opt-in hardened shell has
`bash=allow` (bundle lines 1911–1917). The local working tree has the same
logic at `src/modules/opencode_arc_runner.py` lines 1952–1963.

This workaround is stale for PRoot v5.3.0. The independent v5.3.0 native-tool
receipt reports a real OpenCode `read -> edit -> bash` sequence with all three
tools successful, and the hardening receipt reports runtime, hidden-path, and
foreign-proc checks all passed. Those receipts used the exact v5.3.0 binary
hash above. Therefore the current baseline is still a shell-read baseline; it
does not measure the native-read path even though its PRoot binary is the fixed
version. This is a diagnostic profile: the available evidence does not isolate
any speed or solve-quality effect of the workaround. It may change the model's
tool-call path, so comparisons with a usual native-read OpenCode run remain
confounded rather than a measured slowdown or quality loss.

The active run should be left untouched. After it finishes, the owner of the
L4 runner should build a new frozen profile that enables native read only after
the production-path v5.3.0 probe passes, updates the notice, and records the
new runner/config hashes. The old shell-read baseline remains useful as a
paired control; it should not be relabeled retroactively.

Supporting local evidence:

* [`opencode_l4_proot_v530_statx_fix_20260908.md`](opencode_l4_proot_v530_statx_fix_20260908.md)
* Native-tool receipt on 8T:
  `/media/jcole75/8T/arc2026-runs/vast_l4_replacement_27b_tp2_visual_20260907/opencode_prroot_smoke_20260908/proot_v530_native_tools/proot-v530-native-tools-probe-20260908.json`
* Hardening receipt on 8T:
  `/media/jcole75/8T/arc2026-runs/vast_l4_replacement_27b_tp2_visual_20260907/opencode_prroot_smoke_20260908/proot_v530_hardening/proot-v530-hardening-probe-20260908.json`
