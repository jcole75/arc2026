# ARC2 native RLVR: adapter reload repair and recovery

**Date:** September 17, 2026.  
**Result:** The saved first native speed-policy update is verified and recovered. The attempted restart subsequently stopped at a separate model-routing check; training is not currently running. The reload bug was reproduced, repaired, and validated without repeating the optimizer step or relaxing the numerical tolerance.

## Root cause

In the installed PEFT 0.18.1 runtime, adding the saved adapter under a second name to a BF16 model caused saved FP32 LoRA weights to be copied through BF16 before their final promotion to FP32. The same checkpoint loaded with `PeftModel.from_pretrained` preserved its saved values.

The actual 27B checkpoint reproduced the small CPU test: all 496 updated LoRA B tensors changed under the old same-model reload path. Every change matched a BF16 round trip; the maximum tensor difference was 1.4901161193847656e-08. The other 496 adapter tensors remained unchanged.

This was a loading-path precision loss, not evidence that the saved checkpoint was corrupt. Repeated evaluations with the same adapter gave identical probabilities.

## GPU validation

Three real captured requests were tested, including a 22,453-token prompt-plus-response. Together they contained 10,013 generated tokens per comparison pass.

| Prompt tokens | Generated tokens | Old reload maximum log-probability difference | Corrected reload | Independent fresh process |
|---:|---:|---:|---:|---:|
| 7,895 | 186 | 0.12577057 | 0 | 0 |
| 14,626 | 7,827 | 0.24323654 | 0 | 0 |
| 338 | 2,000 | 0.20525932 | 0 | 0 |

All 992 corrected adapter tensors matched the saved checkpoint exactly. The original `atol=1e-5, rtol=1e-5` acceptance check was retained; corrected and fresh-process outputs were actually bit-for-bit equal in these probes.

## Repair

A small application-level loader restores the saved FP32 values after PEFT has allocated/promoted the adapter, then checks every tensor for equality. The package installation itself was not changed. The fixed updater and resume controller are staged separately in `native_r6_reloadfix`; the original failed run, checkpoint, optimizer, and status files were preserved.

The fixed updater also records pre-save gradient/update metrics and reload mismatch statistics before asserting success, preventing a future failed check from hiding the diagnostic numbers. The final CPU suite passed 27 tests. An initial test-only failure used the reserved adapter name `cpu`; the test was renamed `cpu_probe` and rerun successfully.

## Recovery and continuation

The saved optimizer was loaded on CPU: it contains one update, 992 parameter-state entries, finite values, and step counters of one. The existing adapter and optimizer were not modified and no new optimizer step was performed during recovery.

The previously authorized speed pilot was restarted at 22:27:54 UTC (5:27:54 p.m. Central), under tmux session `arc2_native_r6`. This was an attempted continuation, not a completed new optimizer update. Its target is three total verified updates, counting the recovered first update: at most two additional updates and five fresh task groups. It retains four siblings per task, 32,768-token context, 16,384-token maximum per-request output, 900-second episode budgets, and has a three-hour controller ceiling.

The restored batch is not replayed. Fresh collection starts with the original plan's remaining task order. No accuracy-first branch was launched.

## Outcome of the restart

The vLLM server loaded the recovered adapter successfully and exposed `policy` with the correct checkpoint path; the base server reported a 32,768-token context. However, native OpenCode task initialization was rejected by a separate routing identity check:

```text
RoutingIdentityError: root alias 'llama.cpp/policy' is not bound to 'qwen38-nvfp4'
```

The resumed controller recorded invalid task groups with no captured model requests and stopped at its group budget after 172.42 seconds. It retained the recovered first update; there were no additional optimizer updates. A subsequent GPU-only query confirmed an empty compute-process list. Training is not currently running.

A tool safety check blocked the next routing-source inspection. No identity checks were disabled and no further run was queued. This remaining routing configuration problem is separate from the repaired adapter reload.

## Identity and evidence

Candidate adapter SHA-256:

```text
a8afa2f6dc946f3f5efe4ba4168a029af8bcc28a6972530e6331d21d9d9f8a94
```

Optimizer SHA-256:

```text
5b27d80d4b7fb379490d6aaf566ba336bca62ca4d851574b486fcef68fdc612a
```

Remote setup root:

```text
/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
```

Primary receipts beneath that root:

```text
native_r5_ctx32k/reload_diagnostic_20260917_01/compare_RESULT.json
native_r5_ctx32k/reload_diagnostic_20260917_01/fresh_RESULT.json
native_r5_ctx32k/reload_diagnostic_20260917_01/RECOVERY_RECEIPT.json
native_r6_reloadfix/CPU_TESTS.log
native_r6_reloadfix/RELOAD_RECOVERY.patch
native_r6_reloadfix/speed_resume_001/STATUS.json
```

## Limits of the result

This establishes faithful recovery of a real reward-driven update. It does not establish an accuracy or speed improvement. It also does not change the earlier finding that vLLM and native PyTorch were accepted only under a bounded importance-correction gate, not exact backend parity. Subsequent updates remain subject to reward-contrast, finite-gradient, weight-change, and reload checks.
