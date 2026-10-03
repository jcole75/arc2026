# Historical LoRA namespace audit, September 24

The namespace defect found by R54/R55 also affects the recorded R29 rollout-serving configuration and five earlier checkpoint comparisons. R56 remains active with its separately verified namespace export and positive runtime activation gate. Its frozen evaluator, prompts, sampling and weights were not changed during this audit.

## Evidence and scope

The audit executed the actual vLLM parser and `LoRAModelManager._get_lora_layer_weights` on CPU, using saved safetensors headers, historical commands and architecture/version logs. It did not replay historical GPU inference or interrupt R56.

| Scope | Recorded serving | Finding | Interpretation |
| --- | --- | --- | --- |
| All seven R29 rollout server launches, using checkpoints 67 through 73 | vLLM 0.19.0, `Qwen3_5ForConditionalGeneration` | All 992 tensor names resolve to 496 `model.layers.*` modules; zero match the required `language_model.model.layers.*` namespace | Rollouts did not use the intended changing adapter policy |
| R31, R32, R48, R49, R50 checkpoint74 comparisons | vLLM 0.27.1, the same conditional architecture | The original checkpoint74 namespace also matches zero language modules | Differences between the named arms are not checkpoint efficacy evidence |
| R53 unmodified base versus ThinkingCap | No RL adapter | This adapter defect does not apply | Preserve the measured 10/50 versus 5/50 result and its existing limitations |
| R56 | vLLM 0.29.0, corrected names with byte-identical tensors | Positive live logprob effect, stable base controls and native solver gate passed | Valid candidate evaluation is underway; paired score is pending |

For the R29 environment, inspected source mtimes precede the recorded launches. The source fingerprints, exact command and log hashes, names, parser outputs and numerical replay summaries are retained in `V019_R29_HISTORY.json`. The cached vLLM 0.27.1 image was inspected without GPU access or networking; its digest and source fingerprints are in `V027_EVAL_HISTORY.json`. The non-GPU container was removed after completion.

The loader validates target suffixes but performs activation using complete module names. A registered adapter whose names do not match is silently skipped/reset. Neither successful registration nor an adapter hash proves that it changed model computation.

Remote audit receipts are under `/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_lora_namespace_audit_20260924`. Local copies are under `/media/jcole75/8T/arc2026-runs/arc2_rlvr_lora_namespace_audit_20260924`.

## What this does and does not invalidate

R29's saved gradient, finite-weight and optimizer receipts remain evidence of real parameter updates. Its captured-logprob importance correction also ran: mean absolute backend differences for updates 68–74 ranged from 0.00694 to 0.01082 and passed the configured correction tolerance. Those numerical tolerances did not establish that rollout serving applied the adapter. This is unintended off-policy provenance, not verified on-policy adaptation. Preserve checkpoint74 and its optimizer for analysis and candidate evaluation; do not resume the campaign as an audited on-policy continuation.

The five evaluated runs now have additive `COMPARISON_INVALIDATED.json` receipts. Their original scores, predictions and traces are preserved. R29 has an additive `ROLLOUT_POLICY_AUDIT.json` continuation block. No historical result or checkpoint file was edited. Runs before R29 and other architectures are outside this audit's completed scope; their namespace behavior must not be inferred without inspecting their exact configuration.

## Prepared prevention for future training

Local `rlvr_serving.py` now inspects architecture and safetensors names before launching a GPU server. For the audited dense Qwen conditional architecture, it creates a separate serving export, verifies byte-preserving names and source identity, and requires a served-policy logprob check with a repeated-base control before returning the server to rollout collection. Original training tensors and optimizer paths stay unchanged.

A genuinely pristine adapter with all-zero B tensors is handled explicitly: the gate requires its distribution to equal the base and records zero-delta verification, without calling that positive adapter activation. Nonzero trained adapters must demonstrate a positive effect. Unknown architectures fail closed; the 35B MoE alternative needs its own explicit serving-namespace acceptance. The exporter also rejects nonfinite weights.

43 focused tests passed, covering real tiny-tensor byte-preserving export, nonfinite rejection, namespace/architecture rejection before GPU launch, ignored trained adapters, expected pristine-zero behavior, unstable base controls, wrong routes, and preservation of historical dashboard evidence. This is a local repair for a **new frozen training bundle**, not a deployed training acceptance. Include both `rlvr_serving.py` and `export_arc2_lora_serving_namespace.py`, pass fresh live serving/tool/solver and real-update acceptance, and verify the first nonzero updated adapter's effect before further rollout training. Keep full-context gradient, sampling, reward and label-isolation requirements.

The dashboard's incremental refresh now imports the small comparison-invalidity receipts. It retains raw historical hit counts under `observed_*`, marks the comparisons ineligible, preserves full archived traces, and continues showing R56 as current. It does not retransmit the archive or alter R56's frozen work.
