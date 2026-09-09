# Native OpenCode compaction continuation audit

Date: 2026-09-09 UTC
Run: `opencode_rlm_all9b_autonomous_random15_20260908`
Scope: retained sessions for tasks `7b3084d4`, `4c7dc4dd`, and `2d0172a1`.

## Finding

The Qwen3.5-9B all9B run experienced native OpenCode compaction continuations even though the harness metadata says wrapper-level compaction was disabled. The retained `.sandbox/solver.events.jsonl` streams contain explicit events with:

```text
part.synthetic == true
part.metadata.compaction_continue == true
```

There were 46 such events: 1 for `7b3084d4`, 7 for `4c7dc4dd`, and 38 for `2d0172a1`. Each emitted the continuation text once in its direct `part.text` field.

The corresponding retained `records.json` `content` strings contain the phrase 1, 7, and 38 times. Those matching counts are a consistency check only; the event metadata, rather than serialized record content, is the authoritative count.

The wrapper metadata in the retained records says:

```text
context_compaction.enabled = false
context_compaction.threshold_chars = 0
context_compaction.tail_chars = 0
context_compaction.log = null
```

Thus “disabled” applied to the harness layer; it did not disable native OpenCode compaction.

## Event evidence

The audit counted only direct event fields (`part.text`, `part.summary`, `part.message`, `part.reason`, and `part.title`). It did not count serialized `content`, `reasoning`, or nested prior context, so repeated copies of a prior summary cannot inflate the native-event count.

| task | event lines | event bytes | native continuations | direct continuation texts | first post-continuation pattern | event span | record seconds |
|---|---:|---:|---:|---:|---|---:|---:|
| `7b3084d4` | 79 | 137,993 | 1 | 1 | function-close text after a new step | 364.296 s | 375.88 s |
| `4c7dc4dd` | 335 | 650,196 | 7 | 7 | 5 context summaries, 1 analysis, 1 other | 1,494.784 s | 1,504.61 s |
| `2d0172a1` | 1,661 | 3,297,329 | 38 | 38 | 19 context summaries, 13 analysis, 5 other, 1 function-close | 5,213.839 s | 5,223.77 s |

Every native continuation was followed by a new `step_start`, then resumed tool use or text. One of the seven `4c7dc4dd` follow-up summaries contained the model’s own proposed next move, “Request clarification.” This was ordinary resumed model text, not a separate user clarification request or observer event. No separate clarification event type was present.

## Invocation provenance

The task records identify model `qwen35-9b`, endpoint `http://127.0.0.1:8037`, and OpenCode variant `xhigh`. The remote OpenCode binary currently reports version `1.18.23` and SHA-256:

```text
ef8514274321679d97f1c7f2ad251890d7f073f2fca743859f379bff55085ac8
```

The binary version was read after the run; the event stream does not record the invocation version. Each task’s `opencode.json` identifies `llama.cpp/qwen35-9b`, but its human-readable nested name says “Qwen3.8-27B local precommit-reconcile.” The records’ `model_id` and endpoint are the stronger identifiers; the stale display name should be corrected in future provenance capture.

## Receipts and hashes

Local merged records:

```text
/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/text/pilot/records.json
SHA-256 59df1125bfe61ce33c8347536acb0b39954389b854cb4f3220a54cf41b91eec9
```

Frozen inputs:

```text
bundle/PLAN.json
SHA-256 bf2daaf98b468b0d894e390e43eecac42c181337e2ba2de7515661f9d341d646
bundle/INPUT_RECEIPT.json
SHA-256 4c514ad05e607c3ea2a85389beb9b3e8340ce06f2219f15d69e8cb59fd67fc15
```

Remote event hashes:

```text
scratch/scratch_7b3084d4/.sandbox/solver.events.jsonl
SHA-256 d368a6827e076c213e52c95487c1717c67be79f3d5432d45c165ef2cd4fc22e5
scratch/scratch_4c7dc4dd/.sandbox/solver.events.jsonl
SHA-256 ceab3c6ca6e6175aca8795411094d872040d0e31528bda6601fe0480da512c41
scratch/scratch_2d0172a1/.sandbox/solver.events.jsonl
SHA-256 dd2b2680232e41fbc603e7fa59e65797f8958e6209f32f05d5e9a6f980a898fd
```

The event files remain under `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_all9b_autonomous_random15_20260908/text/pilot/` on the GH200. No query labels, query outputs, or raw task grids are included here.

## Consequence

The all9B result is not a no-compaction control. Native runtime compaction occurred repeatedly, especially in the long `2d0172a1` session. Future comparisons must capture native event metadata and report it separately from harness compaction settings. Disabling or changing native compaction would define a new matched runtime condition.
