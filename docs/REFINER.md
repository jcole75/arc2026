### Span-Corruption Refinement (SCR)

Our refinement stack now relies on a span-corruption denoising loop instead of the legacy
uncertainty-guided refiner. This note describes how SCR is produced during training, how
the inference loop operates, and where to tune the behaviour.

---

#### 1. Training-Time Transformation

When `training.refine.enabled` is `true` for a model configuration, the TTT dataset builder
calls `_apply_refine_training_span_corruption`. For each sampled `(prompt, correct_answer)`
pair:

1. A reproducible RNG (seeded per model) selects an effective timestep `t` from
   `steps … 1` (default `steps = 8`) and converts the mask schedule to a probability
   via the cosine schedule used in denoising diffusions.
2. The answer text is split into header + body if a four-integer ARC header is present
   (e.g. `size height width palette`). The header is preserved verbatim.
3. The answer body is tokenized with the model’s tokenizer. We mask spans according to
   a Poisson length (`mean_span_len`, default `1`), ensuring we never cross whitespace
   boundaries and never touch the header when `protect_header=True`.
4. Masked spans are replaced with `<extra_id_i>` sentinels (or `[MASK]` as a last resort),
   producing a corrupted “draft”. The label remains the original clean answer.
5. The training prompt is emitted as:

   ```
   solve: … toutput1  diff_t=00t p=prob <<<corrupted>>>   # spacing omitted for brevity
   ```

   In code we call `_build_answer_from_grid` to reconstitute the canonical ARC text,
   preserving the original header if it existed.

Parameters that govern the transformation are exposed in the model config under
`training.refine`:

```python
"refine": {
    "enabled": True,
    "mode": "span_corruption",
    "train_prob": 0.20,
    "iterative_steps": 8,
    "mask_frac_start": 0.60,
    "mask_frac_end": 0.60,
    "mean_span_len": 1,
    "retry_p_factor": 0.5,
    "retry_p_floor": 0.08,
    "batch_size": 8,
    "protect_header": True,
    "answer_only": True,
    "place_tag_after_prefix": True,
    "use_time_tag": True,
}
```

The same settings are reused at inference time unless they are overridden in the
`inference.refine` block.

---

#### 2. Inference-Time Loop

`RefineContext.apply` in `src/modules/inference_worker.py` now drives the SCR loop via
`refine_span_corruption_batch`. For each prompt we maintain the accepted answer from the
previous step; every subsequent step:

1. Rebuilds the diff-time tag (`diff_t=`) and corruption probability for the current
   timestep.
2. Corrupts the accepted answer (again preserving headers if enabled) and feeds the
   new prompt through the model in batch.
3. Parses the raw text with `_parse_model_output`. If the decode fails, we retry at
   a lower mask fraction (`retry_p_factor`, `retry_p_floor`). If retries fail, we keep
   the previous accepted answer.

We run all prompts for one timestep before moving to the next, so accepted answers
propagate across the entire dataset. The loop stops after `steps` rounds even if
no changes occur.

Set `refine.debug = True` in the model config to print concise progress summaries:

```
[Refine SCR] step 3/8: accepted 92/100 (changed 54, retries 8, retry_success 5)
```

These logs appear on each worker as soon as refinement is enabled.
When `preview_show_terminal_grid=true`, the worker preview prints both the baseline
grid and the refined grid along with a pixel-difference count so you can immediately
see what changed at that timestep. The full refinement prompt (including
`diff_t=` tags and the corrupted draft) is also printed for the sampled task so you
can inspect exactly what was fed back into the model.

---

#### 3. After-Vote Enhancement

`refine_after_vote_enhancement` reuses the same SCR module. The top `k` voted grids
per task are converted to ARC text, refined jointly, and—by default—any new grids are
appended to the aggregated predictions. Set `replace_original: true` inside
`inference.refine.after_vote` to overwrite the voted grid with its refined counterpart
instead of appending. Config options for mask schedule, batch size, temperature, and
replace behaviour all live in that block.

---

#### 4. Quick Reference

| Setting                    | Location                          | Purpose                                              |
|---------------------------|-----------------------------------|------------------------------------------------------|
| `iterative_steps`         | training / inference config       | Number of SCR rounds                                 |
| `mask_frac_start/_end`    | training / inference config       | Mask schedule (converted to % automatically)         |
| `mean_span_len`           | training / inference config       | Poisson span length for corruption                   |
| `retry_p_factor`, `_floor`| training / inference config       | Retry mask reduction                                 |
| `top_k`                   | inference config                  | Number of candidates refined per prompt              |
| `batch_size`              | inference config                  | Generation batch size during refinement              |
| `debug`                   | inference config                  | Emit `[Refine SCR] …` step summaries                 |

All defaults are documented in `SpanCorruptionRefineSettings` within
`src/modules/span_corruption_refine.py`.
