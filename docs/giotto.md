Model: https://zenodo.org/records/18612211
Training data: https://zenodo.org/records/18508333

# Inference-Time ARC Algorithm for a T5 / LongT5 Pipeline

Below is a coding-agent-ready outline of the **inference-time algorithm** described in the uploaded ARC-AGI-2 technical report, adapted for a pipeline that already supports **T5 / LongT5**. The paper’s inference stack is:

1. **Per-task test-time training (TTT) with LoRA**
2. **Augmented beam-search candidate generation**
3. **White-box filtering**
4. **Symmetry-aware likelihood scoring**
5. **Return top-2 distinct candidates** 

## Model link

For a public backbone model, use **Google LongT5 TGlobal Base** on Hugging Face: `google/long-t5-tglobal-base`. The model card explicitly identifies it as a LongT5 encoder-decoder model with **Transient Global Attention**, which matches the architecture family used by the report. ([Hugging Face][1])

> Note: the uploaded report describes a **custom ARC-specialized LongT5 variant** with a compact ARC tokenizer and ~201M parameters, but the material I could verify in the uploaded file does not itself provide a downloadable checkpoint link. 

---

## What to implement

## 1. Required interfaces

Implement these functions/modules in your pipeline:

```python
adapt_task_with_ttt(task, model) -> adapted_model_or_adapter
generate_candidates(task, adapted_model) -> list[Candidate]
filter_candidates(task, candidates) -> list[Candidate]
score_candidates(task, candidates, adapted_model) -> list[ScoredCandidate]
select_top2(scored_candidates) -> list[Grid]
```

Recommended candidate structure:

```python
Candidate = {
    "grid": np.ndarray,              # candidate output in original task coordinates
    "occurrence_count": int,         # how many aug/decode paths produced this grid
    "beam_logprob": float,           # cumulative decoder logprob
    "source_views": list[dict],      # augmentation metadata
}
```

---

## 2. Serialization assumptions

The report uses a **custom ARC serialization** with structural tokens and color tokens, not a normal text tokenizer. Important pieces: example/input/output boundaries, row boundaries, color tokens `0..9`, and traversal tokens like `row-by-row` and `snake`. Their custom vocabulary was reduced to **125 atomic tokens** to avoid digit-merging artifacts. 

For your implementation, the inference algorithm assumes you can:

* serialize a task using **row-by-row** traversal
* optionally serialize with **snake** traversal
* decode output tokens back into an `H x W` grid
* apply and invert geometric/color augmentations consistently across demos and test input/output 

---

## 3. Backbone configuration

The report’s LongT5 setup used **Transient Global Attention** with:

* `relative_attention_max_distance = 1024`
* `local_radius = 1024`
* `global_block_size = 4` 

They also state that FlashAttention was integrated **only in the encoder**, while the decoder stayed standard T5-style causal attention, because the encoder handles the very long serialized contexts and the decoder is shorter.

---

# Full inference-time algorithm

## Stage 1: Test-Time Training (TTT)

### Goal

Specialize the base model **per ARC task** using only that task’s demonstrations, without full retraining. The report does this with **LoRA-only fine-tuning**.

### 1.1 Build the adaptation set with leave-one-out

For a task with demo pairs:

```python
train_pairs = [(I1, O1), (I2, O2), ..., (Ik, Ok)]
test_input = Itest
```

Construct pseudo-supervised adaptation items by iterating over each demo pair and temporarily treating it as the “test” target:

* for each index `m`:

  * context inputs = all other demo pairs
  * pseudo-test input = `Im`
  * pseudo-test output target = `Om`

This is the report’s **leave-one-out** construction. 

### 1.2 Apply augmentations to each leave-one-out item

For each leave-one-out item, create augmented variants using:

* all **8 D4 rigid transforms**:

  * rotations `0, 90, 180, 270`
  * flips / reflections from the dihedral group
* **random color permutations** (bijective remapping of ARC colors)
* **random demo reordering**
* optionally traversal choice from `{row-by-row, snake}`

The report says the augmentation family for TTT is `D4 + colors + reordering`, and in the final configuration they used **row-by-row only** during TTT.

### 1.3 Serialize each augmented leave-one-out item

Each adaptation example should be serialized as:

* prompt/context = remaining demonstrations + pseudo-test input
* target = pseudo-test output

This part is not spelled out token-by-token in the report, but it is the natural implementation implied by their encoder-decoder setup where the encoder consumes demos plus test input and the decoder predicts the output.

### 1.4 LoRA-only fine-tuning

Use LoRA on the T5/LongT5 linear modules:

* `rank = 8`
* `alpha = 16`
* `dropout = 0.0`
* target modules:

  * `q_proj`
  * `k_proj`
  * `v_proj`
  * `o_proj`
  * feed-forward layers (`linear_1`, `linear_2`)
* Hugging Face shorthand: roughly **`all-linear`** in their wording. 

The report’s explicit TTT training hyperparameters were:

* `epochs_per_task = 35`
* `learning_rate = 8e-4` 

### 1.5 Memory and OOM handling

They used:

* `bfloat16`
* start with `batch_size = 4`, `grad_accum = 1`
* on OOM:

  * halve batch size
  * double grad accumulation
* keep the base model resident on GPU
* only mount / unmount LoRA adapters per task 

### 1.6 Optional retrieval memory

The report also describes an **external memory / vector DB** of ARC tasks:

* embed each task using encoder hidden states
* mean-pool encoder outputs:
  [
  e(X)=\frac{1}{T}\sum_{t=1}^{T} h_t
  ]
* retrieve nearest tasks to provide hints during TTT / decoding

For a first implementation, make this optional behind a flag.

---

## Stage 2: Candidate generation

### Goal

Generate a **large, diverse candidate set** by decoding under multiple augmented views of the task. The report’s final pipeline uses **augmented beam search**, not greedy decoding.

### 2.1 Sample augmented task views

For generation, create `A = 18` task views. Each view applies:

* a D4 transform
* a color permutation
* a demo reordering

Then serialize with **row-by-row only** in the final config. 

### 2.2 Decode with beam search

For each augmented view:

* run beam search with `beam_size = 10`
* decoder predicts output tokens autoregressively
* use caching / output-state reuse to avoid recomputing hidden states during batched beam search

The report explicitly says they kept **beam search** in final submissions, because BFS/DFS pruning could miss correct solutions that had extremely low generation probability, sometimes around `0.1%`, yet still ranked highly after scoring. 

### 2.3 Decode token sequences back to grids

For each beam result:

1. decode tokens into a 2D grid using row-by-row traversal
2. reject malformed sequences if they cannot be parsed into a valid grid
3. apply the **inverse augmentation** to map the candidate back into the original task coordinate/color space

### 2.4 Deduplicate after inverse transform

After reversing augmentation, deduplicate exact-equal grids. For each unique grid, accumulate:

* occurrence count
* best cumulative beam logprob
* all producing source views

The report says this stage yields up to:

[
18 \times 10 = 180
]

candidate grids before filtering. 

---

## Stage 3: White-box filtering

### Goal

Remove candidates that are structurally implausible for the task before expensive scoring. The report says filtering reduces candidate sets by **35–55%** while removing only about **1%** of correct solutions in their tests. 

Implement all three filters below.

### 3.1 Color consistency filter

Require candidate output colors to be a subset of colors seen in the task:

* all colors appearing in training inputs
* all colors appearing in training outputs
* colors in the test input

Conceptually:

```python
allowed_colors = union(colors(Ii), colors(Oi) for demos) union colors(Itest)
reject if colors(O_hat) not subset of allowed_colors
```

The report notes one rare edge case involving a missing tenth color, but says they never observed it. 

### 3.2 Grid size consistency filter

Implement both:

#### Fixed-size rule

If **all** train outputs have the same shape `(h, w)`, require candidate output shape to equal `(h, w)`. 

#### Fixed-ratio rule

If all train outputs have the same size ratio relative to their inputs, require the same ratio on the test case. The report writes this abstractly as:

[
|O_i| = k \cdot |I_i| \Rightarrow |O_{\hat{}}| = k \cdot |I|
]

Implement this using shape ratios you define consistently for ARC grids. 

### 3.3 Inclusion / containment filter

Two symmetric priors:

#### Output-contained tasks

If every train output is contained in its input, require candidate output to be contained in the test input. 

#### Input-contained tasks

If every train input is contained in its output, require test input to be contained in candidate output. 

Also check containment **up to D4 transforms** when appropriate. 

---

## Stage 4: Candidate scoring

### Goal

Rank filtered candidates by **symmetry-consistent teacher-forced likelihood**, not just by generation frequency. This is one of the key ideas in the report.

### 4.1 Why not just rank by occurrence?

The report calls occurrence-based ranking the baseline:

* rank by frequency across augmented decoding runs
* tie-break with cumulative generation logprob

This works, but they say it underuses ARC structure. 

### 4.2 Symmetry-aware scoring procedure

For each candidate `O_hat`:

1. apply all **8 D4 transforms**
2. serialize transformed task and transformed candidate
3. run a **forward pass only** to compute:
   [
   \log p_\theta(y \mid x)
   ]
   where `x` is the serialized transformed task input/context and `y` is the serialized transformed candidate output
4. sum these log-likelihoods across symmetry views

The displayed scoring formula in the report is:

[
S(\hat{O})=\sum_{a \in D4}\sum_{e \in {RbR,SNK}}
\log p_\theta(e(a(\hat{O})) \mid e(a(I)))
]



### 4.3 Important ambiguity in the report

There is one inconsistency:

* the stage summary prose says scoring uses **row-by-row only**
* the displayed formula sums over **both `RbR` and `SNK`**

### Recommended implementation choice

Make traversal set configurable:

```python
SCORING_TRAVERSALS = ["row_by_row"]          # strict prose interpretation
# or
SCORING_TRAVERSALS = ["row_by_row", "snake"] # formula interpretation
```

For maximum fidelity to the written stage summary, default to `["row_by_row"]`.
For maximum fidelity to the displayed equation, use both.

### 4.4 Scoring implementation details

Use **teacher forcing**, not generation:

* pass the serialized candidate output as decoder labels / target tokens
* compute token logprobs under the current adapted model
* sum logprobs across all non-padding target tokens
* aggregate across transforms/traversals

Recommended practical score:

```python
score = sum(view_logprob for all scoring views)
```

You can also keep a normalized variant for diagnostics, but the report emphasizes summed log-likelihood aggregation for ranking.

---

## Stage 5: Final selection

After scoring:

1. sort candidates by descending aggregated score
2. keep top distinct candidates
3. return **top 2** predictions for ARC submission / evaluation

The report’s held-out results improved substantially from pass@1 to pass@2, which supports returning two candidates. 

---

# Pseudocode

```python
def infer_arc_task(task, base_model, cfg):
    """
    task:
      {
        "train": [{"input": grid, "output": grid}, ...],
        "test":  [{"input": grid}, ...]   # assume one test input here
      }
    """

    test_input = task["test"][0]["input"]

    # --------------------------------------------------
    # Stage 1: Per-task TTT
    # --------------------------------------------------
    ttt_examples = []

    for held_out_idx in range(len(task["train"])):
        held_out = task["train"][held_out_idx]
        context_pairs = [
            task["train"][j]
            for j in range(len(task["train"]))
            if j != held_out_idx
        ]

        base_item = {
            "context_pairs": context_pairs,
            "pseudo_test_input": held_out["input"],
            "target_output": held_out["output"],
        }

        aug_items = build_ttt_augmentations(
            base_item,
            use_all_d4=True,
            random_color_permutations=cfg.ttt_num_color_perms,
            random_demo_reorders=cfg.ttt_num_reorders,
            traversals=cfg.ttt_traversals,  # usually ["row_by_row"]
        )
        ttt_examples.extend(aug_items)

    adapter = finetune_lora(
        base_model=base_model,
        examples=ttt_examples,
        lr=8e-4,
        epochs=35,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules="all-linear",
        dtype="bfloat16",
        dynamic_batching=True,
    )

    adapted_model = attach_adapter(base_model, adapter)

    # --------------------------------------------------
    # Stage 2: Candidate generation
    # --------------------------------------------------
    raw_candidates = []

    gen_views = sample_generation_views(
        task=task,
        num_views=18,
        include_d4=True,
        include_color_permutation=True,
        include_demo_reorder=True,
        traversal="row_by_row",
    )

    for view in gen_views:
        serialized_input = serialize_task_for_inference(
            task=view.transformed_task,
            test_input=view.transformed_test_input,
            traversal="row_by_row",
        )

        beams = beam_search_generate(
            model=adapted_model,
            serialized_input=serialized_input,
            beam_size=10,
            use_cache=True,
        )

        for beam in beams:
            grid = decode_output_tokens_to_grid(
                beam.tokens,
                traversal="row_by_row"
            )
            if grid is None:
                continue

            grid_original = invert_view_on_output(grid, view)

            raw_candidates.append({
                "grid": grid_original,
                "beam_logprob": beam.cum_logprob,
                "source_view": view.metadata,
            })

    candidates = deduplicate_candidates(raw_candidates)

    # --------------------------------------------------
    # Stage 3: Filtering
    # --------------------------------------------------
    candidates = [
        c for c in candidates
        if passes_color_filter(task, c["grid"])
        and passes_size_filter(task, c["grid"], test_input)
        and passes_inclusion_filter(task, c["grid"], test_input)
    ]

    # --------------------------------------------------
    # Stage 4: Symmetry-aware scoring
    # --------------------------------------------------
    scored = []

    for cand in candidates:
        total_score = 0.0

        for d4_transform in all_d4_transforms():
            for traversal in cfg.scoring_traversals:
                task_t = apply_transform_to_task(task, d4_transform)
                cand_t = apply_transform_to_grid(cand["grid"], d4_transform)

                x = serialize_task_for_scoring(
                    task=task_t,
                    test_input=task_t["test"][0]["input"],
                    traversal=traversal,
                )
                y = serialize_output_grid(cand_t, traversal=traversal)

                ll = teacher_forced_loglikelihood(
                    model=adapted_model,
                    encoder_input=x,
                    decoder_target=y,
                )
                total_score += ll

        scored.append({
            **cand,
            "score": total_score,
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    # --------------------------------------------------
    # Stage 5: Top-2 outputs
    # --------------------------------------------------
    top2 = []
    seen = set()
    for item in scored:
        key = canonical_grid_key(item["grid"])
        if key in seen:
            continue
        seen.add(key)
        top2.append(item["grid"])
        if len(top2) == 2:
            break

    detach_adapter(base_model, adapter)
    return top2
```

---

# Default config to start with

```yaml
model:
  backbone: google/long-t5-tglobal-base
  encoder_attention: transient_global
  relative_attention_max_distance: 1024
  local_radius: 1024
  global_block_size: 4

ttt:
  enabled: true
  lr: 8.0e-4
  epochs: 35
  dtype: bfloat16
  batch_size_start: 4
  grad_accum_start: 1
  lora_rank: 8
  lora_alpha: 16
  lora_dropout: 0.0
  target_modules: all-linear
  traversals: [row_by_row]
  use_all_d4: true
  use_color_permutations: true
  use_demo_reordering: true

generation:
  num_aug_views: 18
  traversal: row_by_row
  beam_size: 10
  use_cache: true

filtering:
  color_consistency: true
  fixed_size_consistency: true
  input_output_ratio_consistency: true
  inclusion_filter: true
  d4_aware_inclusion: true

scoring:
  use_symmetry_aware_loglikelihood: true
  d4_views: all
  traversals: [row_by_row]   # switch to [row_by_row, snake] if matching formula
  return_top_k: 2
```

---

# Optional extras

## 1. Retrieval-augmented hints

The report describes a vector-memory of ARC tasks using encoder mean-pooled embeddings. This can be added later if you want cross-task retrieval hints during TTT or decoding.

## 2. Speculative decoding

They also describe a lightweight speculative decoder based on a **12-symbol transition matrix over token pairs**, with reported speedup around **1.598x**. This is interesting, but it is a secondary optimization on top of the main pipeline above.

## 3. Do not replace beam search with BFS/DFS initially

The report tried BFS/DFS threshold pruning and found that final submissions still favored beam search, because very low-probability correct solutions could survive to top ranks after scoring. 

---

# Practical recommendation

If you want the **closest drop-in implementation** for your current T5/LongT5 ARC pipeline, do this first:

1. add **LoRA TTT**
2. generate **18 augmented views**
3. run **beam size 10**
4. invert augmentations and deduplicate
5. apply the three filters
6. score each candidate by **sum of teacher-forced log-likelihoods over D4 transforms**
7. return top 2

That is the core inference-time algorithm described in the uploaded report.

If you want, I can turn this into a more literal implementation spec with exact Python class/function skeletons for Hugging Face Transformers + PEFT.

[1]: https://huggingface.co/google/long-t5-tglobal-base?utm_source=chatgpt.com "google/long-t5-tglobal-base"
