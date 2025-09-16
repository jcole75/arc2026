
### **Corrected Technical Description (Using Your Project's Tokens)**

This document describes the Draft-then-Refine system as implemented in your project. The system teaches a Sequence-to-Sequence (Seq2Seq) model how to correct and improve an answer ("draft") in the context of an original prompt.

### **Phase 1: Training - Teaching the "Refine" Skill**

The goal is to transform a standard prompt-answer dataset into a new dataset of "correction tasks."

#### **1.1. Prerequisites**

*   **Base Dataset:** A collection of `(prompt, correct_answer)` pairs.
*   **Seq2Seq Model:** A Transformer-based Seq2Seq model (e.g., T5).
*   **Markers & Keywords:** A set of unique plain-text strings that structure the refinement task. These are not special tokens added to the vocabulary but are treated as regular text by the tokenizer.

#### **1.2. Core Components: Markers and Keywords**

Your system uses the following plain-text markers:

*   **Separator (`SEP`):** ` ||| ` (space, two pipes, space)
*   **Prefix (`REFINE_PREFIX`):** `refine:`
*   **Draft Start (`DRAFT_START`):** `<<<DRAFT>>>`
*   **Draft End (`DRAFT_END`):** `<<<END_DRAFT>>>`
*   **Final Prefix (`FINAL_PREFIX`):** `final:`

#### **1.3. Algorithm: Data Transformation**

For a designated fraction of your training data:

1.  **Select a Training Pair:** Start with a `(prompt, correct_answer)` pair.

2.  **Generate a Corrupted "Draft":** Create an imperfect version of the `correct_answer`. Masking is applied at the level of model tokens when a tokenizer is available, with a safe fallback:
    *   Tokenizer‑aware path (default): use the model tokenizer with offsets to identify subword tokens inside the answer string and replace a random fraction with a single mask marker (see Tokenizer note below). This can place masks inside a row (e.g., `33<MASK>3`).
    *   Fallback path: when a tokenizer is not available, split the answer on spaces and replace a fraction of whitespace‑separated tokens with a mask marker. For ARC‑formatted answers, each whitespace token corresponds to a full row, so this fallback masks whole rows.
    *   The corruption fraction can be scheduled to decrease as training progresses (e.g., from 50% down to 10%).
    
    Notes on granularity:
    - We do not mask the entire answer; corruption selects individual tokens.
    - With tokenizer‑aware masking, a numeric sequence like `3333` may be split into multiple sub‑tokens, and any of those sub‑tokens can be masked individually.
    - With the whitespace fallback, a contiguous sequence like `3333` is treated as one token (a whole row in ARC’s text format) and is replaced as a unit when selected.

3.  **Construct the Final Training Record:** Assemble the new training example according to a strict format.

    *   **Input (`prompt` field for the model):**
        ```
        [Original Prompt]  |||  refine: <<<DRAFT>>> [Draft Answer] <<<END_DRAFT>>> final:
        ```
    *   **Output (`target` field for the model):**
        ```
        [Original Correct Answer]
        ```

#### **1.4. Example of a Single Training Transformation**

*   **Original Record:**
    *   `prompt`: `"solve: train input1 111 output1 222. test tinput1 333 toutput1"`
    *   `correct_answer`: `"4 1 4 3333 3333 3333 3333"`

*   **Step 1: Generate Draft (e.g., 40% mask)**
    *   `draft_answer`: `"4 1 [MASK] 3333 [MASK] 3333 [MASK]"`

*   **Step 2: Assemble Final Record**
    *   **Final Input:** `"solve: train input1 111 output1 222. test tinput1 333 toutput1 ||| refine: <<<DRAFT>>> 4 1 [MASK] 3333 [MASK] 3333 [MASK] <<<END_DRAFT>>> final:"`
    *   **Final Target:** `"4 1 4 3333 3333 3333 3333"`

The model is trained on these examples, learning to associate the `refine: <<<DRAFT>>> ... final:` pattern with the task of fixing the enclosed content.

---

### **Phase 2: Inference - Applying the "Refine" Skill Iteratively**

During inference, this learned skill is applied in a loop to improve the model's own initial guess.

#### **2.1. Algorithm: Iterative Refinement**

1.  **Step 0: Baseline Generation (Create Initial Draft)**
    *   Feed the model the user's raw prompt (with no refiner markers).
    *   **Input:** `[User Prompt]`
    *   **Output:** The model's first answer, `initial_answer`. This becomes **`draft_1`**.

2.  **Refinement Loop (for `N` steps):**
    *   For `step` from 1 to `N`:
        a. **Construct the Refiner Prompt:** Use the **exact same format** from training. The draft is the output from the *previous* step.
           *   **Input for Step `i`:** `[User Prompt]  |||  refine: <<<DRAFT>>> [draft_i] <<<END_DRAFT>>> final:`

        b. **Run Generation:** Feed this new prompt to the model.
           *   **Output:** The model's refined answer. This becomes **`draft_i+1`**.

        Masking at inference: by default, drafts are not masked during the iterative loop. When the optional Refine‑After‑Vote enhancement enables masking, it uses the same tokenizer‑aware masking as training (with the same whitespace fallback when a tokenizer is not available).

3.  **Final Output:** The last generated draft (`draft_N+1`) is the final answer.

#### **2.2. Example of an Inference Flow (2 Steps)**

1.  **Baseline Generation:**
    *   **Model Input:** `"solve: test tinput1 888 toutput1"`
    *   **Model Output:** `"9 3 3 888 888 888"` -> This is **`draft_1`**.

2.  **Refinement Step 1:**
    *   **Model Input:** `"solve: test tinput1 888 toutput1 ||| refine: <<<DRAFT>>> 9 3 3 888 888 888 <<<END_DRAFT>>> final:"`
    *   **Model Output:** `"9 3 3 888 808 888"` -> This is **`draft_2`**.

3.  **Refinement Step 2:**
    *   **Model Input:** `"solve: test tinput1 888 toutput1 ||| refine: <<<DRAFT>>> 9 3 3 888 808 888 <<<END_DRAFT>>> final:"`
    *   **Model Output:** `"9 3 3 888 808 888"` -> This is **`draft_3`**.

4.  **Termination:** The final answer is `draft_3`. The model's output has converged.

---

### **Exact Prompt Format (Used In Code)**

The training transformation and the inference refiner loop both use the exact same plain‑text format. Whitespace and tokens matter.

- Separator: one space, two pipes, one space → ` ||| `
- Prefixes and markers: `refine:` then `<<<DRAFT>>>` … `<<<END_DRAFT>>>` then `final:`
- Single spaces around the draft markers and after colons, exactly as shown.

Format for the model input used by both training (with masked drafts) and inference (with generated drafts):

```
[Original Prompt]  |||  refine: <<<DRAFT>>> [Draft Text] <<<END_DRAFT>>> final:
```

Examples:

- Training input (masked draft):
```
solve: train input1 111 output1 222. test tinput1 333 toutput1  |||  refine: <<<DRAFT>>> 4 1 [MASK] 3333 [MASK] 3333 [MASK] <<<END_DRAFT>>> final:
```

- Inference step input (draft from previous generation):
```
solve: test tinput1 888 toutput1  |||  refine: <<<DRAFT>>> 9 3 3 888 808 888 <<<END_DRAFT>>> final:
```

The target/label during training remains the uncorrupted correct answer string. No other labels (e.g., `DRAFT:` or `REFINE:`) are used anywhere — only the tokens above.

Tokenizer note about mask markers:
- The refiner uses a single‑token mask marker when available. Preference order: `tokenizer.mask_token`, then `<mask>`, then `<extra_id_0>`. If none exists, it falls back to the plain text string `[MASK]`.
- Double‑check results for common model families:
  - CodeT5 (e.g., `Salesforce/codet5-small`): no `[MASK]`, but has `<mask>` and `<extra_id_0>`.
  - T5 (e.g., `t5-small`): no `[MASK]`, uses `<extra_id_0>`‑style sentinel tokens.
  - Qwen (e.g., `Qwen/Qwen3-0.6B`): no `[MASK]`.
- When a dedicated mask token exists, drafts use it to ensure the mask is a single tokenizer token. Otherwise, the fallback `[MASK]` is treated as ordinary text and may be split by the tokenizer.

---

### **Config Example (Python dict, not YAML)**

Add a `refine` block under a model’s `training` section in `src/modules/config/models.py`:

```
'training': {
    # ... existing training knobs ...
    'refine': {
        'enabled': True,
        'train_prob': 0.20,          # fraction of TTT rows converted to refine pairs
        'iterative_steps': 2,        # refine passes at inference
        'mask_frac_start': 0.50,     # corruption schedule start
        'mask_frac_end': 0.10,       # corruption schedule end
        'arc_only': True,            # restrict refine training to ARC prompts (start with "solve:")
    'add_confidence_masks': True # reserved flag (not required)
    }
}
```

Notes:
- Training data transformation happens in `src/main.py` and is skipped on TPU.
- Inference refine now uses the `inference.refine.during.enabled` knob. If that key is missing we fall back to `training.refine.enabled`. Override it when you want to disable refinement at inference time without changing training.
- Masking granularity is tokenizer‑level when possible (both in training `apply_refine_training` and the optional Refine‑After‑Vote masking). If loading a tokenizer fails, it falls back to whitespace‑token masking.

---

### **Refine-After-Vote (End-of-Run Enhancement)**

This optional phase refines the top-K voted predictions per task just before writing the final submission.

Config (under a model’s `inference`):

```
'refine': {
    'during': {
        'enabled': True,      # inference-time refine knob (defaults to training.refine.enabled)
        # Optional overrides: 'iterative_steps', 'num_beams', 'temperature', etc.
    },
    'after_vote': {
        'enabled': True,
        'model_path': None,       # override refine model; defaults to first in MODEL_PATHS
        'top_k': 1,               # number of top-voted unique predictions to refine per task
        'iterative_steps': None,  # override number of refine passes for this phase
        'apply_masking': False,   # when True, mask drafts before refining
        'mask_frac_start': None,  # corruption schedule start; fallback to training.refine when None
        'mask_frac_end': None,    # corruption schedule end; fallback to training.refine when None
        'add_confidence_masks': False, # reserved flag; not implemented
        # optional overrides for generation during refine
        'temperature': None,
        'num_beams': None,
        'top_p': None,
        'top_k_sampling': None,
    }
}
```

Behavior:
- Picks the `model_path` (or the first `MODEL_PATHS`) to run the refiner loop.
- If `model_path` is not provided and a fine-tuned model exists at `RELOAD_PATH` (default `./model_fine_tuned`), it uses that path instead. Set `PRESERVE_FINETUNED_MODEL=true` to ensure the model files remain available.
- For each task, takes the top-K voted unique predictions, constructs refiner prompts using the exact tokens:
  `[prompt]  |||  refine: <<<DRAFT>>> [draft_text] <<<END_DRAFT>>> final:`
- If `apply_masking` is True, drafts are masked using `mask_frac_start/end` (sampled per item).
- Generation overrides (temperature, num_beams, top_p, top_k_sampling) apply only to this phase.
- Refined outputs are decoded to grids and appended back to the vote pool for the final submission.
