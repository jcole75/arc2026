# Handling of Multiple Test Items in ARC Challenges

This document outlines the process by which the ARC Prize 2025 solution handles challenges that contain multiple test input/output pairs. This is a crucial aspect of the data pipeline, ensuring that each test case within a challenge is appropriately processed and that predictions are correctly aggregated for submission.

## Core Problem

An ARC challenge in the raw dataset (e.g., `c1234567.json`) can have a single set of training examples but multiple independent test examples. For instance:

```json
{
  "train": [
    {"input": [[1]], "output": [[2]]},
    {"input": [[3]], "output": [[4]]}
  ],
  "test": [
    {"input": [[5, 5]]}, // Test item 0 (output is unknown and to be predicted)
    {"input": [[7, 7, 7]]}  // Test item 1 (output is unknown and to be predicted)
  ]
}
```

The goal is to generate predictions for *both* test item 0 and test item 1, and then format them correctly in the `submission.json` file under the original challenge ID.

## Processing Pipeline

The system handles this through a multi-stage process:

1.  **Data Loading (`src.modules.data_loader.load_data`):**
    *   When a challenge with multiple test items is loaded, the `load_data` function effectively "unrolls" or "splits" it into multiple individual "tasks."
    *   Each original test item becomes the basis for a new, distinct task key. This is typically done by appending an index to the original challenge ID (e.g., `c1234567_0`, `c1234567_1`).
    *   Crucially, each of these new "tasks" inherits the *complete set of training examples* from the original challenge. However, its "test" component will contain *only one* of the original test inputs.
    *   Example:
        *   `processed_tasks['c1234567_0']` will contain all training examples and `test: [{"input": [[5, 5]]}]`.
        *   `processed_tasks['c1234567_1']` will contain all training examples and `test: [{"input": [[7, 7, 7]]}]`.

2.  **Dataset Generation (`src.modules.dataset_generator.make_datasets`):**
    *   The `make_datasets` function receives the dictionary of these "split" tasks from the data loader.
    *   It iterates through each task key (e.g., `c1234567_0`, then `c1234567_1`).
    *   For each such task, it calls augmentation functions (like `src.modules.transformations.get_n_augs`). These augmentation functions, and subsequently the prompt generation logic (`src.modules.grid_utils.makeprompt`), operate on a task structure that now has only a single test input.
    *   This means that TTT (Test-Time Training) items and Inference Dataset items are generated specifically for each original test input, using the full context of the original training examples.

3.  **Inference:**
    *   The model performs inference on prompts generated from these individual, single-test-item tasks.
    *   Predictions are therefore generated for each original test item, associated with their "split" task keys (e.g., predictions for `c1234567_0` and `c1234567_1`).

4.  **Submission Handling (`src.modules.submission_handler.make_submission`):**
    *   The `make_submission` function receives a dictionary of predictions, where keys are the "split" task keys (e.g., `c1234567_0`, `c1234567_1`).
    *   It uses a utility (like `keysplit`) to parse these task keys and extract the original base challenge ID (e.g., `c1234567`) and the test item index (0, 1).
    *   It then groups all predictions belonging to the same base challenge ID.
    *   The predictions are ordered according to their original test item index.
    *   The final `submission.json` is structured with the base challenge ID as the key, and the value is a list of prediction attempts, where each element in the list corresponds to an original test item in its original order.
    *   Example `submission.json` structure:
        ```json
        {
          "c1234567": [
            { // Predictions for original test item 0 (from c1234567_0)
              "attempt_1": [[6, 6]],
              "attempt_2": [[0]]
            },
            { // Predictions for original test item 1 (from c1234567_1)
              "attempt_1": [[8, 8, 8]],
              "attempt_2": [[0]]
            }
          ]
        }
        ```

## Why this approach?

*   **Isolation:** Each test item is treated as a distinct problem instance for augmentation and prompt generation, ensuring that the specific input grid of one test item doesn't interfere with or get mixed into the prompt for another.
*   **Full Training Context:** Each "split" task still retains access to all original training examples, allowing the model to learn the underlying transformation rules comprehensively for each test case.
*   **Compatibility:** This approach allows the core augmentation and inference logic to be designed around a simpler "one task, one test input" model, while still supporting the more complex multi-test item challenges.
*   **Correct Submission Format:** The re-grouping at the submission stage ensures compliance with the ARC competition's expected format.

## Testing

The `test_dataset_simple.py` script includes a test named `test_multi_test_item_conceptual_pipeline`. This test specifically verifies the conceptual flow:
1.  It mocks a raw challenge with multiple test items.
2.  It simulates the `data_loader`'s splitting behavior.
3.  It generates prompts for each "split" task.
4.  It asserts that each generated prompt correctly contains the input for its corresponding test item and does not contain inputs from other test items of the same original challenge.

This ensures that the fundamental logic for handling multiple test inputs by splitting them into individual processing units is sound. The end-to-end `test_run.py` further validates this by producing a submission file that correctly structures predictions for multi-test item challenges.
