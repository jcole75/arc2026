# Qwen3.5-9B FP8 L4 matrix audit

This audit covers the completed four-arm run `vast_l4_9b_fp8_matrix_20260907`. It is a **public TRAINING15** experiment. The model saw no query labels: the host scored each delivered candidate against `data/arc-agi-2_training_solutions.json` after generation, and a candidate entered an ensemble only when its record had `training_ok: true`.

The frozen panel contains 15 tasks and one query per task. The four arms each used one L4 and 15 concurrent requests:

| Arm | Training-verified programs | Query top-1/top-2 | Startup-inclusive time | Reported tokens | Tokens/item | Incomplete-usage flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `9b_text` | 3/15 | 3/15 · 3/15 | 1,284.3 s | 64,162 | 4,277 | 25 |
| `9b_images` | 2/15 | 2/15 · 2/15 | 1,284.3 s | 80,793 | 5,386 | 23 |
| `9b_text_mtp` | 2/15 | 2/15 · 2/15 | 1,284.3 s | 97,870 | 6,525 | 24 |
| `9b_images_mtp` | 2/15 | 2/15 · 2/15 | 1,370.1 s | 71,650 | 4,777 | 25 |

The independently recalculated query matches are:

- `9b_text`: `332efdb3`, `d4c90558`, `4258a5f9`
- `9b_images`: `d4c90558`, `22168020`
- `9b_text_mtp`: `4258a5f9`, `22168020`
- `9b_images_mtp`: `22168020`, `1a07d186`

The best single arm is text at 3/15. MTP did not improve either modality. The image arm found one different task, `1a07d186`, but its lower standalone score means the visual path did not help enough to compensate for its weaker proposal yield.

## Fixed two-slot pairs

For each fixed pair, the first arm is the primary slot. Primary top-1 counts exact query matches from that arm. Top-2 is the union of exact matches from both arms; a missing or training-failing program contributes no candidate. `both slots valid` counts tasks where both arms delivered training-verified programs, and is reported to make missing-slot behavior explicit.

| Primary | Secondary | Primary top-1 | Top-2 union | Both slots valid |
| --- | --- | ---: | ---: | ---: |
| `9b_text` | `9b_images_mtp` | **3/15** | **5/15** | 0 |
| `9b_text` | `9b_images` | 3/15 | 4/15 | 1 |
| `9b_text` | `9b_text_mtp` | 3/15 | 4/15 | 1 |
| `9b_images` | `9b_text` | 2/15 | 4/15 | 1 |
| `9b_images` | `9b_text_mtp` | 2/15 | 3/15 | 1 |
| `9b_images` | `9b_images_mtp` | 2/15 | 3/15 | 1 |

The best fixed pair is therefore `9b_text` primary plus `9b_images_mtp` secondary. Its five exact tasks are `332efdb3`, `d4c90558`, `4258a5f9`, `22168020`, and `1a07d186`. The pair's two arms did not both verify on any task; its gain comes from complementary successful tasks, not two independent valid answers on the same task.

## Predefined vote selector

The selector groups identical query grids across the four arms and ranks groups by:

1. number of training-verified programs supporting the grid;
2. total supporting count; and
3. fixed arm order `9b_text`, `9b_images`, `9b_text_mtp`, `9b_images_mtp`.

It retains at most two groups. In this run every task with a valid candidate had only one distinct valid grid, so the selector had no task with two distinct answer groups. It scores **5/15 top-1 and 5/15 top-2**, exactly matching the best fixed pair. Consensus did not add a solve or create a second answer.

The vote-supported task set is the same five tasks listed above. On the other ten tasks, every arm either failed training verification or delivered no complete candidate, so voting had no evidence to combine.

## Wall time, throughput, and energy accounting

The four servers were started in sequence on four separate L4s, while the resulting task runs overlapped. The first arm marker was `1788816034.546`; the last arm reached its terminal marker at `1788817695.156`. Thus the measured end-to-end matrix wall time, including the startup stagger, was **1,660.6 seconds (27.68 minutes)** for 60 arm-task samples. The last server became ready 468.5 seconds after the first arm started.

The sum of the four startup-inclusive arm windows is **5,223.0 seconds (87.05 minutes)**. That is the appropriate figure if the four arms are serialized onto one GPU; it is not the observed elapsed wall time because the L4 arms overlapped. The recorded per-arm windows were 1,284.3, 1,284.3, 1,370.1, and 1,284.3 seconds.

For a warm-server estimate, subtracting measured startup gives roughly 1,190–1,191 seconds of generation per 15-task arm. Assuming all four warm L4s stay equally busy, 60 samples would take about 1,191.2 seconds, or **19.85 minutes**, corresponding to **181.3 samples/hour**. The measured matrix rate including startup and stagger was **130.1 samples/hour**. These are sample-throughput figures, not correct-solve rates; the observed correct top-2 yield was five tasks per matrix.

The four arm-active windows account for 1.451 GPU-hours. Billing four GPUs for the full 27.68-minute wall interval would be 1.845 GPU-hours. At an illustrative 72 W per L4, those correspond to 0.104 kWh and 0.133 kWh of GPU-only energy, respectively. This is an assumption-based lower bound and excludes host power, cooling, provider overhead, and idle allocation billing.

## Token accounting

The receipts report 237,572 prompt tokens and 76,903 completion tokens, 314,475 total reported tokens across 60 completed arm-task records, or 5,241 reported tokens per item. The arms contain 97 usage-incomplete stage flags in total (23 + 25 + 25 + 24), so the totals are lower bounds for those stages. The full per-arm token fields and the frozen input hashes are in [the machine-readable audit](opencode_9b_l4_matrix_20260907.json).

## Decision

This exact four-way pseudocode matrix should not be expanded. Four replicas produced a high sample rate, but only 3/15 from the best single arm and 5/15 from the best two-slot composition. The predefined vote did not improve on that pair, and the valid outputs were sparse rather than mutually reinforcing.

A **single focused native-code 9B test is still justified** because it is cheap enough to run and could remove the pseudocode/code handoff cost while preserving the same host verifier. It should use the text configuration first, measure independently delivered code candidates, and compare score per startup-inclusive hour against the current `9b_text` baseline. A second full four-arm matrix is not justified until that native-code test shows a real accuracy or solve-rate gain.

No public-evaluation item score or public-evaluation query label was used in this audit.
