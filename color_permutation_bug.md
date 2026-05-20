# NVARC Color Permutation Bug And Rebuild Status

## Summary

The public NVARC augmented dataset appears to contain a serious color
augmentation bug. The published SDG builder creates a shuffled list of ARC colors
but applies it in-place one old color at a time:

```python
def color_mapping(grid, mapping):
    for old_color, new_color in enumerate(mapping):
        grid[grid == old_color] = new_color
    return grid
```

This is not a simultaneous color permutation. If color `0` is first changed to
`1`, and color `1` is later changed to `2`, the cells originally changed from
`0` to `1` are changed again. A cyclic mapping such as
`[1,2,3,4,5,6,7,8,9,0]` collapses every color to `0`.

The correct implementation is either array indexing or copy-then-rewrite:

```python
mapped = np.asarray(permutation, dtype=int)[grid]
```

or:

```python
src = grid.copy()
for old_color, new_color in enumerate(mapping):
    grid[src == old_color] = new_color
```

## Evidence

The problematic source is in:

`/media/jcole75/8T/1aaa-2026-arc-data/sources/repos/NVARC/SDG/scripts/build_datasets.py`

Relevant lines:

- `color_mapping`: lines 35-38.
- shuffled mapping construction: lines 49-52.
- same mapping applied to input and output: lines 68-70.

Two local reports were generated under:

`/media/jcole75/8T/1aaa-2026-arc-data/reports/`

### Exact synthetic replay

Report:

`nvarc_color_aug_collapse_exact_synthetic.json`

This replayed NVARC's sampling seeds from the raw synthetic pair files and
compared intended simultaneous color permutations against the sequential
in-place result.

`nvarc_full`:

- Reconstructed valid rows: 1,785,989.
- Rows with color-count collisions: 1,723,778, or 96.52%.
- Rows changed relative to the intended safe permutation: 1,783,756, or 99.88%.
- Average colors lost per row: 3.449.

`nvarc_training`:

- Reconstructed valid rows: 1,131,869.
- Rows with color-count collisions: 1,060,818, or 93.72%.
- Rows changed relative to the intended safe permutation: 1,130,489, or 99.88%.
- Average colors lost per row: 3.156.

### Rendered Arrow structural scan

Report:

`nvarc_augmented_color_collapse_structural_report.json`

This scanned the already-rendered augmented Arrow rows and counted obvious
structural symptoms. This is a lower bound because subtle color collisions can
still pass structural validation.

`nvarc_full`:

- Rows: 1,785,960.
- Obvious structurally bad rows: 25,560, or 1.43%.
- Rows with at least one single-color grid: 177,579, or 9.94%.
- Rows with at least one all-black grid: 43,855, or 2.46%.
- Rows where every grid in the episode is single-color: 549.
- Rows with only one or two colors across the whole episode: 17,708, or 0.99%.

`nvarc_training`:

- Rows: 1,132,633.
- Obvious structurally bad rows: 27,268, or 2.41%.
- Rows with at least one single-color grid: 184,463, or 16.29%.
- Rows with at least one all-black grid: 49,144, or 4.34%.

## Internal Pipeline Check

The internal `~/arc2026` augmentation paths do not appear to have this specific
bug.

Notebook-compatible NVARC path:

- `external/nvarc_notebook/arc_loader.py`
- `permute_mod()` uses `np.asarray(permutation)[a]` for 2D grids.
- Inversion uses `np.argsort(permutation)`.
- `ArcDataset.augment()` applies transpose, rotations, a safe color
  permutation, and train-example shuffle.

Internal NVARC helper path:

- `src/modules/dataset_generator.py`
- `_nvarc_transform_grid()` uses `np.asarray(permutation, dtype=int)[arr]`.
- `_build_nvarc_notebook_ttt_items()` and
  `_build_nvarc_notebook_inference_augs()` use this safe transform.

General augmentation framework:

- `src/modules/augmentation_framework.py`
- `_map_grid_colors()` uses a list comprehension:
  `[[cmap.get(v, v) for v in row] for row in g]`.
- `ColorAugmentation` and `CombinedAugmentation` build bijective forward and
  inverse maps.

So the public NVARC augmented corpus is suspect, but the internal runtime
augmentations are not obviously affected by the same in-place color collapse.

## Rebuild Proposal

### Goal

Rebuild the large NVARC-style augmented training corpus from clean sources,
using verified simultaneous color permutations, then replace downstream
pretraining shards that currently derive from the broken public augmented
dataset.

### Inputs

Primary sources:

- Raw NVARC synthetic pairs:
  `/media/jcole75/8T/1aaa-2026-arc-data/sources/extracted/nvarc-synthetic-puzzles`
- Cleaned NVARC artifacts and verified-family outputs already generated under:
  `/media/jcole75/8T/1aaa-2026-arc-data/work/verified/nvarc-generators`
- ARC-AGI-2 public training data and the existing 30-task eval holdout split.
- reARC eval and ARC 1.5 generator data already generated locally.
- Existing symbolic and code-bred 100k task datasets.

Avoid using the public `nvarc-augmented-puzzles` rows as training targets except
for format comparison and compatibility tests.

### Safe Augmentation Set

Recommended first rebuild:

- Dihedral transforms: 8 orientations.
- Simultaneous color permutations: full 10-color permutations applied by array
  indexing or copy-then-rewrite.
- Train example reordering.
- Pair resampling / holdout resplitting from complete synthetic families.

Optional second-stage lanes, behind separate dataset flags:

- Color shifts and color swaps from the internal framework.
- Notebook-faithful NVARC augmentations for direct compatibility with the Qwen
  runner.
- Combine/mixup/color-gradient only as ablation datasets, not mixed into the
  initial replacement corpus. They are reversible, but they move farther from
  the original NVARC distribution and should be evaluated separately.

### Validation Requirements

For every emitted row:

- Grid dimensions are 1..30.
- Colors are 0..9.
- Message roles alternate user/assistant.
- No duplicate input grids within an episode.
- No duplicate input with conflicting output.
- Outputs are not all identical.
- Reject all-single-color/single-shape degenerate episodes.
- Reject high input==output fraction.
- For augmented rows, assert the emitted color map is bijective on all colors
  used before augmentation.
- For color permutations, assert color cardinality is preserved for the set of
  colors used in the episode.
- For generated tasks with source transformer code, keep hard verification
  metadata and hash the source family/code.

### Output Targets

Produce both formats:

1. Arrow chat corpus matching NVARC:
   `puzzle_name`, `messages`.
2. Pretraining JSONL shards matching current internal loaders:
   `prompt`, `correct_answer`, plus metadata.

Suggested paths:

- `/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v1`
- `/home/jcole75/arc2026/data/pretraining/nvarc_augmented_rebuilt_v1`

The internal configs that currently point to
`data/pretraining/nvarc_augmented_codet5/...` can then be switched to the
rebuilt shard directory or to a single rebuilt shard for a controlled training
run.

### Initial Size Target

Start with a dataset comparable to the original NVARC training mix:

- `nvarc_full`: about 1.8M rows.
- Full root equivalent: about 3.2M rows.
- Include the new local generator/offspring rows as an additive lane, but keep
  provenance labels so they can be sampled up/down independently.

After a smoke train, scale up by adding more safe permutations/resplits from the
verified synthetic families.

### Proposed Build Order

1. Implement a clean augmented-corpus builder in the data repo.
2. Generate a 10k-row smoke rebuild and run structural plus color-cardinality
   validation.
3. Convert the smoke rebuild to internal pretraining JSONL and run a short
   loader/training smoke in `~/arc2026`.
4. Generate the full rebuilt corpus.
5. Build `legacy` and `nvarc_chat` pretraining shards.
6. Run side-by-side pretraining experiments:
   - old public NVARC augmented shard,
   - cleaned/rebuilt NVARC shard,
   - cleaned/rebuilt plus local generator offspring lane.

## Implemented Rebuild Pipeline

The clean rebuild builder has been implemented in the data repo:

`/media/jcole75/8T/1aaa-2026-arc-data/scripts/build_nvarc_augmented_rebuilt_v1.py`

Additional local documentation was added at:

`/media/jcole75/8T/1aaa-2026-arc-data/NVARC_REBUILD.md`

The output directory pattern is gitignored:

`/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v*/`

### Finalized rebuild policy

The rebuild is a new dataset, not an overwrite of the public augmented data.

Default output:

`/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v1`

Default split:

`nvarc_full`

Default sources:

- Raw NVARC synthetic `nvarc_training` pair families.
- Raw NVARC synthetic `nvarc_full` pair families.
- ARC-AGI-2 training challenges plus solutions.
- ARC-AGI-2 evaluation remaining 90 tasks, after the 30-task holdout split.
- Existing reARC eval generated task rows.
- Existing ARC 1.5 generated task rows.
- Existing 100k symbolic offspring task rows.
- Existing 100k code-bred offspring task rows.

The builder excludes task ids in:

`/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30/holdout_ids.txt`

It also rejects exact input/output pair hashes from the 30 held-out eval items.

The agreed weighting policy is 256 variations per distinct task when the source
is a raw or single-task row source. The reARC eval and ARC 1.5 files already
contain generated variations per generator, so those rows are included as
existing generated variations rather than posthoc-augmented again.

Safe posthoc augmentations are limited to:

- D4 geometry.
- Simultaneous bijective color permutations.
- Pair resampling.
- Train-pair reordering.

Every emitted training row has one held-out target pair, represented as the last
user/assistant pair in the NVARC-style chat row.

### Outputs

The builder writes:

- `nvarc_full/`: Hugging Face/Arrow split using the public NVARC chat schema.
- `tasks/tasks.jsonl.gz`: ARC-style task rows with train/test retained.
- `metadata/provenance.jsonl.gz`: source, split, pair indices, augmentation,
  and verification metadata.
- `reports/sample.html`: small visual sample report.
- `manifest.json`: settings, source counts, estimated counts, written counts,
  skip counts, and output paths.

The Arrow schema is:

```text
puzzle_name: string
messages: list<item: struct<content: string, role: string>>
```

### Full dry-run estimate

With defaults and 256 variations per task, the dry-run estimate is:

| Source | Rows |
| --- | ---: |
| `nvarc_training` | 12,118,272 |
| `nvarc_full` | 10,791,936 |
| `arc2_training` | 256,000 |
| `arc2_eval_remaining90` | 23,040 |
| `re_arc_eval` | 91,765 |
| `arc_one_point_five` | 89,221 |
| `symbolic_offspring` | 25,600,000 |
| `code_offspring` | 25,600,000 |
| **Total** | **74,570,234** |

At the default shard size of 125,000 rows, this is 597 Arrow shards.

### Smoke build

Smoke command:

```bash
.venv/bin/python scripts/build_nvarc_augmented_rebuilt_v1.py \
  --output-dir work/smoke_nvarc_augmented_rebuilt_v1 \
  --max-distinct-per-source 2 \
  --force \
  --progress-every 1024
```

Smoke output:

`/media/jcole75/8T/1aaa-2026-arc-data/work/smoke_nvarc_augmented_rebuilt_v1`

Smoke validation:

- Arrow rows: 3,952.
- Task JSONL rows: 3,952.
- Provenance JSONL rows: 3,952.
- Skips: 0.
- Exact duplicate input with conflicting output rows: 0.
- D4 geometry counts balanced across posthoc-augmented source groups.
- `py_compile` and `git diff --check` passed.

The data repo virtualenv does not currently include `datasets`, so the smoke
Arrow validation used pyarrow directly. The builder still writes
`dataset_info.json` and `state.json` for standard `datasets.load_from_disk()`
use in an environment with `datasets` installed.

### Full build run

The full build has been started in a detached tmux session:

```bash
tmux attach -t nvarc_rebuild_v1
```

Log:

```bash
tail -f /media/jcole75/8T/1aaa-2026-arc-data/work/logs/nvarc_augmented_rebuilt_v1_20260505_152755.log
```

Command running in tmux:

```bash
.venv/bin/python scripts/build_nvarc_augmented_rebuilt_v1.py \
  --output-dir nvarc_augmented_rebuilt_v1 \
  --progress-every 50000
```

At last check on May 5, 2026, the run was alive, had written 1,300,000 rows,
and the output directory was about 4.4G:

```text
rows_written=1300000
estimated_rows_total=74570234
rows_per_second=507.977
output_size=4.4G
```

## Resolved Decision

We are not trying to exactly match NVARC's original damaged row-count
distribution. The rebuilt corpus is a new clean continuation dataset with a
consistent variation policy: 256 variations per distinct task where that is
well-defined, safe augmentations only, explicit provenance, and separate
metadata for every emitted row.

## Final Rebuild And Package Status

The full clean rebuild completed and was packaged as a private Hugging Face
dataset:

`https://huggingface.co/datasets/mindware/nvarc-augmented-rebuilt-v1`

Local package directory:

`/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v1_hf`

The dataset card now includes:

- exact replay statistics for the color permutation bug;
- structural smoke-check statistics across the public augmented splits;
- SVG visual examples of the in-place color-collapse mechanism;
- one real damaged released NVARC row;
- representative clean rebuilt source examples;
- source-composition statistics and what is new compared with the public NVARC
  augmented data.

Image assets:

- `nvarc_augmented_rebuilt_v1_hf/assets/color_permutation_bug_demo.svg`
- `nvarc_augmented_rebuilt_v1_hf/assets/public_nvarc_damaged_example.svg`
- `nvarc_augmented_rebuilt_v1_hf/assets/rebuilt_source_samples.svg`

### Final package numbers

| Metric | Value |
| --- | ---: |
| Training rows | 74,563,235 |
| Parquet shards | 597 |
| Source Arrow bytes | 189,495,639,058 |
| Packaged Parquet bytes | 25,019,493,458 |
| Compression | zstd level 3 |
| Compression ratio | 0.132 |
| Held-out eval tasks included separately | 30 |
| Exact held-out pair hashes excluded from training | 144 |

### Final rows by source

| Source | Rows |
| --- | ---: |
| `nvarc_training` | 12,116,492 |
| `nvarc_full` | 10,791,857 |
| `arc2_training` | 256,000 |
| `arc2_eval_remaining90` | 23,040 |
| `re_arc_eval` | 91,765 |
| `arc_one_point_five` | 89,221 |
| `symbolic_offspring` | 25,597,424 |
| `code_offspring` | 25,597,436 |

New local additions beyond the clean NVARC/ARC2-training rebuild account for
51,398,886 rows. The symbolic and code offspring sources contribute 51,194,860
of those rows.

### Final skips

The final build skipped 6,999 candidate rows because the whole emitted episode
became single-color:

| Source | Skipped rows |
| --- | ---: |
| `nvarc_training` | 1,780 |
| `nvarc_full` | 79 |
| `symbolic_offspring` | 2,576 |
| `code_offspring` | 2,564 |
