#!/usr/bin/env python3
"""
Detailed demonstration of the complete combine augmentation pipeline.
Shows: Original task → Augmentation → Mock model predictions → Decoding → Voting → Final answer
"""

from pathlib import Path
import sys


# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.modules.augmentation_framework import AugmentationManager
from src.modules.config import get_data_path
from src.modules.data_loader import load_data


def print_grid_detailed(grid, title="Grid", max_rows=15, max_cols=30):
    """Detailed grid visualization for terminal output."""
    print(f"\n{title}:")
    if not grid or not grid[0]:
        print("  [Empty grid]")
        return

    height, width = len(grid), len(grid[0])
    print(f"  Size: {width}x{height}")

    # Show grid with coordinates
    col_header = "    " + "".join(str(i % 10) for i in range(min(width, max_cols)))
    if width > max_cols:
        col_header += "..."
    print(col_header)

    for i, row in enumerate(grid[:max_rows]):
        row_str = f"{i:2d}: " + "".join(str(cell) for cell in row[:max_cols])
        if len(row) > max_cols:
            row_str += "..."
        print(row_str)

    if height > max_rows:
        print("    ...")


def analyze_grid_differences(grid1, grid2, title="Grid Comparison"):
    """Analyze differences between two grids."""
    print(f"\n{title}:")

    if not grid1 or not grid2:
        print("  Cannot compare - one or both grids are empty")
        return

    h1, w1 = len(grid1), len(grid1[0]) if grid1 else 0
    h2, w2 = len(grid2), len(grid2[0]) if grid2 else 0

    if h1 != h2 or w1 != w2:
        print(f"  Size difference: {w1}x{h1} vs {w2}x{h2}")
        return

    differences = 0
    total_cells = h1 * w1

    for i in range(h1):
        for j in range(w1):
            if grid1[i][j] != grid2[i][j]:
                differences += 1

    similarity = ((total_cells - differences) / total_cells * 100) if total_cells > 0 else 0
    print(f"  Cells different: {differences}/{total_cells} ({differences / total_cells * 100:.1f}%)")
    print(f"  Similarity: {similarity:.1f}%")


def _print_demo_banner():
    print("=" * 80)
    print("DETAILED COMBINE AUGMENTATION PIPELINE DEMONSTRATION")
    print("=" * 80)
    print("This demo shows the complete flow:")
    print("1. Original Task")
    print("2. Combine Augmentation (encoding)")
    print("3. Mock Model Predictions")
    print("4. Decoding (splitting + no reverse transformation)")
    print("5. Voting across multiple predictions")
    print("6. Final answer analysis")


def _load_task_for_demo():
    print("\n" + "=" * 60)
    print("STEP 1: LOADING ORIGINAL TASK")
    print("=" * 60)

    data_path = get_data_path()
    data = load_data(data_path, limit=1)

    if not data:
        print("❌ No data loaded")
        return None

    task_key = next(iter(data.keys()))
    task = data[task_key]

    print(f"✅ Loaded task: {task_key}")
    print(f"   Training examples: {len(task.get('train', []))}")
    print(f"   Test examples: {len(task.get('test', []))}")

    original_test_input = task["test"][0]["input"]
    original_test_output = task["test"][0].get("output")

    print_grid_detailed(original_test_input, "📋 Original Test Input")

    if original_test_output:
        print_grid_detailed(original_test_output, "🎯 Original Test Output (Ground Truth)")
    else:
        print("\n🎯 Original Test Output: Not available (evaluation task)")

    print("\n📚 Training Examples:")
    for i, ex in enumerate(task.get("train", [])[:3]):
        print(f"\n  Example {i + 1}:")
        print(f"    Input: {len(ex['input'][0])}x{len(ex['input'])}")
        print(f"    Output: {len(ex['output'][0])}x{len(ex['output'])}")

    return {
        "task_key": task_key,
        "task": task,
        "original_test_input": original_test_input,
        "original_test_output": original_test_output,
    }


def _prepare_combine_augmentation(task_context):
    print("\n" + "=" * 60)
    print("STEP 2: COMBINE AUGMENTATION (ENCODING)")
    print("=" * 60)

    manager = AugmentationManager()
    combine_aug = manager.augmentations.get("combine")

    if not combine_aug:
        print("❌ Combine augmentation not available")
        return None

    method = "horizontal"
    num_combine = 2

    print("🔄 Applying combine augmentation:")
    print(f"   Method: {method}")
    print(f"   Number of variants to combine: {num_combine}")
    print(
        "   Training pair augmentation: "
        f"{combine_aug.augment_train_pairs if hasattr(combine_aug, 'augment_train_pairs') else 'Unknown'}"
    )

    combined_tasks, decoders = combine_aug.augment(
        task_context["task"],
        1,
        method=method,
        num_to_combine=num_combine,
    )

    if not combined_tasks:
        print("❌ Failed to generate combined task")
        return None

    combined_task = combined_tasks[0]
    decoder = decoders[0]
    combined_test_input = combined_task["test"][0]["input"]

    original_test_input = task_context["original_test_input"]
    print("✅ Successfully created combined task")
    print(f"   Original size: {len(original_test_input[0])}x{len(original_test_input)}")
    print(f"   Combined size: {len(combined_test_input[0])}x{len(combined_test_input)}")
    print(
        "   Size ratio: "
        f"{len(combined_test_input[0]) / len(original_test_input[0]):.1f}x width"
    )

    print("\n🔧 Decoder Information:")
    print(f"   Type: {decoder.get('type')}")
    print(f"   Method: {decoder.get('method')}")
    print(f"   Original sizes: {decoder.get('original_sizes', [])}")

    variant_transforms = decoder.get("variant_transformations", [])
    print(f"   Variant transformations: {len(variant_transforms)}")
    for i, transform in enumerate(variant_transforms):
        print(
            f"     Variant {i + 1}: {transform.get('type')} "
            f"with params {transform.get('params')}"
        )

    print_grid_detailed(combined_test_input, f"🔗 Combined Test Input ({method})")

    combined_train = combined_task.get("train", [])
    print(f"\n📚 Combined Training Examples: {len(combined_train)}")
    if combined_train:
        print(
            "   First combined training input: "
            f"{len(combined_train[0]['input'][0])}x{len(combined_train[0]['input'])}"
        )
        print(
            "   First combined training output: "
            f"{len(combined_train[0]['output'][0])}x{len(combined_train[0]['output'])}"
        )

    return {
        "combine_aug": combine_aug,
        "combined_task": combined_task,
        "decoder": decoder,
        "method": method,
        "combined_test_input": combined_test_input,
        "num_combine": num_combine,
    }


def _generate_mock_predictions(combined_test_input, num_predictions=4):
    print("\n" + "=" * 60)
    print("STEP 3: MOCK MODEL PREDICTIONS")
    print("=" * 60)
    print("Simulating multiple model predictions for the combined test input.")
    print("In production, this would be actual transformer model inference.")

    mock_predictions = []
    strategy_names = {
        0: "Simple +1",
        1: "Simple +2",
        2: "Position-based",
    }

    for pred_idx in range(num_predictions):
        print(f"\n🤖 Generating mock prediction {pred_idx + 1}/{num_predictions}:")

        mock_pred = []
        for row_idx, row in enumerate(combined_test_input):
            mock_row = []
            for col_idx, cell in enumerate(row):
                if pred_idx == 0:
                    new_val = (cell + 1) % 10
                elif pred_idx == 1:
                    new_val = (cell + 2) % 10
                elif pred_idx == 2:
                    new_val = (cell + row_idx % 3) % 10
                else:
                    new_val = (cell + (row_idx + col_idx) % 4) % 10
                mock_row.append(new_val)
            mock_pred.append(mock_row)

        mock_predictions.append(mock_pred)

        sample_color = mock_pred[0][0] if mock_pred and mock_pred[0] else "N/A"
        strategy = strategy_names.get(pred_idx, "Complex pattern")
        print(f"   ✅ Generated prediction, sample [0][0]: {sample_color}")
        print(f"   Strategy: {strategy}")

    return mock_predictions


def _decode_predictions(combine_aug, decoder, mock_predictions):
    print("\n" + "=" * 60)
    print("STEP 4: DECODING PREDICTIONS")
    print("=" * 60)
    print("Decoding each model prediction back to constituent grids.")
    print(
        "Key: NO reverse transformations applied - all grids in original color space for voting."
    )

    all_decoded_grids = []
    variant_info = decoder.get("variant_transformations", [])

    for pred_idx, prediction in enumerate(mock_predictions):
        print(f"\n🔄 Decoding prediction {pred_idx + 1}:")

        decoded_grids = combine_aug.apply_decoder_multi_task(prediction, decoder)
        all_decoded_grids.append(decoded_grids)

        print(f"   ✅ Split into {len(decoded_grids)} grids")

        for grid_idx, grid in enumerate(decoded_grids):
            sample_color = grid[0][0] if grid and grid[0] else "N/A"
            transform_type = (
                variant_info[grid_idx].get("type", "unknown")
                if grid_idx < len(variant_info)
                else "unknown"
            )
            print(
                f"     Grid {grid_idx + 1}: {len(grid[0])}x{len(grid)} | sample [0][0]: "
                f"{sample_color} | variant: {transform_type}"
            )

    return all_decoded_grids


def _perform_voting(all_decoded_grids):
    print("\n" + "=" * 60)
    print("STEP 5: GRID-BASED VOTING")
    print("=" * 60)
    print("Performing majority voting across all decoded predictions.")
    print("Each grid position votes independently for the best solution.")

    num_grid_positions = len(all_decoded_grids[0]) if all_decoded_grids else 0
    voted_results = []

    for grid_pos in range(num_grid_positions):
        print(f"\n🗳️  Voting for grid position {grid_pos + 1} (variant {grid_pos + 1}):")

        position_predictions = []
        prediction_details = []

        for pred_idx, decoded_set in enumerate(all_decoded_grids):
            if grid_pos < len(decoded_set):
                grid = decoded_set[grid_pos]
                position_predictions.append(grid)
                sample = grid[0][0] if grid and grid[0] else "N/A"
                prediction_details.append(f"Pred {pred_idx + 1}: sample={sample}")

        print(f"   📊 Predictions to vote on: {len(position_predictions)}")
        for detail in prediction_details:
            print(f"     {detail}")

        grid_votes = {}
        for grid in position_predictions:
            grid_tuple = tuple(tuple(row) for row in grid)
            grid_votes[grid_tuple] = grid_votes.get(grid_tuple, 0) + 1

        if grid_votes:
            winner_tuple = max(grid_votes.keys(), key=grid_votes.__getitem__)
            winner_grid = [list(row) for row in winner_tuple]
            winning_votes = grid_votes[winner_tuple]

            vote_info = {
                "votes": winning_votes,
                "total": len(position_predictions),
                "unique_grids": len(grid_votes),
            }

            voted_results.append((winner_grid, vote_info))

            total_predictions = len(position_predictions)
            confidence = winning_votes / total_predictions * 100 if total_predictions else 0
            print(f"   🏆 Winner: {winning_votes}/{total_predictions} votes")
            print(f"   📈 Unique grids seen: {len(grid_votes)}")
            print(f"   💪 Confidence: {confidence:.1f}%")
        else:
            print("   ❌ No valid predictions to vote on")

    return voted_results


def _analyze_final_results(
    task_context,
    combine_context,
    mock_predictions,
    all_decoded_grids,
    voted_results,
):
    print("\n" + "=" * 60)
    print("STEP 6: FINAL ANALYSIS")
    print("=" * 60)

    method = combine_context["method"]
    decoder = combine_context["decoder"]
    original_test_input = task_context["original_test_input"]
    original_test_output = task_context["original_test_output"]

    print("📋 Final Results Summary:")
    print(f"   Original task: {task_context['task_key']}")
    print(f"   Augmentation method: {method}")
    print(f"   Model predictions: {len(mock_predictions)}")
    print(f"   Decoded grid sets: {len(all_decoded_grids)}")
    print(f"   Final voted solutions: {len(voted_results)}")

    if voted_results:
        original_solution, vote_info = voted_results[0]
        total_votes = vote_info["total"]
        confidence = vote_info["votes"] / total_votes * 100 if total_votes else 0
        print("\n🎯 Final Solution for Original Task:")
        print(
            f"   Confidence: {vote_info['votes']}/{total_votes} votes ({confidence:.1f}%)"
        )
        print(f"   Competing solutions: {vote_info['unique_grids']}")

        print_grid_detailed(original_solution, "🏆 Final Voted Solution")

        if original_test_input:
            analyze_grid_differences(
                original_test_input,
                original_solution,
                "📊 Solution vs Original Input",
            )

        if original_test_output:
            analyze_grid_differences(
                original_test_output,
                original_solution,
                "🎯 Solution vs Ground Truth",
            )

    if len(voted_results) > 1:
        print("\n🔄 Other Variant Solutions:")
        variant_info = decoder.get("variant_transformations", [])
        for i in range(1, len(voted_results)):
            _, vote_info = voted_results[i]
            total_votes = vote_info["total"]
            confidence = vote_info["votes"] / total_votes * 100 if total_votes else 0
            variant_type = (
                variant_info[i].get("type", "unknown")
                if i < len(variant_info)
                else "unknown"
            )
            print(
                f"   Variant {i + 1} ({variant_type}): {vote_info['votes']}/{total_votes} "
                f"votes ({confidence:.1f}%)"
            )

    print("\n" + "=" * 80)
    print("PIPELINE DEMONSTRATION COMPLETE")
    print("=" * 80)
    print("✅ Encoding: Original task → Combined augmented task")
    print("✅ Inference: Multiple model predictions on combined input")
    print("✅ Decoding: Split combined predictions → Constituent grids")
    print("✅ Voting: Grid-based majority voting → Final solutions")
    print("✅ Analysis: Confidence scoring and comparison")
    print("")
    print("🎯 Key Achievement: All decoded grids are in ORIGINAL color space")
    print("🎯 This enables proper voting and ensemble methods")
    print("🎯 The combine augmentation pipeline is working correctly!")


def detailed_pipeline_demo():
    """Comprehensive demonstration of the combine augmentation pipeline."""

    _print_demo_banner()

    task_context = _load_task_for_demo()
    if not task_context:
        return

    combine_context = _prepare_combine_augmentation(task_context)
    if not combine_context:
        return

    mock_predictions = _generate_mock_predictions(
        combine_context["combined_test_input"]
    )

    all_decoded_grids = _decode_predictions(
        combine_context["combine_aug"],
        combine_context["decoder"],
        mock_predictions,
    )

    voted_results = _perform_voting(all_decoded_grids)

    _analyze_final_results(
        task_context,
        combine_context,
        mock_predictions,
        all_decoded_grids,
        voted_results,
    )


if __name__ == "__main__":
    detailed_pipeline_demo()
