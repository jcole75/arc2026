#!/usr/bin/env python3
"""Test combine augmentation with the ACTUAL model pipeline and generate an HTML report.

Uses the real model infrastructure to get predictions and creates visualization similar
to test_combine_augmentation_visualization.py.
"""

import argparse
import ast
import base64
from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
import textwrap


try:
    from src.modules.augmentation_framework import AugmentationManager
    from src.modules.config import IS_LOCAL, MODEL_PATHS, MODEL_SETTINGS, get_data_path
    from src.modules.data_loader import load_data
    from src.modules.distributed_executor import predict_distributed
    from src.modules.grid_utils import is_grid
    from src.modules.scoring import rowwise_pixel_accuracy
    from src.modules.terminal_vis import draw_grid_terminal, visualize_task_terminal
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.modules.augmentation_framework import AugmentationManager
    from src.modules.config import IS_LOCAL, MODEL_PATHS, MODEL_SETTINGS, get_data_path
    from src.modules.data_loader import load_data
    from src.modules.distributed_executor import predict_distributed
    from src.modules.grid_utils import is_grid
    from src.modules.scoring import rowwise_pixel_accuracy
    from src.modules.terminal_vis import draw_grid_terminal, visualize_task_terminal


# Try to import visualization tools
try:
    import matplotlib

    from src.modules.visuals import plot_riddle_two_rows

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("⚠️  Visualization libraries (matplotlib) not available - will generate text-based report")


def create_grid_visualization(grid, title="Grid"):
    """Create a base64 encoded visualization of a single grid."""
    if not VISUALIZATION_AVAILABLE:
        return None

    if not grid or not grid[0]:
        # print(f"Warning: Empty grid provided for visualization: {title}")
        return None

    try:
        # Dynamic figure sizing
        height, width = len(grid), len(grid[0])
        fig_width = max(6, width * 0.4)
        fig_height = max(6, height * 0.4)
        fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))

        # Create the grid visualization
        arc_colors = [
            "#000000",
            "#0074D9",
            "#FF4136",
            "#2ECC40",
            "#FFDC00",
            "#AAAAAA",
            "#F012BE",
            "#FF851B",
            "#7FDBFF",
            "#870C25",
        ]

        for i in range(height):
            for j in range(width):
                try:
                    color_idx = int(grid[i][j]) % 10
                    ax.add_patch(
                        plt.Rectangle(
                            (j, height - 1 - i), 1, 1, facecolor=arc_colors[color_idx], edgecolor="black", linewidth=0.5
                        )
                    )
                except (ValueError, IndexError):
                    # print(f"Warning: Invalid cell value at [{i}][{j}]: {grid[i][j]} in {title}")
                    # Use black color for invalid values
                    ax.add_patch(
                        plt.Rectangle((j, height - 1 - i), 1, 1, facecolor="#000000", edgecolor="black", linewidth=0.5)
                    )

        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xticks([])
        ax.set_yticks([])

        # Convert to base64
        buffer = BytesIO()
        plt.savefig(buffer, format="png", bbox_inches="tight", dpi=72)
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close(fig)

        # print(f"✓ Created visualization for {title} ({width}x{height})")
        return img_base64
    except Exception as e:
        print(f"Failed to create grid visualization for {title}: {e}")
        import traceback

        traceback.print_exc()
        return None


def print_grid_summary(grid, title="Grid"):
    """Print grid summary info."""
    if not grid or not grid[0]:
        print(f"{title}: [Empty]")
        return

    height, width = len(grid), len(grid[0])
    sample = grid[0][0] if grid and grid[0] else "N/A"
    print(f"{title}: {width}x{height}, sample [0][0] = {sample}")


def run_actual_model_pipeline_with_visualization(task_key, task, output_dir):
    """Run combine augmentation with the actual model pipeline and collect results for visualization."""

    print(f"\n=== Testing Actual Model Pipeline on {task_key} ===")

    # Results to collect for HTML generation
    result = {
        "task_id": task_key,
        "original_task": task,
        "success": False,
        "error": None,
        "model_info": {},
        "augmentation_info": {},
        "predictions": [],
        "raw_output_grids": [],  # To store the large grids from the model
        "decoded_grids": [],
        "grid_details": [],
        "voting_results": {},
        "scoring_results": {},
        "steps": [],
    }

    # Check model configuration
    print("\n1. Model Configuration:")
    print(f"   Environment: {'Local' if IS_LOCAL else 'Production'}")
    print(f"   Model paths: {MODEL_PATHS}")

    if not MODEL_PATHS:
        error_msg = "No models configured"
        print(f"❌ {error_msg}")
        result["error"] = error_msg
        return result

    model_path = MODEL_PATHS[0]
    model_settings = MODEL_SETTINGS.get(model_path, {})
    print(f"   Using model: {model_path}")
    print(f"   Model settings available: {bool(model_settings)}")

    result["model_info"] = {"path": model_path, "is_local": IS_LOCAL, "settings_available": bool(model_settings)}
    result["steps"].append("✅ Model configuration loaded")

    # Terminal visualization of original task
    visualize_task_terminal(task, f"Original Task: {task_key}")

    # Generate combine augmentation
    print("\n2. Creating combine augmentation...")
    manager = AugmentationManager()
    combine_aug = manager.augmentations.get("combine")

    if not combine_aug:
        error_msg = "Combine augmentation not available"
        print(f"❌ {error_msg}")
        result["error"] = error_msg
        return result

    method = "horizontal"
    combined_tasks, decoders = combine_aug.augment(task, 1, method=method, num_to_combine=2)

    if not combined_tasks:
        error_msg = "Failed to generate combined task"
        print(f"❌ {error_msg}")
        result["error"] = error_msg
        return result

    combined_task = combined_tasks[0]
    decoder = decoders[0]

    print("✅ Generated combined task")
    # Terminal visualization of the combined task that the model will see
    visualize_task_terminal(combined_task, "Combined Task (Model Input)")

    result["combined_task"] = combined_task
    result["decoder"] = decoder
    result["augmentation_info"] = {"decoder_method": decoder.get("method")}
    result["steps"].append("✅ Combine augmentation created")

    # Manually prepare inference data to ensure the correct 'combine' decoder is used
    print("\n3. Manually preparing inference data...")
    inference_data_dict = {task_key: {"tasks": [combined_task], "decs": [decoder]}}
    print("✅ Inference data prepared for prediction")
    result["steps"].append("✅ Inference data manually prepared")

    # Run actual model prediction
    print("\n4. Running ACTUAL model inference...")

    raw_predictions = {}  # Define here to ensure it's in scope for later steps
    try:
        prediction_settings = {
            "eval_batch_size": 1,
            "num_beams": 3,
            "num_return_sequences": 3,
            "temperature": 1.0,
            "max_generation_length": 550,
            "use_mixed_precision_inference": True,
        }
        if model_settings:
            # ... (settings override logic remains the same)
            pass

        raw_predictions = predict_distributed(model_path, inference_data_dict, [task_key], prediction_settings)

        if not raw_predictions:
            result["error"] = "No predictions returned"
        else:
            result["steps"].append("✅ Model inference completed")
            print("✅ Received predictions from model")
            print(f"   Tasks with predictions: {list(raw_predictions.keys())}")

            # Show raw prediction structure and format it for the report
            if task_key in raw_predictions:
                task_predictions = raw_predictions.get(task_key, [])
                print(f"   Predictions for {task_key}: {len(task_predictions)}")

                # Format the predictions with an 'id' for the report
                formatted_predictions = []
                for pred_idx, pred in enumerate(task_predictions):
                    pred_info = {
                        "id": pred_idx + 1,
                        "num_texts": len(pred.get("texts", [])),
                        "decoder_keys": list(pred.get("decoder", {}).keys()),
                    }
                    if pred.get("texts"):
                        pred_info["sample_text"] = pred.get("texts", [""])[0][:100] + "..."
                    formatted_predictions.append(pred_info)
                result["predictions"] = formatted_predictions  # Assign the formatted list

    except Exception as e:
        result["error"] = f"Model inference failed: {e}"
        result["steps"].append("❌ Model inference failed")
        return result

    # Process predictions
    print("\n5. Processing model predictions...")

    try:
        final_decoded_grid = None
        all_decoded_candidates = []
        raw_output_grids_info = result["raw_output_grids"]
        grid_details = result["grid_details"]

        if task_key in raw_predictions:
            for pred_idx, prediction_item in enumerate(raw_predictions[task_key]):
                texts = prediction_item.get("texts", [])
                pred_decoder = prediction_item.get("decoder", {})
                print(f"   Processing prediction set {pred_idx + 1}: {len(texts)} text outputs")

                for text_idx, raw_text in enumerate(texts):
                    # Always capture raw text
                    raw_text_info = {
                        "prediction_id": pred_idx + 1,
                        "text_id": text_idx + 1,
                        "raw_text": raw_text,
                        "grid": None,
                        "size": "N/A (Parse Failed)",
                    }

                    if pred_decoder.get("type") == "combine":
                        split_grids, combined_grid = combine_aug.apply_decoder_multi_task(raw_text, pred_decoder)

                        if combined_grid:
                            print(
                                draw_grid_terminal(combined_grid, f"Raw Model Output (P{pred_idx + 1} T{text_idx + 1})")
                            )
                            raw_text_info["grid"] = combined_grid
                            raw_text_info["size"] = (
                                f"{len(combined_grid[0])}x{len(combined_grid)}" if is_grid(combined_grid) else "0x0"
                            )

                        raw_output_grids_info.append(raw_text_info)

                        if split_grids:
                            all_decoded_candidates.extend(split_grids)
                            for grid_idx, grid in enumerate(split_grids):
                                print(draw_grid_terminal(grid, f"  > Decoded Candidate {grid_idx + 1}"))
                                grid_details.append(
                                    {
                                        "prediction_id": pred_idx + 1,
                                        "text_id": text_idx + 1,
                                        "grid_id": grid_idx + 1,
                                        "grid": grid,
                                    }
                                )
                        else:
                            print(f"     Text {text_idx + 1}: Failed to parse or split combined grid from text.")

        if not all_decoded_candidates:
            result["error"] = "No successfully decoded grids"
        else:
            result["steps"].append("✅ Predictions processed and decoded")

    except Exception as e:
        result["error"] = f"Prediction processing failed: {e}"

    # 6. Voting
    print("\n6. Ensemble voting...")
    if all_decoded_candidates:
        valid_candidates = [g for g in all_decoded_candidates if is_grid(g)]
        if valid_candidates:
            grid_counts = Counter(str(g) for g in valid_candidates)

            if grid_counts:
                # Find the maximum vote count
                max_votes = max(grid_counts.values())

                # Find the first grid in the original candidate list that has the max vote count
                winner_str = None
                for candidate in valid_candidates:
                    if grid_counts[str(candidate)] == max_votes:
                        winner_str = str(candidate)
                        break

                if winner_str:
                    final_decoded_grid = ast.literal_eval(winner_str)
                    winning_votes = max_votes

                    print(f"✅ Voting completed. Winner has {winning_votes}/{len(valid_candidates)} votes.")
                    print(
                        draw_grid_terminal(final_decoded_grid, "Final Voted Solution (Tie-Breaker: First Encountered)")
                    )

                    result["voting_results"] = {
                        "winner_grid": final_decoded_grid,
                        "winning_votes": winning_votes,
                        "total_grids": len(valid_candidates),
                        "unique_solutions": len(grid_counts),
                        "confidence": (winning_votes / len(valid_candidates) * 100),
                    }
                    result["steps"].append("✅ Ensemble voting completed")
                    result["success"] = True
                else:
                    # This case should not be reached if grid_counts is not empty
                    print("❌ Could not determine a winner from votes.")
                    result["success"] = False
            else:
                print("❌ No countable grids after validation.")
                result["success"] = False
        else:
            print("❌ No valid grids available for voting.")
            result["success"] = False
    else:
        print("❌ No grids available for voting.")
        result["success"] = False

    # 7. Scoring (if we have ground truth available)
    print("\n7. Scoring against ground truth...")

    # Get the expected output for the original task
    expected_output = None
    if "test" in task and len(task["test"]) > 0:
        expected_output = task["test"][0].get("output")

    if expected_output:
        print(f"✅ Ground truth available: {len(expected_output)}x{len(expected_output[0]) if expected_output else 0}")

        scoring_data = {"ground_truth": expected_output, "individual_scores": [], "final_score": None}

        # Score each individual decoded grid
        for detail in grid_details:
            grid = detail["grid"]
            if is_grid(grid):
                pixel_acc = rowwise_pixel_accuracy(grid, expected_output)
                is_correct = grid == expected_output
                score_info = {
                    "prediction_id": detail["prediction_id"],
                    "text_id": detail["text_id"],
                    "grid_id": detail["grid_id"],
                    "pixel_accuracy": pixel_acc,
                    "is_correct": is_correct,
                }
                scoring_data["individual_scores"].append(score_info)
                status_label = "✅ CORRECT" if is_correct else "❌ incorrect"
                print(
                    "   Grid "
                    f"P{detail['prediction_id']} T{detail['text_id']} G{detail['grid_id']}: "
                    f"{pixel_acc:.1%} pixel acc, {status_label}"
                )

        # Score the final voted result
        if final_decoded_grid and is_grid(final_decoded_grid):
            final_pixel_acc = rowwise_pixel_accuracy(final_decoded_grid, expected_output)
            final_is_correct = final_decoded_grid == expected_output
            scoring_data["final_score"] = {"pixel_accuracy": final_pixel_acc, "is_correct": final_is_correct}
            final_status = "✅ CORRECT" if final_is_correct else "❌ incorrect"
            print(
                "   FINAL VOTED RESULT: "
                f"{final_pixel_acc:.1%} pixel acc, {final_status}"
            )
        else:
            print("   FINAL VOTED RESULT: No valid final grid to score")

        result["scoring_results"] = scoring_data
        result["steps"].append("✅ Scoring completed")
    else:
        print("❌ No ground truth available for scoring")
        result["steps"].append("⚠️  No ground truth available for scoring")

    print("\n✅ ACTUAL MODEL PIPELINE TEST COMPLETE")
    return result


def create_actual_model_pipeline_html(result, output_dir):
    """Create HTML visualization showing actual model pipeline results."""

    task_id = result["task_id"]
    original_task = result["original_task"]
    combined_task = result.get("combined_task")
    model_info = result.get("model_info", {})
    augmentation_info = result.get("augmentation_info", {})
    predictions = result.get("predictions", [])
    raw_output_grids = result.get("raw_output_grids", [])
    grid_details = result.get("grid_details", [])
    voting_results = result.get("voting_results", {})
    scoring_results = result.get("scoring_results", {})
    steps = result.get("steps", [])

    print(f"Creating HTML report for {task_id}...")

    html_sections = []

    # 1. Pipeline Overview
    pipeline_status = "✅ SUCCESS" if result.get("success") else f"❌ FAILED: {result.get('error', 'Unknown error')}"
    overview_html = f"""
    <div class="section">
        <h3>1. Pipeline Overview</h3>
        <div class="pipeline-status {"success" if result.get("success") else "error"}">
            <h4>Status: {pipeline_status}</h4>
        </div>
        <div class="pipeline-steps">
            <h4>Execution Steps:</h4>
            <ul>
                {"".join([f"<li>{step}</li>" for step in steps])}
            </ul>
        </div>
        <div class="model-info">
            <h4>Model Configuration:</h4>
            <ul>
                <li><strong>Model Path:</strong> {model_info.get("path", "Unknown")}</li>
                <li><strong>Environment:</strong> {"Local" if model_info.get("is_local") else "Production"}</li>
                <li><strong>Settings Available:</strong> {"Yes" if model_info.get("settings_available") else "No"}</li>
            </ul>
        </div>
    </div>
    """
    html_sections.append(overview_html)

    # 2. Original task visualization
    if VISUALIZATION_AVAILABLE:
        try:
            orig_train_in = [ex["input"] for ex in original_task.get("train", [])]
            orig_train_out = [ex["output"] for ex in original_task.get("train", [])]
            orig_test_in = [ex["input"] for ex in original_task.get("test", [])]
            orig_test_out = [ex.get("output", []) for ex in original_task.get("test", [])]

            orig_img = plot_riddle_two_rows(
                orig_train_in,
                orig_train_out,
                orig_test_in,
                orig_test_out,
                gridlines=True,
                return_base64=True,
                max_train_pairs=3,
            )

            if orig_img:
                html_sections.append(f"""
                <div class="section">
                    <h3>2. Original Task</h3>
                    <img src="data:image/png;base64,{orig_img}" alt="Original Task" class="task-image">
                </div>
                """)
        except Exception as e:
            print(f"Failed to create original task visualization: {e}")

    # 3. Combined task visualization
    if VISUALIZATION_AVAILABLE and combined_task:
        try:
            comb_train_in = [ex["input"] for ex in combined_task.get("train", [])]
            comb_train_out = [ex["output"] for ex in combined_task.get("train", [])]
            comb_test_in = [ex["input"] for ex in combined_task.get("test", [])]
            comb_test_out = [ex.get("output", []) for ex in combined_task.get("test", [])]

            comb_img = plot_riddle_two_rows(
                comb_train_in,
                comb_train_out,
                comb_test_in,
                comb_test_out,
                gridlines=True,
                return_base64=True,
                max_train_pairs=3,
            )

            if comb_img:
                aug_info = augmentation_info
                html_sections.append(f"""
                <div class="section">
                    <h3>3. Combined Task (Augmented Input)</h3>
                    <img src="data:image/png;base64,{comb_img}" alt="Combined Task" class="task-image">
                    <div class="augmentation-details">
                        <h4>Augmentation Details:</h4>
                        <ul>
                            <li><strong>Decoder Method:</strong> {aug_info.get("decoder_method", "Unknown")}</li>
                        </ul>
                    </div>
                </div>
                """)
        except Exception as e:
            print(f"Failed to create combined task visualization: {e}")

    # 4. Model predictions summary
    if predictions:
        pred_html = "".join(
            [
                f"""
            <div class="prediction-item">
                <h5>Prediction {pred["id"]}</h5>
                <ul>
                    <li><strong>Text Outputs:</strong> {pred["num_texts"]}</li>
                    <li><strong>Decoder Keys:</strong> {", ".join(pred["decoder_keys"])}</li>
                    <li><strong>Sample Text:</strong> <code>{pred.get("sample_text", "N/A")}</code></li>
                </ul>
            </div>
            """
                for pred in predictions
            ]
        )

        html_sections.append(f"""
        <div class="section">
            <h3>4. Model Predictions</h3>
            <p>The model generated {len(predictions)} prediction sets:</p>
            <div class="predictions-container">{pred_html}</div>
        </div>
        """)

    # 5. Raw Model Output Grids (and Raw Text if parsing failed)
    if raw_output_grids:
        grid_html = ""
        for detail in raw_output_grids:
            grid_img = (
                create_grid_visualization(detail.get("grid"), f"Raw P{detail['prediction_id']} T{detail['text_id']}")
                if VISUALIZATION_AVAILABLE
                else None
            )

            if grid_img:
                grid_html += f"""
                <div class="raw-output-grid-item">
                    <img
                        src="data:image/png;base64,{grid_img}"
                        alt="Grid from P{detail["prediction_id"]} T{detail["text_id"]}"
                        class="grid-image"
                    >
                    <p><strong>Raw from P{detail["prediction_id"]} T{detail["text_id"]}</strong></p>
                    <p>Size: {detail["size"]}</p>
                </div>
                """
            else:
                raw_text_display = detail.get("raw_text", "N/A").replace("<", "&lt;").replace(">", "&gt;")
                grid_html += f"""
                <div class="raw-output-grid-item">
                    <div class="grid-placeholder">Parse Failed</div>
                    <p><strong>Raw from P{detail["prediction_id"]} T{detail["text_id"]}</strong></p>
                    <p>Size: {detail["size"]}</p>
                    <p><strong>Raw Text Output:</strong></p>
                    <code class="raw-text-output">{raw_text_display}</code>
                </div>
                """

        html_sections.append(f"""
        <div class="section">
            <h3>5. Raw Model Output Grid(s) / Text</h3>
            <p>The model produced {len(raw_output_grids)} output(s). If parsing failed, raw text is shown:</p>
            <div class="raw-output-container">{grid_html}</div>
        </div>
        """)

    # 6. Ground Truth (if available)
    if scoring_results and scoring_results.get("ground_truth"):
        ground_truth = scoring_results["ground_truth"]
        gt_img = create_grid_visualization(ground_truth, "Ground Truth") if VISUALIZATION_AVAILABLE else None
        gt_display = (
            f'<img src="data:image/png;base64,{gt_img}" alt="Ground Truth" class="grid-image">'
            if gt_img
            else '<div class="grid-placeholder">Ground Truth</div>'
        )

        html_sections.append(f"""
        <div class="section">
            <h3>6. Ground Truth</h3>
            <p>Expected output for comparison:</p>
            <div class="ground-truth-container">{gt_display}</div>
        </div>
        """)

    # 7. Decoded grids (split from raw outputs) with scoring
    if grid_details:
        grid_html = ""
        for detail in grid_details:
            if VISUALIZATION_AVAILABLE:
                grid_img = create_grid_visualization(
                    detail["grid"], f"Decoded P{detail['prediction_id']} G{detail['grid_id']}"
                )

                # Find scoring info for this grid
                score_info = None
                if scoring_results and scoring_results.get("individual_scores"):
                    for score in scoring_results["individual_scores"]:
                        if (
                            score["prediction_id"] == detail["prediction_id"]
                            and score["text_id"] == detail["text_id"]
                            and score["grid_id"] == detail["grid_id"]
                        ):
                            score_info = score
                            break

                score_html = ""
                if score_info:
                    score_html = f"""
                    <div class="scoring-info">
                        <p><strong>Pixel Accuracy:</strong> {score_info["pixel_accuracy"]:.1%}</p>
                        <p><strong>Correct:</strong> {"✅ Yes" if score_info["is_correct"] else "❌ No"}</p>
                    </div>
                    """

                grid_html += f"""
                <div class="decoded-grid">
                    <img src="data:image/png;base64,{grid_img}" alt="Grid {detail["grid_id"]}" class="grid-image">
                    <p><strong>P{detail["prediction_id"]} T{detail["text_id"]} G{detail["grid_id"]}</strong></p>
                    {score_html}
                </div>
                """

        section_title = "7. Decoded Grids (Split for Voting)" + (" with Scoring" if scoring_results else "")
        html_sections.append(f"""
        <div class="section">
            <h3>{section_title}</h3>
            <p>The raw output grids were split into {len(grid_details)} sub-grid(s) for voting:</p>
            <div class="decoded-grids-container">{grid_html}</div>
        </div>
        """)

    # 8. Voting results with scoring
    if voting_results and result.get("success"):
        winner_img = (
            create_grid_visualization(voting_results["winner_grid"], "Ensemble Winner")
            if VISUALIZATION_AVAILABLE
            else None
        )
        winner_display = (
            f'<img src="data:image/png;base64,{winner_img}" alt="Winner Grid" class="winner-image">'
            if winner_img
            else '<div class="grid-placeholder winner">Winner Grid</div>'
        )

        # Add scoring info for the final result
        final_score_html = ""
        if scoring_results and scoring_results.get("final_score"):
            final_score = scoring_results["final_score"]
            final_score_html = f"""
            <div class="final-scoring-info">
                <h4>Scoring Results</h4>
                <ul>
                    <li><strong>Pixel Accuracy:</strong> {final_score["pixel_accuracy"]:.1%}</li>
                    <li><strong>Fully Correct:</strong> {"✅ Yes" if final_score["is_correct"] else "❌ No"}</li>
                </ul>
            </div>
            """

        html_sections.append(
            textwrap.dedent(
                f"""
                <div class="section">
                    <h3>8. Ensemble Voting Results with Scoring</h3>
                    <div class="voting-result">
                        <div class="voting-stats">
                            <h4>Voting Statistics</h4>
                            <ul>
                                <li>
                                    <strong>Total Grids for Voting:</strong>
                                    {voting_results["total_grids"]}
                                </li>
                                <li>
                                    <strong>Winning Votes:</strong>
                                    {voting_results["winning_votes"]}/
                                    {voting_results["total_grids"]}
                                </li>
                                <li>
                                    <strong>Unique Solutions:</strong>
                                    {voting_results["unique_solutions"]}
                                </li>
                                <li>
                                    <strong>Confidence:</strong>
                                    {voting_results["confidence"]:.1f}%
                                </li>
                            </ul>
                            {final_score_html}
                        </div>
                        <div class="winner-grid">
                            <h4>Final Solution</h4>
                            {winner_display}
                        </div>
                    </div>
                </div>
                """
            )
        )
    else:
        html_sections.append(
            textwrap.dedent(
                """
                <div class="section">
                    <h3>8. Voting Results</h3>
                    <div class="no-predictions">
                        <p>⚠️ No valid grids were available for voting.</p>
                    </div>
                </div>
                """
            )
        )

    # CSS styles
    css_styles = textwrap.dedent(
        """
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 20px;
                background-color: #f8f9fa;
            }
            .header {
                background-color: #2c3e50;
                color: white;
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 20px;
            }
            .section {
                background-color: white;
                margin: 20px 0;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
                border-left: 4px solid #3498db;
            }
            .task-image {
                max-width: 100%;
                height: auto;
                border: 1px solid #ddd;
                border-radius: 4px;
            }
            .pipeline-status.success {
                background-color: #d4edda;
                color: #155724;
                padding: 10px;
                border-radius: 4px;
            }
            .pipeline-status.error {
                background-color: #f8d7da;
                color: #721c24;
                padding: 10px;
                border-radius: 4px;
            }
            .pipeline-steps ul,
            .model-info ul,
            .augmentation-details ul {
                margin: 10px 0;
                padding-left: 20px;
            }
            .predictions-container {
                display: flex;
                flex-wrap: wrap;
                gap: 15px;
            }
            .prediction-item {
                background-color: #f8f9fa;
                padding: 15px;
                border-radius: 4px;
                flex: 1;
                min-width: 300px;
            }
            .no-predictions {
                background-color: #fff3cd;
                border: 1px solid #ffeaa7;
                padding: 15px;
                border-radius: 4px;
            }
            .raw-output-container {
                display: flex;
                flex-wrap: wrap;
                justify-content: center;
                gap: 20px;
            }
            .raw-output-grid-item {
                text-align: center;
            }
            .decoded-grids-container {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                gap: 15px;
            }
            .decoded-grid {
                text-align: center;
                padding: 10px;
                border: 1px solid #ddd;
                border-radius: 4px;
            }
            .grid-image {
                max-width: 100%;
                height: auto;
                border: 1px solid #ddd;
            }
            .grid-placeholder {
                width: 120px;
                height: 120px;
                background-color: #f0f0f0;
                border: 2px dashed #ccc;
                display: flex;
                align-items: center;
                justify-content: center;
                margin: 0 auto;
                color: #666;
            }
            .grid-placeholder.winner {
                width: 200px;
                height: 200px;
            }
            .voting-result {
                display: flex;
                gap: 20px;
                align-items: flex-start;
            }
            .voting-stats {
                flex: 1;
            }
            .winner-grid {
                flex: 1;
                text-align: center;
            }
            .winner-image {
                max-width: 200px;
                height: auto;
                border: 2px solid #28a745;
                border-radius: 4px;
            }
            .single-result {
                text-align: center;
            }
            .scoring-info {
                background-color: #e8f5e8;
                padding: 8px;
                margin-top: 5px;
                border-radius: 4px;
                font-size: 0.9em;
            }
            .final-scoring-info {
                background-color: #d1ecf1;
                padding: 10px;
                margin-top: 10px;
                border-radius: 4px;
                border-left: 4px solid #bee5eb;
            }
            .ground-truth-container {
                text-align: center;
                margin: 20px 0;
            }
            h1,
            h2,
            h3 {
                color: #2c3e50;
            }
            code {
                background-color: #f8f9fa;
                padding: 2px 4px;
                border-radius: 3px;
                font-family: monospace;
                white-space: pre-wrap;
                word-break: break-all;
            }
            .raw-text-output {
                display: block;
                white-space: pre-wrap;
                word-break: break-all;
                background-color: #eee;
                padding: 10px;
                margin-top: 5px;
                max-width: 400px;
                overflow-x: auto;
            }
        </style>
        """
    )

    # Create complete HTML
    full_html = textwrap.dedent(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Actual Model Pipeline Test Results - {task_id}</title>
            <meta charset="utf-8">
            {css_styles}
        </head>
        <body>
            <div class="header">
                <h1>🚀 Actual Model Pipeline Test Results</h1>
                <p>Task: {task_id}</p>
                <p>
                    This report shows the results of running the combine augmentation with the
                    actual model inference pipeline.
                </p>
            </div>

            {"".join(html_sections)}

            <div class="footer" style="margin-top: 40px; text-align: center; color: #666;">
                <p>Generated by Actual Model Pipeline Test Suite</p>
            </div>
        </body>
        </html>
        """
    )

    # Write HTML report
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    report_path = output_path / f"actual_model_pipeline_{task_id}.html"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    return str(report_path)


def main():
    """Main function to test actual model pipeline with HTML visualization."""
    parser = argparse.ArgumentParser(description="Test actual model pipeline with HTML visualization")
    parser.add_argument("--num-tasks", type=int, default=1, help="Number of tasks to test (default: 1)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="actual_model_pipeline_test",
        help="Output directory (default: actual_model_pipeline_test)",
    )

    args = parser.parse_args()

    print("=== Actual Model Pipeline Test with HTML Visualization ===")
    print(f"Testing {args.num_tasks} tasks")

    if not VISUALIZATION_AVAILABLE:
        print("⚠️  Note: Visualization libraries not available - HTML will have text placeholders")

    # Load test data
    data_path = get_data_path()
    train_data = load_data(data_path, limit=args.num_tasks)

    if not train_data:
        print("ERROR: No training data loaded")
        return 1

    task_keys = list(train_data.keys())[: args.num_tasks]
    print(f"Loaded {len(task_keys)} tasks: {task_keys}")

    # Test each task
    all_reports = []

    for task_idx, task_key in enumerate(task_keys):
        print(f"\n{'=' * 60}")
        print(f"TESTING TASK {task_idx + 1}/{len(task_keys)}: {task_key}")
        print(f"{'=' * 60}")

        task = train_data[task_key]

        # Run actual model pipeline test
        result = run_actual_model_pipeline_with_visualization(task_key, task, args.output_dir)

        # Create HTML visualization even if the run failed to see partial results
        report_path = create_actual_model_pipeline_html(result, args.output_dir)

        if report_path:
            all_reports.append(report_path)
            print(f"\n✓ Report generated: {report_path}")
        else:
            print(f"\n✗ Failed to generate report for {task_key}")

    # Summary
    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    print(f"✓ Tasks tested: {len(task_keys)}")
    print(f"✓ Reports generated: {len(all_reports)}")

    if all_reports:
        print("\n📁 Generated reports:")
        for report in all_reports:
            print(f"   - {report}")
        print("\n🌐 Open these files in a web browser to view the actual model pipeline results")
        print("🎯 These reports show how the combine augmentation works with real model inference!")

    return 0


if __name__ == "__main__":
    exit(main())
