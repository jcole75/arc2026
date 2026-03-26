#!/usr/bin/env python3
"""
Standalone script to score a submission.json file against solutions.
Usage: python score_submission.py submission.json [solutions.json] [--plots N] [--no-html]

Arguments:
  submission.json     Path to the submission file
  solutions.json      Optional path to solutions file (auto-detected if not specified)
  --plots N          Number of task visualizations to generate (default: 10)
  --no-html          Skip HTML report generation
"""

import argparse
import json
import os
from pathlib import Path
import sys


# Add src to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from modules.config.paths import resolve_kaggle_input_path
from modules.scoring import print_scoring_summary, score_submission, visualize_sorted_tasks_by_pixel_accuracy


def _competition_candidates(slug, filename):
    return [
        f"/kaggle/input/{slug}/{filename}",
        f"/kaggle/input/competitions/{slug}/{filename}",
    ]


def find_matching_solutions_file(submission_task_ids):
    """
    Auto-detect solutions file by searching known locations and matching task IDs.

    Args:
        submission_task_ids: List of task IDs from the submission

    Returns:
        Path to the best matching solutions file, or None if not found
    """
    # Known solutions file locations (in order of preference)
    potential_solutions_files = [
        *_competition_candidates("arc-prize-2026-arc-agi-2", "arc-agi_evaluation_solutions.json"),
        *_competition_candidates("arc-prize-2026-arc-agi-2", "arc-agi_training_solutions.json"),
        "/kaggle/input/arc-prize-2025/arc-agi_evaluation_solutions.json",
        "/kaggle/input/arc-prize-2024/arc-agi_evaluation_solutions.json",
        "arc-agi_evaluation_solutions.json",
        "/kaggle/input/arc-prize-2025/arc-agi_training_solutions.json",
        "/kaggle/input/arc-prize-2024/arc-agi_training_solutions.json",
        "arc-agi_training_solutions.json",
        "/kaggle/input/arc-1-5-json/solutions.json",
        "src/tests/test_data.json",  # fallback for local testing
    ]

    best_match = None
    best_match_count = 0

    print("🔍 Auto-detecting solutions file...")

    for solutions_path in potential_solutions_files:
        normalized_solutions_path = resolve_kaggle_input_path(solutions_path)
        if not os.path.exists(normalized_solutions_path):
            continue

        try:
            with open(normalized_solutions_path) as f:
                solutions_data = json.load(f)

            # Count how many submission task IDs match
            matching_ids = set(submission_task_ids) & set(solutions_data.keys())
            match_count = len(matching_ids)

            print(f"  📄 {normalized_solutions_path}: {match_count}/{len(submission_task_ids)} tasks match")

            if match_count > best_match_count:
                best_match = normalized_solutions_path
                best_match_count = match_count

        except Exception as e:
            print(f"  ❌ {normalized_solutions_path}: Error reading file ({e})")
            continue

    if best_match and best_match_count > 0:
        print(f"✅ Best match: {best_match} ({best_match_count}/{len(submission_task_ids)} tasks)")
        return best_match
    else:
        print("❌ No suitable solutions file found")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Score a submission.json file against solutions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python score_submission.py submission.json
  python score_submission.py submission.json --plots 5
  python score_submission.py submission.json --plots all
  python score_submission.py submission.json solutions.json --plots 20
  python score_submission.py submission.json --no-html
        """,
    )

    parser.add_argument("submission", help="Path to the submission.json file")
    parser.add_argument("solutions", nargs="?", help="Path to the solutions.json file (auto-detected if not specified)")
    parser.add_argument(
        "--plots",
        default=10,
        help='Number of task visualizations to generate (default: 10, use "all" or 0 for all tasks)',
    )
    parser.add_argument("--no-html", action="store_true", help="Skip HTML report generation")

    args = parser.parse_args()

    # Handle plots argument
    if args.plots == "all" or args.plots == "0":
        plots_count = None  # None means all tasks
        plots_display = "all"
    else:
        try:
            plots_count = int(args.plots)
            plots_display = str(plots_count)
        except ValueError:
            print(f"❌ Error: --plots must be a number, 'all', or '0', got: {args.plots}")
            sys.exit(1)

    submission_path = args.submission

    if not os.path.exists(submission_path):
        print(f"❌ Error: Submission file not found: {submission_path}")
        sys.exit(1)

    # Load submission to get attempted task keys
    try:
        with open(submission_path) as f:
            submission = json.load(f)
        attempted_keys = list(submission.keys())
        print(f"📋 Loaded submission with {len(attempted_keys)} tasks")
    except Exception as e:
        print(f"❌ Error reading submission file: {e}")
        sys.exit(1)

    # Determine solutions path
    if args.solutions:
        solutions_path = resolve_kaggle_input_path(args.solutions)
        if not os.path.exists(solutions_path):
            print(f"❌ Error: Solutions file not found: {solutions_path}")
            sys.exit(1)
        print(f"📁 Using specified solutions file: {solutions_path}")
    else:
        # Auto-detect solutions file
        solutions_path = find_matching_solutions_file(attempted_keys)
        if not solutions_path:
            print("\n❌ No suitable solutions file found. Please specify the path manually.")
            print("Example: python score_submission.py submission.json solutions.json")
            sys.exit(1)

    print(f"\n🎯 Scoring submission: {submission_path}")
    print(f"📊 Using solutions: {solutions_path}")
    print(f"🎨 Generating {plots_display} task visualizations")
    if args.no_html:
        print("📄 HTML report generation disabled")
    print()

    # Score the submission
    try:
        results = score_submission(submission_path, solutions_path, attempted_keys)
        print_scoring_summary(results)

        # Generate visualizations and HTML report (unless disabled)
        if not args.no_html:
            # We need a data_path for the visualizations. Try to infer it from the solutions path
            data_path = solutions_path.replace("_solutions.json", "_challenges.json")
            # If no replacement happened (path unchanged), try simple pattern replacement
            if data_path == solutions_path:
                data_path = solutions_path.replace("solutions.json", "challenges.json")

            if not os.path.exists(data_path):
                # Try some common alternative locations
                potential_data_paths = [
                    *_competition_candidates("arc-prize-2026-arc-agi-2", "arc-agi_evaluation_challenges.json"),
                    *_competition_candidates("arc-prize-2026-arc-agi-2", "arc-agi_training_challenges.json"),
                    *_competition_candidates("arc-prize-2026-arc-agi-2", "arc-agi_test_challenges.json"),
                    "/kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json",
                    "/kaggle/input/arc-agi-evaluation/arc-agi_evaluation_challenges.json",
                    "arc-agi_evaluation_challenges.json",
                    "/kaggle/input/arc-prize-2025/arc-agi_training_challenges.json",
                    "/kaggle/input/arc-agi-training/arc-agi_training_challenges.json",
                    "arc-agi_training_challenges.json",
                    "/kaggle/input/arc-1-5-json/challenges.json",
                    "src/tests/test_data.json",
                ]

                data_path = None
                for path in potential_data_paths:
                    normalized_data_path = resolve_kaggle_input_path(path)
                    if os.path.exists(normalized_data_path):
                        data_path = normalized_data_path
                        break

            if data_path and os.path.exists(data_path):
                print("🎨 Generating visualizations and HTML report...")
                print(f"📁 Using challenges data: {data_path}")

                # If plots_count is None, use the total number of tasks
                if plots_count is None:
                    total_tasks = len(results.get("task_results", []))
                    final_plots_count = total_tasks
                    print(f"📊 Plotting all {total_tasks} tasks")
                else:
                    final_plots_count = plots_count

                visualize_sorted_tasks_by_pixel_accuracy(results, data_path, submission_path, top_n=final_plots_count)

                # Print web server commands
                scoring_vis_dir = "scoring_visualizations"
                if os.path.exists("/kaggle/working"):
                    scoring_vis_dir = "/kaggle/working/scoring_visualizations"

                if os.path.exists(os.path.join(scoring_vis_dir, "scoring_report.html")):
                    port = 8000
                    print("\n🌐 START WEB SERVER FOR VISUALIZATIONS:")
                    print(f"   cd {scoring_vis_dir}")
                    print(f"   python -m http.server {port}")
                    print(f"   Then open: http://localhost:{port}/scoring_report.html")
                    print(f"   Or open: http://localhost:{port}/leaderboard.html for run comparison")
                    print(f"\n📝 Or use: make serve PORT={port}")

            else:
                print("⚠️ Could not find challenges data file for visualizations")
                print(f"   Looked for: {data_path}")
                print("   Visualizations and HTML report will be skipped")

    except Exception as e:
        print(f"❌ Error during scoring: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
