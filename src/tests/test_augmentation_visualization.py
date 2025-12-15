#!/usr/bin/env python3
"""
Test script to visualize all augmentation types applied to ARC tasks.
Shows original vs augmented tasks side-by-side with detailed information.

Usage: python -m src.tests.test_augmentation_visualization [--num-tasks N] [--num-augs N] [--output-dir DIR]
"""

import argparse
from pathlib import Path
import sys
import textwrap
import warnings


# Add src to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import matplotlib

from src.modules.augmentation_framework import AugmentationManager, get_n_augs_flexible
from src.modules.config import get_data_path
from src.modules.data_loader import load_data
from src.modules.implicit_grid_reporting import write_reports_index
from src.modules.visuals import plot_riddle_two_rows


# Set non-interactive backend for headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt


warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


def task_to_grid_lists(task):
    """Convert task dictionary to separate grid lists for visualization."""
    train_inputs = [ex["input"] for ex in task.get("train", [])]
    train_outputs = [ex["output"] for ex in task.get("train", [])]
    test_inputs = [ex["input"] for ex in task.get("test", [])]
    test_outputs = [ex.get("output", []) for ex in task.get("test", [])]
    return train_inputs, train_outputs, test_inputs, test_outputs


def visualize_task_comparison(original_task, augmented_task, decoder_info, title_prefix=""):
    """Create a comparison visualization showing original vs augmented task."""

    # Get grid lists for both tasks
    orig_train_in, orig_train_out, orig_test_in, orig_test_out = task_to_grid_lists(original_task)
    aug_train_in, aug_train_out, aug_test_in, aug_test_out = task_to_grid_lists(augmented_task)

    # Create figure with two rows: original task on top, augmented on bottom
    fig = plt.figure(figsize=(20, 14))

    # Original task
    plt.subplot(2, 1, 1)
    plt.title(f"{title_prefix} - Original Task", fontsize=14, fontweight="bold")
    orig_fig = plot_riddle_two_rows(
        orig_train_in,
        orig_train_out,
        orig_test_in,
        orig_test_out,
        gridlines=True,
        return_base64=False,
        max_train_pairs=6,
    )
    plt.subplot(2, 1, 1)
    if orig_fig:
        plt.gca().set_visible(False)  # Hide the empty subplot

    # Augmented task
    plt.subplot(2, 1, 2)
    plt.title(
        f"{title_prefix} - Augmented Task ({decoder_info.get('type', 'unknown')})", fontsize=14, fontweight="bold"
    )
    aug_fig = plot_riddle_two_rows(
        aug_train_in, aug_train_out, aug_test_in, aug_test_out, gridlines=True, return_base64=False, max_train_pairs=6
    )
    if aug_fig:
        plt.gca().set_visible(False)  # Hide the empty subplot

    plt.tight_layout()
    return fig


def create_detailed_comparison_html(original_task, augmented_task, decoder_info, aug_name, task_id):
    """Create detailed HTML comparison with grid images and metadata."""

    # Get base64 images for both tasks
    orig_train_in, orig_train_out, orig_test_in, orig_test_out = task_to_grid_lists(original_task)
    aug_train_in, aug_train_out, aug_test_in, aug_test_out = task_to_grid_lists(augmented_task)

    orig_img = plot_riddle_two_rows(
        orig_train_in,
        orig_train_out,
        orig_test_in,
        orig_test_out,
        gridlines=True,
        return_base64=True,
        max_train_pairs=6,
    )
    aug_img = plot_riddle_two_rows(
        aug_train_in, aug_train_out, aug_test_in, aug_test_out, gridlines=True, return_base64=True, max_train_pairs=6
    )

    # Create decoder info summary
    decoder_summary = f"""
    <div class="decoder-info">
        <h4>Augmentation Details</h4>
        <ul>
            <li><strong>Type:</strong> {decoder_info.get("type", "unknown")}</li>
            <li><strong>Reversible:</strong> {"Yes" if decoder_info.get("reversible", True) else "No"}</li>
    """

    # Add type-specific information
    if decoder_info.get("type") == "geometric":
        decoder_summary += f"<li><strong>Transformation:</strong> {decoder_info.get('transformation', 'unknown')}</li>"
    elif decoder_info.get("type") == "color":
        color_map = decoder_info.get("color_map", {})
        if color_map:
            decoder_summary += f"<li><strong>Color Mapping:</strong> {color_map}</li>"
    elif decoder_info.get("type") == "combine":
        decoder_summary += f"<li><strong>Method:</strong> {decoder_info.get('method', 'unknown')}</li>"
        decoder_summary += f"<li><strong>Combined Tasks:</strong> {decoder_info.get('num_combined', 'unknown')}</li>"
        if decoder_info.get("separator_color") is not None:
            decoder_summary += f"<li><strong>Separator Color:</strong> {decoder_info.get('separator_color')}</li>"
    elif decoder_info.get("type") == "mixup":
        decoder_summary += f"<li><strong>Mixed With:</strong> Task {decoder_info.get('mixed_task_id', 'unknown')}</li>"

    decoder_summary += """
        </ul>
    </div>
    """

    # Statistics
    orig_train_count = len(original_task.get("train", []))
    aug_train_count = len(augmented_task.get("train", []))
    orig_test_count = len(original_task.get("test", []))
    aug_test_count = len(augmented_task.get("test", []))

    stats_summary = f"""
    <div class="stats-info">
        <h4>Task Statistics</h4>
        <table>
            <tr><th></th><th>Original</th><th>Augmented</th></tr>
            <tr><td>Training Examples</td><td>{orig_train_count}</td><td>{aug_train_count}</td></tr>
            <tr><td>Test Examples</td><td>{orig_test_count}</td><td>{aug_test_count}</td></tr>
        </table>
    </div>
    """

    html_content = f"""
    <div class="task-comparison" id="{task_id}_{aug_name}">
        <h3>{aug_name.title()} Augmentation - Task {task_id}</h3>
        
        <div class="comparison-container">
            <div class="task-section">
                <h4>Original Task</h4>
                <img src="data:image/png;base64,{orig_img}" alt="Original Task" class="task-image">
            </div>
            
            <div class="task-section">
                <h4>Augmented Task</h4>
                <img src="data:image/png;base64,{aug_img}" alt="Augmented Task" class="task-image">
            </div>
        </div>
        
        <div class="metadata-container">
            {decoder_summary}
            {stats_summary}
        </div>
    </div>
    """

    return html_content


def generate_augmentation_report(
    num_tasks=3,
    num_augs_per_type=2,
    output_dir="augmentation_visualization",
    ensure_all_types: bool = False,
    only_aug_types: list[str] | None = None,
):
    """Generate comprehensive augmentation visualization report."""

    print("Generating augmentation visualization report...")
    print(f"Tasks: {num_tasks}, Augmentations per type: {num_augs_per_type}")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Load test data
    data_path = get_data_path()
    train_data = load_data(data_path, limit=num_tasks)

    if not train_data:
        print("ERROR: No training data loaded")
        return False

    task_keys = list(train_data.keys())[:num_tasks]
    print(f"Loaded {len(task_keys)} tasks: {task_keys[:3]}{'...' if len(task_keys) > 3 else ''}")

    # Initialize augmentation manager
    manager = AugmentationManager()
    # If we need to ensure coverage, build a broader pool for mixup
    mixup_pool = None
    if ensure_all_types:
        try:
            pool_data = load_data(data_path, limit=None)
            if pool_data and len(pool_data) >= 2:
                mixup_pool = list(pool_data.values())
        except Exception:
            mixup_pool = None

    # Get all enabled augmentation types
    ttt_augs = manager.get_augmentations_for_use_case("ttt")
    inf_augs = manager.get_augmentations_for_use_case("inference")
    all_aug_types = list(set([aug.name for aug in ttt_augs + inf_augs]))
    all_aug_types.sort()
    wanted_display: set[str] | None = None
    if only_aug_types:
        wanted_raw = {a.strip() for a in only_aug_types if a and a.strip()}
        # Allow chain-labeled displays for pre-augmented types.
        wanted_display = set(wanted_raw)
        wanted_display.update({f"{a}_chain" for a in wanted_raw})
        all_aug_types = [a for a in all_aug_types if a in wanted_raw]

    print(f"Testing augmentation types: {all_aug_types}")

    # HTML report content
    html_sections = []
    summary_stats = {
        "tasks_processed": 0,
        "augmentations_generated": 0,
        "augmentations_by_type": {},
        "successful_augmentations": 0,
        "failed_augmentations": 0,
    }

    # Process each task
    for task_idx, task_key in enumerate(task_keys):
        print(f"\nProcessing Task {task_idx + 1}/{len(task_keys)}: {task_key}")
        task = train_data[task_key]
        summary_stats["tasks_processed"] += 1

        # Test both TTT and inference augmentations
        for use_case in ["ttt", "inference"]:
            print(f"  Testing {use_case.upper()} augmentations...")

            try:
                # Generate augmentations
                augs, decoders, _stats = get_n_augs_flexible(task, num_augs_per_type * len(all_aug_types), use_case)

                if not augs:
                    print(f"    No {use_case} augmentations generated")
                    continue

                print(f"    Generated {len(augs)} {use_case} augmentations")

                # Group augmentations by type. If decoder is a chain, display by its primary step
                # so pre-augmented mixup/cutmix/etc show up under their real types.
                def _effective_type(dec: dict) -> str:
                    t = dec.get("type", "unknown")
                    if t == "chain":
                        seq = dec.get("sequence") or []
                        if isinstance(seq, list) and seq:
                            primary = seq[0] if isinstance(seq[0], dict) else {}
                            pt = primary.get("type")
                            if pt:
                                return f"{pt}_chain"
                    return t

                augs_by_type: dict[str, list[tuple[dict, dict]]] = {}
                for aug, decoder in zip(augs, decoders, strict=False):
                    aug_type = _effective_type(decoder)
                    if wanted_display is None or aug_type in wanted_display:
                        augs_by_type.setdefault(aug_type, []).append((aug, decoder))

                # Ensure at least one example appears for each enabled augmentation type
                if ensure_all_types:
                    if only_aug_types:
                        enabled_objs = [
                            manager.augmentations[n]
                            for n in all_aug_types
                            if n in manager.augmentations
                        ]
                    else:
                        enabled_objs = manager.get_augmentations_for_use_case(use_case)
                    enabled_names = [a.name for a in enabled_objs]
                    # Provide task pool for mixup-style augs (mixup/cutmix/inset/mixup_combine)
                    if any(n in {"mixup", "cutmix", "inset", "mixup_combine"} for n in enabled_names):
                        try:
                            if mixup_pool and len(mixup_pool) >= 2:
                                manager.set_task_pool_for_mixup(mixup_pool)
                            else:
                                manager.set_task_pool_for_mixup(list(train_data.values()))
                        except Exception:
                            pass
                    for a in enabled_objs:
                        need = max(0, num_augs_per_type - len(augs_by_type.get(a.name, [])))
                        if need <= 0:
                            continue
                        try:
                            forced_tasks, forced_decs = a.augment(task, need)
                            if forced_tasks and forced_decs:
                                pairs = list(zip(forced_tasks, forced_decs, strict=False))[:need]
                                for ft, fd in pairs:
                                    eff_t = _effective_type(fd)
                                    if wanted_display is None or eff_t in wanted_display:
                                        augs_by_type.setdefault(eff_t, []).append((ft, fd))
                        except Exception as e:
                            print(f"      ⚠ Unable to force augmentation for {a.name}: {e}")

                # Create visualizations for each augmentation type
                for aug_type, aug_list in augs_by_type.items():
                    if aug_type not in summary_stats["augmentations_by_type"]:
                        summary_stats["augmentations_by_type"][aug_type] = 0

                    # Take up to num_augs_per_type examples of this type
                    examples_to_show = aug_list[:num_augs_per_type]

                    for example_idx, (aug, decoder) in enumerate(examples_to_show):
                        try:
                            # Create detailed HTML comparison
                            html_content = create_detailed_comparison_html(
                                task, aug, decoder, f"{aug_type}_{use_case}", f"{task_key}_{example_idx}"
                            )
                            html_sections.append(html_content)

                            summary_stats["augmentations_generated"] += 1
                            summary_stats["augmentations_by_type"][aug_type] += 1
                            summary_stats["successful_augmentations"] += 1

                            print(f"      ✓ Created visualization for {aug_type} (example {example_idx + 1})")

                        except Exception as e:
                            print(f"      ✗ Failed to create visualization for {aug_type}: {e}")
                            summary_stats["failed_augmentations"] += 1

            except Exception as e:
                print(f"    ✗ Failed to generate {use_case} augmentations: {e}")
                summary_stats["failed_augmentations"] += 1

    # Create final HTML report
        css_styles = textwrap.dedent(
            """
            <style>
                :root {
                    --bg: #0f1115;
                    --panel: #161a22;
                    --panel-muted: #111827;
                    --header: #1f2937;
                    --text: #e6e6e6;
                    --text-muted: #b8bcc5;
                    --border: #2a2f3a;
                    --link: #7aa2f7;
                    --th: #232b3a;
                }
                @media (prefers-color-scheme: light) {
                    :root {
                        --bg: #f5f5f5;
                        --panel: #ffffff;
                        --panel-muted: #f8f9fa;
                        --header: #2c3e50;
                        --text: #111111;
                        --text-muted: #666666;
                        --border: #dddddd;
                        --link: #007bff;
                        --th: #e9ecef;
                    }
                }
                body {
                    font-family: Arial, sans-serif;
                    margin: 20px;
                    background-color: var(--bg);
                    color: var(--text);
                }
                .header {
                    background-color: var(--header);
                    color: var(--text);
                    padding: 20px;
                    border-radius: 10px;
                    margin-bottom: 20px;
                }
                .summary {
                    background-color: var(--panel);
                    padding: 15px;
                    border-radius: 8px;
                    margin-bottom: 20px;
                    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
                }
                .task-comparison {
                    background-color: var(--panel);
                    margin: 20px 0;
                    padding: 20px;
                    border-radius: 8px;
                    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
                }
            .comparison-container {
                display: flex;
                gap: 20px;
                margin: 20px 0;
            }
            .task-section {
                flex: 1;
                text-align: center;
            }
                .task-image {
                    max-width: 100%;
                    height: auto;
                    border: 1px solid var(--border);
                    border-radius: 4px;
                }
            .metadata-container {
                display: flex;
                gap: 20px;
                margin-top: 20px;
            }
                .decoder-info,
                .stats-info {
                    flex: 1;
                    background-color: var(--panel-muted);
                    padding: 15px;
                    border-radius: 4px;
                    border: 1px solid var(--border);
                }
            .decoder-info ul {
                margin: 10px 0;
                padding-left: 20px;
            }
            .stats-info table {
                width: 100%;
                border-collapse: collapse;
            }
                .stats-info th,
                .stats-info td {
                    padding: 8px;
                    text-align: left;
                    border-bottom: 1px solid var(--border);
                }
                .stats-info th {
                    background-color: var(--th);
                }
                .toc {
                    background-color: var(--panel);
                    padding: 15px;
                    border-radius: 8px;
                    margin-bottom: 20px;
                    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
                }
            .toc ul {
                list-style-type: none;
                padding-left: 0;
            }
            .toc li {
                margin: 5px 0;
            }
                .toc a {
                    text-decoration: none;
                    color: var(--link);
                }
            .toc a:hover {
                text-decoration: underline;
            }
                h1,
                h2,
                h3 {
                    color: var(--text);
                }
            </style>
            """
        )

    # Create summary section
    aug_counts = "<br>".join(
        f"{aug_type}: {count}" for aug_type, count in summary_stats["augmentations_by_type"].items()
    )

    summary_html = f"""
    <div class="summary">
        <h2>Summary Statistics</h2>
        <div style="display: flex; gap: 20px;">
            <div>
                <strong>Tasks Processed:</strong> {summary_stats["tasks_processed"]}<br>
                <strong>Total Augmentations:</strong> {summary_stats["augmentations_generated"]}<br>
                <strong>Successful:</strong> {summary_stats["successful_augmentations"]}<br>
                <strong>Failed:</strong> {summary_stats["failed_augmentations"]}
            </div>
            <div>
                <strong>Augmentations by Type:</strong><br>
                {aug_counts}
            </div>
        </div>
    </div>
    """

    # Create table of contents
    toc_html = """
    <div class="toc">
        <h2>Table of Contents</h2>
        <ul>
    """
    for _i, section in enumerate(html_sections):
        # Extract the title from each section
        if 'id="' in section:
            section_id = section.split('id="')[1].split('"')[0]
            section_title = section.split("<h3>")[1].split("</h3>")[0]
            toc_html += f'<li><a href="#{section_id}">{section_title}</a></li>'
    toc_html += "</ul></div>"

    # Combine all HTML content
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>ARC Augmentation Visualization Report</title>
        <meta charset="utf-8">
        {css_styles}
    </head>
    <body>
        <div class="header">
            <h1>ARC Prize 2025 - Augmentation Visualization Report</h1>
            <p>Generated visualizations showing original tasks vs their augmented variants</p>
            <p>This report demonstrates all enabled augmentation types applied to {num_tasks} tasks</p>
        </div>
        
        {summary_html}
        {toc_html}
        
        <div class="content">
            {"".join(html_sections)}
        </div>
        
        <div class="footer" style="margin-top: 40px; text-align: center; color: #666;">
            <p>Generated by ARC Prize 2025 Augmentation Test Suite</p>
        </div>
    </body>
    </html>
    """

    # Write HTML report
    report_path = output_path / "augmentation_report.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    print(f"\n✓ Report generated: {report_path}")
    try:
        idx = write_reports_index(str(output_path), title="Augmentation Visualization Reports")
        print(f"✓ Index: {idx}")
    except Exception as e:
        print(f"Could not write index: {e}")
    print(f"✓ Total augmentations visualized: {summary_stats['augmentations_generated']}")
    total_attempts = summary_stats['successful_augmentations'] + summary_stats['failed_augmentations']
    print(
        f"✓ Success rate: {summary_stats['successful_augmentations']}/{total_attempts}"
    )

    return str(report_path)


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(description="Visualize ARC augmentations")
    parser.add_argument("--num-tasks", type=int, default=3, help="Number of tasks to process (default: 3)")
    parser.add_argument(
        "--num-augs",
        type=int,
        default=2,
        help="Number of augmentations per type to show (default: 2)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="augmentation_visualization",
        help="Output directory (default: augmentation_visualization)",
    )
    parser.add_argument(
        "--ensure-all-types",
        action="store_true",
        help="Force at least one example per enabled augmentation type (useful for low-weight augs like cutmix).",
    )
    parser.add_argument(
        "--only-augs",
        type=str,
        default="",
        help="Comma-separated augmentation types to visualize (default: all). Example: inset",
    )

    args = parser.parse_args()

    only_list = [s.strip() for s in args.only_augs.split(",") if s.strip()] if args.only_augs else None
    report_path = generate_augmentation_report(
        num_tasks=args.num_tasks,
        num_augs_per_type=args.num_augs,
        output_dir=args.output_dir,
        ensure_all_types=args.ensure_all_types,
        only_aug_types=only_list,
    )

    if report_path:
        print("\n🎉 Augmentation visualization complete!")
        print(f"📁 Open the report: {report_path}")
        print("🌐 You can open this file in any web browser to view the interactive report")
        return 0

    print("❌ Failed to generate augmentation visualization report")
    return 1


if __name__ == "__main__":
    exit(main())
