#!/usr/bin/env python3
"""
Test the HTML report generation functionality.
"""
import os
import sys
import json
from datetime import datetime

# Add the src directory to the path
sys.path.insert(0, '/home/jcole75/arc2025solution/src')

from modules.scoring import generate_html_report

def create_mock_scoring_results():
    """Create mock scoring results for testing."""
    return {
        "overall_stats": {
            "total_tasks": 100,
            "attempted_tasks": 85,
            "attempted_percentage": 85.0,
            "attempted_top1_score": 0.647,
            "attempted_top2_score": 0.753,
            "attempted_pixel_accuracy_top1": 0.782,
            "attempted_pixel_accuracy_top2": 0.845,
            "overall_top1_score": 0.550,
            "overall_top2_score": 0.640,
            "overall_pixel_accuracy_top1": 0.665,
            "overall_pixel_accuracy_top2": 0.718
        },
        "position_stats": {
            "position_0": {
                "count": 85,
                "top1_accuracy": 0.658,
                "top2_accuracy": 0.765,
                "pixel_accuracy_top1": 0.789,
                "pixel_accuracy_top2": 0.852
            },
            "position_1": {
                "count": 15,
                "top1_accuracy": 0.600,
                "top2_accuracy": 0.700,
                "pixel_accuracy_top1": 0.750,
                "pixel_accuracy_top2": 0.800
            }
        },
        "task_results": [
            {
                "task_id": "task_7",
                "top1_score": 1.0,
                "top2_score": 1.0,
                "pixel_accuracy_top1": 1.0,
                "pixel_accuracy_top2": 1.0,
                "attempted": True
            },
            {
                "task_id": "task_52",
                "top1_score": 0.8,
                "top2_score": 1.0,
                "pixel_accuracy_top1": 0.85,
                "pixel_accuracy_top2": 0.95,
                "attempted": True
            },
            {
                "task_id": "task_5",
                "top1_score": 0.6,
                "top2_score": 0.8,
                "pixel_accuracy_top1": 0.72,
                "pixel_accuracy_top2": 0.88,
                "attempted": True
            },
            {
                "task_id": "task_21",
                "top1_score": 0.5,
                "top2_score": 0.7,
                "pixel_accuracy_top1": 0.68,
                "pixel_accuracy_top2": 0.82,
                "attempted": True
            },
            {
                "task_id": "task_13",
                "top1_score": 0.4,
                "top2_score": 0.6,
                "pixel_accuracy_top1": 0.65,
                "pixel_accuracy_top2": 0.78,
                "attempted": True
            },
            {
                "task_id": "task_47",
                "top1_score": 0.3,
                "top2_score": 0.5,
                "pixel_accuracy_top1": 0.58,
                "pixel_accuracy_top2": 0.72,
                "attempted": True
            },
            {
                "task_id": "task_76",
                "top1_score": 0.2,
                "top2_score": 0.4,
                "pixel_accuracy_top1": 0.52,
                "pixel_accuracy_top2": 0.68,
                "attempted": True
            },
            {
                "task_id": "task_99",
                "top1_score": 0.1,
                "top2_score": 0.3,
                "pixel_accuracy_top1": 0.45,
                "pixel_accuracy_top2": 0.62,
                "attempted": True
            },
            {
                "task_id": "task_8",
                "top1_score": 0.0,
                "top2_score": 0.2,
                "pixel_accuracy_top1": 0.38,
                "pixel_accuracy_top2": 0.55,
                "attempted": True
            },
            {
                "task_id": "task_32",
                "top1_score": 0.0,
                "top2_score": 0.0,
                "pixel_accuracy_top1": 0.25,
                "pixel_accuracy_top2": 0.42,
                "attempted": False
            }
        ]
    }

def main():
    """Test HTML report generation."""
    print("Testing HTML report generation...")
    
    # Set up paths
    plot_output_dir = "/home/jcole75/arc2025solution/scoring_visualizations"
    data_path = "/path/to/challenges.json"  # Mock path
    submission_path = "/path/to/submission.json"  # Mock path
    
    # Create mock scoring results
    scoring_results = create_mock_scoring_results()
    
    # Generate HTML report
    html_path = generate_html_report(
        scoring_results=scoring_results,
        data_path=data_path,
        submission_path=submission_path,
        plot_output_dir=plot_output_dir,
        top_n=10
    )
    
    if html_path:
        print(f"✅ HTML report generated successfully!")
        print(f"📄 Report location: {html_path}")
        print(f"🌐 Open in browser: file://{os.path.abspath(html_path)}")
        
        # Check file size
        file_size = os.path.getsize(html_path)
        print(f"📊 File size: {file_size:,} bytes")
        
        return True
    else:
        print("❌ Failed to generate HTML report")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
