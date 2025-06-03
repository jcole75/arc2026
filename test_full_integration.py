#!/usr/bin/env python3
"""
Test the full integration of plot saving and HTML generation.
"""
import os
import sys
import json

# Add the src directory to the path
sys.path.insert(0, '/home/jcole75/arc2025solution/src')

from modules.scoring import visualize_sorted_tasks_by_pixel_accuracy

def create_test_submission():
    """Create a test submission based on the test data."""
    return {
        "00d62c1b": [
            [[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
            [[2, 2, 2, 2], [2, 3, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]]
        ],
        "025d127b": [
            [[1, 0, 1], [0, 1, 0], [1, 0, 1]],
            [[2, 1, 2], [1, 2, 1], [2, 1, 2]]
        ]
    }

def main():
    """Test the full integration."""
    print("Testing full integration of plot saving and HTML generation...")
    
    # Set up paths
    data_path = "/home/jcole75/arc2025solution/src/tests/test_data.json"
    
    # Create test submission file
    submission = create_test_submission()
    submission_path = "/home/jcole75/arc2025solution/test_submission_integration.json"
    
    with open(submission_path, 'w') as f:
        json.dump(submission, f, indent=2)
    
    print(f"📝 Created test submission: {submission_path}")
    
    try:
        # Run the visualization with both plot saving and HTML generation
        html_path = visualize_sorted_tasks_by_pixel_accuracy(
            data_path=data_path,
            submission_path=submission_path,
            top_n=5,
            save_plots=True  # This should save plots and generate HTML
        )
        
        if html_path and os.path.exists(html_path):
            print(f"✅ Full integration test successful!")
            print(f"📄 HTML report: {html_path}")
            print(f"🌐 Open in browser: file://{os.path.abspath(html_path)}")
            
            # Check if plots were also created
            plot_dir = os.path.dirname(html_path)
            png_files = [f for f in os.listdir(plot_dir) if f.endswith('.png')]
            print(f"📊 Generated {len(png_files)} plot files")
            
            return True
        else:
            print("❌ Integration test failed - no HTML report generated")
            return False
            
    except Exception as e:
        print(f"❌ Integration test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Clean up test submission file
        if os.path.exists(submission_path):
            os.remove(submission_path)
            print(f"🧹 Cleaned up test file: {submission_path}")

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
