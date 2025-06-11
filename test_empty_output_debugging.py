#!/usr/bin/env python3
"""
Test script to validate the enhanced empty output debugging
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from modules.grid_utils import output_to_grid, output_to_string
from modules.config import DEBUG_MODE

def test_empty_outputs():
    """Test various empty output scenarios"""
    
    print("Testing empty output debugging...")
    print(f"DEBUG_MODE is {'enabled' if DEBUG_MODE else 'disabled'}")
    print()
    
    test_cases = [
        ("", "Completely empty string"),
        ("   ", "Whitespace only"),
        ("abc", "No valid format"),
        ("12 3 4", "Too few parts"),
        ("12 3 4 01", "Exactly 4 parts (no grid data)"),
        ("12 3 4 01 10 01", "Valid format"),
        ("solve: train input1 output1 test tinput1 toutput1", "Text without numbers"),
        ("some random text with no structure", "Random text"),
        ("1 2 3 4 5 6 7 8 9", "Numbers but wrong format"),
    ]
    
    print("=" * 60)
    for i, (test_input, description) in enumerate(test_cases):
        print(f"\nTest {i+1}: {description}")
        print(f"Input: '{test_input}'")
        
        # Test output_to_string first
        grid_str = output_to_string(test_input)
        print(f"output_to_string result: '{grid_str}'")
        
        # Then test output_to_grid
        result = output_to_grid(test_input)
        print(f"output_to_grid result: {result}")
        print("-" * 40)
    
    print("\nEmpty output debugging test completed.")

if __name__ == "__main__":
    test_empty_outputs()