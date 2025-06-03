#!/usr/bin/env python3
"""
Quick test to verify the plot saving functionality works correctly.
"""
import os
import tempfile
import matplotlib.pyplot as plt

# Set matplotlib to use non-interactive backend
import matplotlib
matplotlib.use('Agg')

def test_plot_saving():
    """Test if we can save plots without displaying them."""
    
    # Create a simple test plot
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    ax.plot([1, 2, 3, 4], [1, 4, 2, 3], 'o-')
    ax.set_title("Test Plot")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    
    # Test saving to a temporary file
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
        save_path = tmp_file.name
    
    try:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # Check if file was created and has content
        if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
            print(f"✅ Plot saved successfully to {save_path}")
            print(f"   File size: {os.path.getsize(save_path)} bytes")
            
            # Clean up
            os.unlink(save_path)
            return True
        else:
            print(f"❌ Plot file was not created or is empty: {save_path}")
            return False
            
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")
        plt.close(fig)
        if os.path.exists(save_path):
            os.unlink(save_path)
        return False

if __name__ == "__main__":
    print("Testing plot saving functionality...")
    success = test_plot_saving()
    print(f"Test result: {'PASSED' if success else 'FAILED'}")
