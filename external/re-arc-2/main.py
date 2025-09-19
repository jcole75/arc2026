"""
Example usage of RE-ARC-2 as described in README.md
"""

from re_arc import DataLoader
from re_arc.visualise import visualize_samples

if __name__ == "__main__":
    # Display available dataset names
    dataset_names = DataLoader.get_dataset_names()
    print("Available datasets:")
    print(f"  Core datasets: {dataset_names['core']}")
    print(f"  Additional datasets: {dataset_names['additional']}")
    print()
    
    # 1. Create a sampler that excludes ARC-2 eval dataset
    # Uses exclude parameter to exclude ARC-2 eval, loads all other core datasets plus additional datasets
    data_loader = DataLoader(exclude=["ARC-2 eval"], use_generators=True)
    
    # 2. Visualize multiple samples and save to disk
    visualize_samples(data_loader, n_samples=30, save_dir="data/visualizations")