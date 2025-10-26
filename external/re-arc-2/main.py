"""
Example usage of RE-ARC-2 as described in README.md
"""

from pathlib import Path
import sys

from re_arc import DataLoader
from re_arc.visualise import visualize_samples

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:  # Optional import when running inside the ARC solution tree
    from src.modules.power_sampling import PowerSampler, PowerSamplingSettings, estimate_task_weight
except Exception:  # pragma: no cover - keep demo resilient if module missing
    PowerSampler = None  # type: ignore
    PowerSamplingSettings = None  # type: ignore
    estimate_task_weight = None  # type: ignore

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

    if PowerSampler is not None and estimate_task_weight is not None:
        try:
            if hasattr(data_loader, "reset"):
                data_loader.reset()
        except Exception:
            pass

        sampled_puzzles = []
        try:
            for puzzle in data_loader:
                sampled_puzzles.append(puzzle)
                if len(sampled_puzzles) >= 200:
                    break
        finally:
            try:
                if hasattr(data_loader, "reset"):
                    data_loader.reset()
            except Exception:
                pass

        weights = {}
        for puzzle in sampled_puzzles:
            task_id = puzzle.get("task_id") or f"task_{len(weights)}"
            proxy_task = {"train": puzzle.get("train", []), "test": puzzle.get("test", [])}
            weights[str(task_id)] = estimate_task_weight(proxy_task)

        if weights:
            settings = PowerSamplingSettings.from_config({"enabled": True, "power": 1.4, "burn_in": 48, "seed": 13})
            sampler = PowerSampler(list(weights.keys()), weights, power=settings.power, burn_in=settings.burn_in, seed=settings.seed)
            sample_count = min(10, len(weights))
            draws = sampler.sample(sample_count)
            print("\nPower-sampled task IDs (demo):")
            for idx, task_id in enumerate(draws, start=1):
                weight = weights.get(task_id)
                print(f"  {idx:02d}. {task_id} (weight={weight:.2f})")
        else:
            print("No puzzles available for power sampling demo.")
    else:
        print("Power sampling demo skipped (module unavailable).")
