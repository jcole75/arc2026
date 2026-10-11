"""C1 provenance contracts. Evaluation labels are never needed for data preparation."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SCHEMA = "arc2-opsd-c1-v1"
SOURCE_HASHES = {
    "training_challenges": "779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5",
    "training_solutions": "9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9",
    "eval_challenges": "e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8",
}
OUTPUT_ROOTS = (Path("/lambda/nfs/east-3/arc2026-drm/runs"), Path("/media/jcole75/8T/arc2026-runs"),
                Path("/home/ubuntu/runs"))  # H100 has host-local storage, without the GH200 NFS mount.


def now():
    return datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError("Refusing to replace frozen artifact: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def output_path(path):
    result = Path(path).resolve()
    if not any(result.is_relative_to(root) for root in OUTPUT_ROOTS):
        raise ValueError("Run artifacts must live under the designated NFS or local runs root")
    if any(p.startswith("arc3-") for p in result.parts):
        raise ValueError("ARC-3 path is outside C1 scope")
    return result


def fingerprint(task):
    # Ignore object ordering, whitespace, IDs, and embedded test labels. This catches renamed copies of eval tasks.
    pairs = sorted((digest({"input": p["input"], "output": p["output"]}) for p in task["train"]))
    tests = sorted(digest(p["input"]) for p in task["test"])
    return digest({"train": pairs, "test": tests})


def grid_ok(grid):
    return (isinstance(grid, list) and 0 < len(grid) <= 30 and isinstance(grid[0], list)
            and 0 < len(grid[0]) <= 30 and all(isinstance(r, list) and len(r) == len(grid[0]) for r in grid)
            and all(type(c) is int and 0 <= c <= 9 for r in grid for c in r))


def size_key(task):
    grids = [p[k] for p in task["train"] for k in ("input", "output")] + [p["input"] for p in task["test"]]
    return (max(len(g) * len(g[0]) for g in grids), sum(len(g) * len(g[0]) for g in grids))


def validate_sources(challenges, solutions, evaluation):
    if set(challenges) != set(solutions) or set(challenges) & set(evaluation):
        raise ValueError("Source split ID mismatch or evaluation overlap")
    forbidden = {fingerprint(t) for t in evaluation.values()}
    if any(fingerprint(t) in forbidden for t in challenges.values()):
        raise ValueError("Renamed/identical evaluation puzzle in training source")
    for tid, task in challenges.items():
        if len(task["test"]) != len(solutions[tid]) or not task["train"] or not task["test"]:
            raise ValueError("Invalid task/solution lengths: " + tid)
        if any("output" in p for p in task["test"]):
            raise ValueError("Test output embedded in student challenge")
        grids = [p[k] for p in task["train"] for k in ("input", "output")]
        grids += [p["input"] for p in task["test"]] + solutions[tid]
        if not all(grid_ok(g) for g in grids):
            raise ValueError("Invalid ARC grid: " + tid)


def load_panel(path):
    root = Path(path)
    manifest = read_json(root / "manifest.json")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unknown panel schema")
    for name, expected in manifest["files_sha256"].items():
        if file_hash(root / name) != expected:
            raise ValueError("Frozen panel artifact changed: " + name)
    challenges, solutions = read_json(root / "challenges.json"), read_json(root / "host/solutions.json")
    excluded = read_json(root / "host/excluded_eval120_ids.json")
    if set(challenges) != set(manifest["task_ids"]) or set(challenges) & set(excluded):
        raise ValueError("Panel membership changed or evaluation task included")
    if set(solutions) != set(challenges):
        raise ValueError("Panel solutions mismatch")
    for role in ("train", "validation", "pilot"):
        if digest(manifest["roles"][role]) != manifest["role_ids_sha256"][role]:
            raise ValueError("Role hash mismatch")
    roles = [set(manifest["roles"][r]) for r in ("train", "validation", "pilot")]
    if any(roles[i] & roles[j] for i in range(3) for j in range(i)) or set.union(*roles) != set(challenges):
        raise ValueError("Roles overlap or fail to partition the panel")
    return manifest, challenges, solutions
