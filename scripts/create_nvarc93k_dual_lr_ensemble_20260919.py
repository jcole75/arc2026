#!/usr/bin/env python3
"""Build the four-L4 NVARC93K dual-learning-rate submission notebook."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
SOURCE_SHA256 = "b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19"
COMPAT_SOURCE = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-multitest-first-20260915.ipynb"
COMPAT_SOURCE_SHA256 = "90ed3870ca6518167df7786908ad414533ade5af26a6edf92fbf86270abb216c"
PRIMARY_THEN_FILL = os.getenv("NVARC_PRIMARY_THEN_FILL") == "1"
OUTPUT = ROOT / (
    "notebooks/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921.ipynb"
    if PRIMARY_THEN_FILL
    else "notebooks/nvarc93k-dual-lr-first-candidate-20260919.ipynb"
)
SLUG = (
    "jcole75/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921"
    if PRIMARY_THEN_FILL
    else "jcole75/nvarc93k-dual-lr-first-candidate-ensemble-20260919"
)
TITLE = (
    "NVARC93K 5e-5 primary then 2e-5 unattempted fill 20260921"
    if PRIMARY_THEN_FILL
    else "NVARC93K dual LR first-candidate ensemble 20260919"
)
DIAGNOSTIC_ONE_TASK = os.getenv("NVARC_DIAGNOSTIC_ONE_TASK") == "1"


def _text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _set_text(cell: dict, source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)
    if cell.get("cell_type") == "code":
        cell["execution_count"] = None
        cell["outputs"] = []


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one anchor, found {count}")
    return source.replace(old, new, 1)


def _runtime_compatibility_sources() -> tuple[str, str]:
    # Kaggle's current Python 3.12 image provides compatible compiled packages,
    # while the utility kernel contains the exact pure-Python NVARC stack used
    # by the proven submission (Transformers 4.55.4 / Unsloth 2025.9.7).
    # Import and cache compiled packages from the system image first, then put
    # the utility path first for Transformers, PEFT, TRL, Accelerate and
    # Unsloth.  Using system Transformers 5.0 with the old Unsloth trainer made
    # every TTT loss NaN even though the process exited normally.
    source = r'''from __future__ import annotations

import importlib
import os
import sys

_utility = [p for p in sys.path if "pip_install_unsloth_flash_patch" in p]
_system = [p for p in sys.path if "pip_install_unsloth_flash_patch" not in p]
sys.path[:] = _system + _utility

_compiled_roots = (
    "numpy", "torch", "pandas", "pyarrow", "scipy", "sklearn", "PIL",
    "tokenizers", "safetensors", "sentencepiece", "regex", "psutil", "xxhash",
)
_preloaded = {}
for _name in _compiled_roots:
    try:
        _module = importlib.import_module(_name)
        _preloaded[_name] = getattr(_module, "__version__", "loaded")
    except Exception as _exc:
        _preloaded[_name] = f"unavailable:{type(_exc).__name__}"

sys.path[:] = _utility + _system
_env_paths = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]
_env_utility = [p for p in _env_paths if "pip_install_unsloth_flash_patch" in p]
_env_system = [p for p in _env_paths if "pip_install_unsloth_flash_patch" not in p]
if not _env_utility:
    _env_utility = list(_utility)
os.environ["PYTHONPATH"] = ":".join(_env_utility + _env_system)

for _key in list(sys.modules):
    if _key == "torchao" or _key.startswith("torchao."):
        del sys.modules[_key]
sys.modules["torchao"] = None

print("Hybrid NVARC runtime:", {"utility_paths": _utility, "compiled": _preloaded})
'''
    return source, source


def _import_runtime_compat(source: str) -> str:
    magic = ""
    if source.startswith("%%writefile "):
        magic, source = source.split("\n", 1)
        magic += "\n"
    future = "from __future__ import annotations\n"
    if future in source:
        source = source.replace(future, future + "\nimport runtime_compat\n", 1)
    else:
        source = "import runtime_compat\n" + source
    return magic + source


MAKE_SUBMISSION = '''%%writefile make_submission.py
from __future__ import annotations

import json
import os
import traceback

import settings as CFG
from arc_decoder import ArcDecoder
from arc_loader import ArcDataset


ARM_DIRS = ("lr2p5e5", "lr5e5")


def valid_grid(value):
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(isinstance(cell, int) and 0 <= cell <= 9 for row in value for cell in row)
    )


def grid_key(grid):
    return tuple(tuple(row) for row in grid)


def selected_submission(data, arm_dir):
    path = os.path.join(CFG.OUTPUT_DIR, arm_dir)
    os.makedirs(path, exist_ok=True)
    decoder = ArcDecoder(data.split_multi_replies(), n_guesses=CFG.N_GUESSES)
    decoder.load_decoded_results(path)
    selected = decoder.run_selection_algo(CFG.SELECTION_ALGORITHM)
    return data.get_submission(selected), len(selected)


def merge_row(low_row, high_row, fallback_row):
    # The preregistered policy gives each LR's first candidate one official slot.
    # Second candidates are considered only to replace a missing or duplicate grid.
    ordered = [
        low_row.get("attempt_1"),
        high_row.get("attempt_1"),
        low_row.get("attempt_2"),
        high_row.get("attempt_2"),
        fallback_row.get("attempt_1"),
        fallback_row.get("attempt_2"),
    ]
    chosen = []
    seen = set()
    for grid in ordered:
        if not valid_grid(grid):
            continue
        key = grid_key(grid)
        if key in seen:
            continue
        chosen.append(grid)
        seen.add(key)
        if len(chosen) == 2:
            break
    if not chosen:
        chosen = [[[0]]]
    if len(chosen) == 1:
        chosen.append(chosen[0])
    return {"attempt_1": chosen[0], "attempt_2": chosen[1]}


def main():
    CFG.apply_runtime_environment()
    try:
        data = ArcDataset.from_file(CFG.challenges_path())
        fallback = data.get_submission({})
        low, low_count = selected_submission(data, ARM_DIRS[0])
        high, high_count = selected_submission(data, ARM_DIRS[1])
        submission = {}
        distinct_slots = 0
        for task_id, fallback_rows in fallback.items():
            submission[task_id] = []
            for index, fallback_row in enumerate(fallback_rows):
                row = merge_row(low[task_id][index], high[task_id][index], fallback_row)
                distinct_slots += int(grid_key(row["attempt_1"]) != grid_key(row["attempt_2"]))
                submission[task_id].append(row)

        tmp_path = f"{CFG.SUBMISSION_PATH}.tmp"
        with open(tmp_path, "w") as handle:
            json.dump(submission, handle)
        os.replace(tmp_path, CFG.SUBMISSION_PATH)
        receipt = {
            "policy": "attempt_1=lr2.5e-5 first candidate; attempt_2=lr5e-5 first candidate; deduplicate with second-candidate fallback",
            "lr2p5e5_decoded_outputs": low_count,
            "lr5e5_decoded_outputs": high_count,
            "task_count": len(submission),
            "test_output_count": sum(len(rows) for rows in submission.values()),
            "distinct_attempt_pairs": distinct_slots,
        }
        with open("dual_lr_merge_receipt.json.tmp", "w") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True)
        os.replace("dual_lr_merge_receipt.json.tmp", "dual_lr_merge_receipt.json")
        print("*** Wrote dual-LR submission:", json.dumps(receipt, sort_keys=True))
    except Exception:
        print("*** Dual-LR submission generation failed; writing minimal fallback.")
        traceback.print_exc()
        data = ArcDataset.from_file(CFG.challenges_path())
        with open(CFG.SUBMISSION_PATH, "w") as handle:
            json.dump(data.get_submission({}), handle)


if __name__ == "__main__":
    main()
'''


def build_notebook() -> dict:
    raw = SOURCE.read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    if observed != SOURCE_SHA256:
        raise RuntimeError(f"audited source notebook changed: {observed}")
    notebook = copy.deepcopy(json.loads(raw))

    intro = _text(notebook["cells"][0])
    intro += (
        "\n\n## Dual learning-rate first-candidate ensemble\n\n"
        "The four L4 workers are split into two independent two-GPU NVARC arms. "
        "Both arms process the same label-free shortest-job-first task order with "
        "four training augmentation passes. One uses LR 2.5e-5 and the other LR "
        "5e-5. The first candidate from each arm occupies one official answer slot; "
        "second candidates are used only when a first candidate is absent or duplicated.\n"
    )
    _set_text(notebook["cells"][0], intro)

    solver = _text(notebook["cells"][5])
    solver = _replace_once(
        solver,
        "        learning_rate=5e-5,\n",
        '        learning_rate=float(os.environ.get("NVARC_DUAL_LR", "5e-5")),\n',
        "solver learning rate",
    )
    solver = _replace_once(
        solver,
        '        half_precision_backend="cpu_amp",\n',
        "",
        "remove obsolete half precision backend",
    )
    solver = _replace_once(
        solver,
        "        no_cuda=False,\n",
        "",
        "remove obsolete no cuda argument",
    )
    solver = _replace_once(
        solver,
        "from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments\n\n",
        '''from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments

# The Kaggle Python 3.12 runtime cannot load the utility kernel's xFormers
# extension.  Unsloth resolves this global while importing its model modules,
# so install the SDPA implementation only after Unsloth has loaded them.
import sys as _sys
import torch.nn.functional as _F


def _fallback_flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k.transpose(1, 2)
    v_sdpa = v.transpose(1, 2)
    if q_sdpa.shape[1] != k_sdpa.shape[1]:
        n_rep = q_sdpa.shape[1] // k_sdpa.shape[1]
        k_sdpa = k_sdpa.repeat_interleave(n_rep, dim=1)
        v_sdpa = v_sdpa.repeat_interleave(n_rep, dim=1)
    # The legacy Unsloth Qwen3 patch calls flash_attn_func without passing its
    # causal flag.  A full-sequence training call still has to be causal;
    # otherwise every answer token can see future answer tokens and TTT is
    # invalid.  Cached decoding has q_len < kv_len (normally q_len == 1), for
    # which PyTorch's upper-left is_causal mask would incorrectly expose only
    # the first cached key, so retain the caller's non-causal behavior there.
    full_sequence = q_sdpa.shape[-2] == k_sdpa.shape[-2] and q_sdpa.shape[-2] > 1
    use_causal = bool(causal) or full_sequence
    out = _F.scaled_dot_product_attention(
        q_sdpa, k_sdpa, v_sdpa, is_causal=use_causal
    )
    return out.transpose(1, 2)


_patched_flash_modules = []
for _module_name in ("unsloth.models.qwen3", "unsloth.models.llama"):
    if _module_name in _sys.modules:
        _module = _sys.modules[_module_name]
        if not hasattr(_module, "flash_attn_func") or _module.flash_attn_func is None:
            _module.flash_attn_func = _fallback_flash_attn_func
            _patched_flash_modules.append(_module_name)
print(f"Installed SDPA flash-attention fallback: {_patched_flash_modules}")

''',
        "post-Unsloth flash attention fallback",
    )
    solver = _replace_once(
        solver,
        '''        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
            trainer = UnslothFixedTrainer(
''',
        '''        probe_receipt = {}
        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
            trainer = UnslothFixedTrainer(
''',
        "initialize training probe receipt",
    )
    solver = _replace_once(
        solver,
        '''                callbacks=[TimeoutCallback(end_time)],
            )
            stats = trainer.train()
''',
        '''                callbacks=[TimeoutCallback(end_time)],
            )
            probe_batch = next(iter(trainer.get_train_dataloader()))
            probe_labels = probe_batch["labels"]
            probe_receipt["tokens"] = int(probe_labels.numel())
            probe_receipt["supervised_tokens"] = int((probe_labels != -100).sum().item())
            probe_inputs = {
                key: value.to(model.device) if hasattr(value, "to") else value
                for key, value in probe_batch.items()
            }
            model.eval()
            with torch.no_grad():
                probe_outputs = model(**probe_inputs)
            probe_loss = probe_outputs["loss"] if isinstance(probe_outputs, dict) else probe_outputs[0]
            probe_receipt["loss"] = float(probe_loss.detach().float().cpu())
            probe_receipt["finite_loss"] = bool(np.isfinite(probe_receipt["loss"]))
            if not probe_receipt["finite_loss"]:
                raise RuntimeError(f"non-finite first-batch loss: {probe_receipt['loss']}")
            model.train()
            stats = trainer.train()
''',
        "measure the first supervised batch",
    )
    solver = _replace_once(
        solver,
        '''        print(f"[Rank {rank}] allocated {memory_allocated}MB for training group [{group_label}]")
        print(f"[Rank {rank}] training stats for group [{group_label}]: {stats}")
''',
        '''        print(f"[Rank {rank}] training probe for group [{group_label}]: {probe_receipt}")
        print(f"[Rank {rank}] allocated {memory_allocated}MB for training group [{group_label}]")
        print(f"[Rank {rank}] training stats for group [{group_label}]: {stats}")
''',
        "print training probe receipt",
    )
    _set_text(notebook["cells"][5], solver)

    if DIAGNOSTIC_ONE_TASK:
        settings = _text(notebook["cells"][2])
        settings = _replace_once(
            settings,
            'EVAL_ONLY_KEYS = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]',
            'EVAL_ONLY_KEYS = ["36a08778"]',
            "diagnostic one-task panel",
        )
        _set_text(notebook["cells"][2], settings)

    starter = _text(notebook["cells"][6])
    starter = _replace_once(
        starter,
        "def local_worker(rank, queue, end_time):\n",
        "def local_worker(rank, queues, end_time):\n",
        "starter worker signature",
    )
    starter = _replace_once(
        starter,
        '    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)\n\n',
        '    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)\n'
        '    arm = "lr2p5e5" if rank < 2 else "lr5e5"\n'
        '    os.environ["NVARC_DUAL_LR"] = "2.5e-5" if arm == "lr2p5e5" else "5e-5"\n'
        '    CFG.OUTPUT_DIR = os.path.join(CFG.OUTPUT_DIR, arm)\n'
        '    queue = queues[arm]\n'
        '    print(f"[Rank {rank}] arm={arm} learning_rate={os.environ[\'NVARC_DUAL_LR\']} output={CFG.OUTPUT_DIR}")\n\n',
        "starter arm routing",
    )
    starter = _replace_once(
        starter,
        '    import torch\n    torch.set_default_device("cpu")\n',
        '    # Import CUDA-initializing extensions only after this process sees\n'
        '    # one L4. Unsloth addresses its worker GPU as local cuda:0.\n'
        '    import sys\n'
        '    _utility_paths = [p for p in list(sys.path) if "pip_install_unsloth_flash_patch" in p]\n'
        '    for _path in _utility_paths:\n'
        '        while _path in sys.path:\n'
        '            sys.path.remove(_path)\n'
        '    import triton, torchvision\n'
        '    sys.path[:0] = _utility_paths\n'
        '    import bitsandbytes\n'
        '    import torch\n'
        '    torch.cuda.set_device(0)\n'
        '    torch.set_default_device("cpu")\n',
        "explicit per-worker CUDA device",
    )
    old_queues = '''    manager = mp.Manager()
    queue = manager.Queue()
    for group in groups:
        queue.put(group)
    for _ in range(CFG.NUM_GPUS):
        queue.put(None)

    clear_worker_flags(CFG.NUM_GPUS)
    mp.spawn(local_worker, args=(queue, end_time), nprocs=CFG.NUM_GPUS, join=True)
'''
    new_queues = '''    manager = mp.Manager()
    queues = {"lr2p5e5": manager.Queue(), "lr5e5": manager.Queue()}
    for queue in queues.values():
        for group in groups:
            queue.put(group)
        for _ in range(CFG.NUM_GPUS // 2):
            queue.put(None)

    clear_worker_flags(CFG.NUM_GPUS)
    mp.spawn(local_worker, args=(queues, end_time), nprocs=CFG.NUM_GPUS, join=True)
'''
    starter = _replace_once(starter, old_queues, new_queues, "starter dual queues")

    if PRIMARY_THEN_FILL:
        starter = _replace_once(
            starter,
            "def local_worker(rank, queues, end_time):\n",
            "def local_worker(rank, queue, end_time, arm, learning_rate):\n",
            "primary/fill worker signature",
        )
        starter = _replace_once(
            starter,
            '''    arm = "lr2p5e5" if rank < 2 else "lr5e5"
    os.environ["NVARC_DUAL_LR"] = "2.5e-5" if arm == "lr2p5e5" else "5e-5"
    CFG.OUTPUT_DIR = os.path.join(CFG.OUTPUT_DIR, arm)
    queue = queues[arm]
    print(f"[Rank {rank}] arm={arm} learning_rate={os.environ['NVARC_DUAL_LR']} output={CFG.OUTPUT_DIR}")
''',
            '''    os.environ["NVARC_DUAL_LR"] = str(learning_rate)
    CFG.OUTPUT_DIR = os.path.join(CFG.OUTPUT_DIR, arm)
    print(f"[Rank {rank}] arm={arm} learning_rate={os.environ['NVARC_DUAL_LR']} output={CFG.OUTPUT_DIR}")
''',
            "primary/fill arm routing",
        )
        starter = _replace_once(
            starter,
            new_queues,
            '''    manager = mp.Manager()

    def run_phase(arm, learning_rate, phase_keys):
        if not phase_keys:
            print(f"Skipping {arm}: no eligible tasks")
            return
        if time.time() + CFG.MIN_SECONDS_TO_START_GROUP >= end_time:
            print(f"Skipping {arm}: insufficient global time remains")
            return
        queue = manager.Queue()
        for group in chunked(phase_keys, CFG.TTT_GROUP_SIZE):
            queue.put(group)
        for _ in range(CFG.NUM_GPUS):
            queue.put(None)
        clear_worker_flags(CFG.NUM_GPUS)
        print(f"Starting {arm} on all {CFG.NUM_GPUS} GPUs at LR={learning_rate}")
        mp.spawn(
            local_worker,
            args=(queue, end_time, arm, learning_rate),
            nprocs=CFG.NUM_GPUS,
            join=True,
        )

    def attempted_base_keys(arm):
        output_dir = Path(CFG.OUTPUT_DIR) / arm
        if not output_dir.is_dir():
            return set()
        return {
            path.name.split(".", 1)[0]
            for path in output_dir.iterdir()
            if path.is_file() and not path.name.startswith(".")
        }

    # Coverage first: run the proven 5e-5 policy on every task using L4x4.
    run_phase("lr5e5", "5e-5", keys)

    # A task is eligible for lower-LR fill only when 5e-5 failed to emit at
    # least one expected test-row artifact. Do not duplicate completed tasks.
    with open(CFG.challenges_path(), "r") as handle:
        challenge_data = json.load(handle)
    attempted = attempted_base_keys("lr5e5")
    missing_keys = [
        key
        for key in keys
        if any(
            f"{key}_{index}" not in attempted
            for index in range(len(challenge_data[key].get("test", [])))
        )
    ]
    print(f"5e-5 left {len(missing_keys)}/{len(keys)} tasks incomplete; lower-LR fill is restricted to those tasks")
    run_phase("lr2e5", "2e-5", missing_keys)
''',
            "primary/fill sequential phases",
        )
    _set_text(notebook["cells"][6], starter)

    _set_text(notebook["cells"][7], MAKE_SUBMISSION)

    if PRIMARY_THEN_FILL:
        merger = _text(notebook["cells"][7])
        merger = merger.replace(
            'ARM_DIRS = ("lr2p5e5", "lr5e5")',
            'ARM_DIRS = ("lr2e5", "lr5e5")',
        )
        merger = merger.replace(
            "    return data.get_submission(selected), len(selected)\n",
            "    return data.get_submission(selected), set(selected)\n",
        )
        merger = _replace_once(
            merger,
            "def merge_row(low_row, high_row, fallback_row):\n",
            "def merge_row(low_row, high_row, fallback_row, high_attempted):\n",
            "coverage-fallback merge signature",
        )
        merger = _replace_once(
            merger,
            '''    # The preregistered policy gives each LR's first candidate one official slot.
    # Second candidates are considered only to replace a missing or duplicate grid.
    ordered = [
        low_row.get("attempt_1"),
        high_row.get("attempt_1"),
        low_row.get("attempt_2"),
        high_row.get("attempt_2"),
        fallback_row.get("attempt_1"),
        fallback_row.get("attempt_2"),
    ]
''',
            '''    # Preserve both 5e-5 candidates whenever that row was attempted.
    # The lower LR is a task-coverage fallback, never a candidate replacement.
    ordered = (
        [high_row.get("attempt_1"), high_row.get("attempt_2")]
        if high_attempted
        else [low_row.get("attempt_1"), low_row.get("attempt_2")]
    ) + [fallback_row.get("attempt_1"), fallback_row.get("attempt_2")]
''',
            "coverage-fallback merge policy",
        )
        merger = _replace_once(
            merger,
            "        low, low_count = selected_submission(data, ARM_DIRS[0])\n        high, high_count = selected_submission(data, ARM_DIRS[1])\n",
            "        low, low_keys = selected_submission(data, ARM_DIRS[0])\n        high, high_keys = selected_submission(data, ARM_DIRS[1])\n",
            "coverage-fallback selected keys",
        )
        merger = _replace_once(
            merger,
            "                row = merge_row(low[task_id][index], high[task_id][index], fallback_row)\n",
            '''                base_key = f"{task_id}_{index}"
                row = merge_row(
                    low[task_id][index],
                    high[task_id][index],
                    fallback_row,
                    high_attempted=base_key in high_keys,
                )
''',
            "coverage-fallback row merge",
        )
        merger = merger.replace(
            '"lr2p5e5_decoded_outputs": low_count,',
            '"lr2e5_decoded_outputs": len(low_keys),',
        ).replace(
            '"lr5e5_decoded_outputs": high_count,',
            '"lr5e5_decoded_outputs": len(high_keys),',
        ).replace(
            '"policy": "attempt_1=lr2.5e-5 first candidate; attempt_2=lr5e-5 first candidate; deduplicate with second-candidate fallback",',
            '"policy": "preserve both lr5e-5 candidates when attempted; use lr2e-5 only for rows not attempted by lr5e-5",',
        )
        _set_text(notebook["cells"][7], merger)

    run_all = _text(notebook["cells"][8])
    old_signature = '''        def output_signature():
            try:
                entries = []
                for name in sorted(os.listdir(CFG.OUTPUT_DIR)):
                    if name.startswith(".") or name.endswith((".tmp", ".lock")):
                        continue
                    path = os.path.join(CFG.OUTPUT_DIR, name)
                    try:
                        stat = os.stat(path)
                    except OSError:
                        continue
                    if os.path.isfile(path):
                        entries.append((name, stat.st_size, stat.st_mtime_ns))
                return tuple(entries)
            except OSError:
                return ()
'''
    new_signature = '''        def output_signature():
            try:
                entries = []
                for root, _dirs, files in os.walk(CFG.OUTPUT_DIR):
                    for name in sorted(files):
                        if name.startswith(".") or name.endswith((".tmp", ".lock")):
                            continue
                        path = os.path.join(root, name)
                        try:
                            stat = os.stat(path)
                        except OSError:
                            continue
                        entries.append((os.path.relpath(path, CFG.OUTPUT_DIR), stat.st_size, stat.st_mtime_ns))
                return tuple(sorted(entries))
            except OSError:
                return ()
'''
    run_all = _replace_once(run_all, old_signature, new_signature, "recursive output signature")
    _set_text(notebook["cells"][8], run_all)

    # The runner deliberately preserves partial work when an individual worker
    # fails.  The notebook entrypoint must still fail closed when the runtime is
    # broken before it can produce a complete competition artifact; otherwise
    # Kaggle reports the kernel as COMPLETE even though submission.json is
    # absent (the failure mode caught on the first upload).
    _set_text(
        notebook["cells"][9],
        '''import json
import subprocess
import sys
from pathlib import Path

import settings as CFG

result = subprocess.run([sys.executable, "run_all.py"], check=False)
print("run_all.py return code:", result.returncode)
if result.returncode != 0:
    raise RuntimeError(f"run_all.py failed with return code {result.returncode}")

submission_path = Path(CFG.SUBMISSION_PATH)
if not submission_path.is_file():
    raise RuntimeError(f"required submission artifact is missing: {submission_path}")

receipt_path = Path("dual_lr_merge_receipt.json")
if not receipt_path.is_file():
    raise RuntimeError(f"required merge receipt is missing: {receipt_path}")
receipt = json.loads(receipt_path.read_text())
if not CFG.is_rerun() and CFG.EVAL_ONLY_KEYS is not None:
    expected_visible_outputs = sum(
        len(challenges_task["test"])
        for task_id, challenges_task in json.loads(Path(CFG.challenges_path()).read_text()).items()
        if task_id in set(CFG.EVAL_ONLY_KEYS)
    )
else:
    expected_visible_outputs = 1
for arm in ("lr2p5e5_decoded_outputs", "lr5e5_decoded_outputs"):
    actual_outputs = int(receipt.get(arm, 0))
    if actual_outputs < expected_visible_outputs:
        raise RuntimeError(
            f"{arm} decoded only {actual_outputs}/{expected_visible_outputs} required outputs"
        )

challenges = json.loads(Path(CFG.challenges_path()).read_text())
submission = json.loads(submission_path.read_text())
if set(submission) != set(challenges):
    missing = sorted(set(challenges) - set(submission))
    extra = sorted(set(submission) - set(challenges))
    raise RuntimeError(f"submission task coverage mismatch; missing={missing[:5]} extra={extra[:5]}")

for task_id, task in challenges.items():
    rows = submission[task_id]
    if len(rows) != len(task["test"]):
        raise RuntimeError(
            f"submission test-row mismatch for {task_id}: {len(rows)} != {len(task['test'])}"
        )
    for index, row in enumerate(rows):
        if set(row) != {"attempt_1", "attempt_2"}:
            raise RuntimeError(f"invalid answer slots for {task_id}[{index}]")
        for slot in ("attempt_1", "attempt_2"):
            grid = row[slot]
            if (
                not isinstance(grid, list)
                or not grid
                or not all(isinstance(line, list) and line for line in grid)
                or len({len(line) for line in grid}) != 1
                or not all(isinstance(value, int) and 0 <= value <= 9 for line in grid for value in line)
            ):
                raise RuntimeError(f"invalid grid for {task_id}[{index}].{slot}")

print(
    "Validated complete submission artifact:",
    {"tasks": len(submission), "test_outputs": sum(len(rows) for rows in submission.values())},
)
''',
    )
    if PRIMARY_THEN_FILL:
        entrypoint = _text(notebook["cells"][9])
        entrypoint = _replace_once(
            entrypoint,
            '''for arm in ("lr2p5e5_decoded_outputs", "lr5e5_decoded_outputs"):
    actual_outputs = int(receipt.get(arm, 0))
    if actual_outputs < expected_visible_outputs:
        raise RuntimeError(
            f"{arm} decoded only {actual_outputs}/{expected_visible_outputs} required outputs"
        )
''',
            '''# The lower-LR arm is optional because it runs only missing primary rows.
primary_outputs = int(receipt.get("lr5e5_decoded_outputs", 0))
if primary_outputs < expected_visible_outputs:
    raise RuntimeError(
        f"lr5e5 decoded only {primary_outputs}/{expected_visible_outputs} required outputs"
    )
''',
            "coverage-fallback entrypoint validation",
        )
        _set_text(notebook["cells"][9], entrypoint)

    # Kaggle's hidden rerun currently uses Python 3.12 even when the visible
    # kernel is pinned to the older image.  The Sorokin utility kernel contains
    # Python-3.11 NumPy/Torch binaries, so every interpreter must put Kaggle's
    # system packages first before importing the NVARC stack.  This shim comes
    # from a notebook that already completed a hidden Python-3.12 rerun.
    bootstrap, runtime_module = _runtime_compatibility_sources()
    for index in range(2, 10):
        _set_text(notebook["cells"][index], _import_runtime_compat(_text(notebook["cells"][index])))

    compat_write = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ("%%writefile runtime_compat.py\n" + runtime_module).splitlines(keepends=True),
    }
    compat_bootstrap = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": (
            bootstrap
            + "\nimport numpy as _np\n"
            + "import torch as _torch\n"
            + "print('Runtime compatibility receipt:', {\n"
            + "    'python': sys.version,\n"
            + "    'numpy_version': _np.__version__,\n"
            + "    'numpy_file': _np.__file__,\n"
            + "    'torch_version': _torch.__version__,\n"
            + "    'torch_file': _torch.__file__,\n"
            + "})\n"
        ).splitlines(keepends=True),
    }
    notebook["cells"][2:2] = [compat_write, compat_bootstrap]

    notebook.setdefault("metadata", {})["arc2026_dual_lr"] = {
        "policy": (
            "all four GPUs run 5e-5 primary; 2e-5 runs only tasks with missing 5e-5 rows"
            if PRIMARY_THEN_FILL
            else "first candidate from each LR"
        ),
        "learning_rates": ([2e-5, 5e-5] if PRIMARY_THEN_FILL else [2.5e-5, 5e-5]),
        "workers_per_arm": 4 if PRIMARY_THEN_FILL else 2,
        "train_aug_permute_n": 4,
        "source_sha256": SOURCE_SHA256,
        "python312_compat_source_sha256": COMPAT_SOURCE_SHA256,
    }
    if PRIMARY_THEN_FILL:
        _set_text(
            notebook["cells"][0],
            '''### Refactored ARC solution — exact augmentation counts
Settings are regular Python variables in `settings.py`.
`*_AUG_EXACT_COUNT` can be set to produce an exact number of augmented items; leave it as `None` to use the legacy `8 * *_AUG_PERMUTE_N` method.

## 5e-5 coverage first, then 2e-5 missing-task fill

All four L4 workers first process the complete label-safe shortest-job-first
task queue at LR 5e-5. The lower-LR phase is restricted to tasks for which the
primary phase did not emit every expected test-row artifact. Both 5e-5
candidates are preserved for every primary-attempted row; 2e-5 candidates are
used only where no 5e-5 row exists.
''',
        )
    return notebook


def validate_notebook(notebook: dict) -> None:
    for index in range(2, 12):
        source = _text(notebook["cells"][index])
        if source.startswith("%%writefile "):
            source = source.split("\n", 1)[1]
        compile(source, f"<generated-cell-{index}>", "exec")
    starter = _text(notebook["cells"][8])
    solver = _text(notebook["cells"][7])
    merger = _text(notebook["cells"][9])
    if PRIMARY_THEN_FILL:
        assert 'run_phase("lr5e5", "5e-5", keys)' in starter
        assert 'run_phase("lr2e5", "2e-5", missing_keys)' in starter
        assert 'lower-LR fill is restricted to those tasks' in starter
        assert 'args=(queue, end_time, arm, learning_rate)' in starter
    else:
        assert 'queues = {"lr2p5e5": manager.Queue(), "lr5e5": manager.Queue()}' in starter
    assert 'float(os.environ.get("NVARC_DUAL_LR", "5e-5"))' in solver
    assert "Installed SDPA flash-attention fallback" in solver
    assert 'low_row.get("attempt_1")' in merger
    assert 'high_row.get("attempt_1")' in merger
    if PRIMARY_THEN_FILL:
        assert 'if high_attempted' in merger
        assert 'ARM_DIRS = ("lr2e5", "lr5e5")' in merger
        assert 'preserve both lr5e-5 candidates when attempted' in merger
    assert "Validated complete submission artifact:" in _text(notebook["cells"][11])
    assert "Runtime compatibility receipt:" in _text(notebook["cells"][3])
    for index in range(4, 12):
        assert "import runtime_compat" in _text(notebook["cells"][index])


def main() -> None:
    notebook = build_notebook()
    validate_notebook(notebook)
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    print(f"Generated {OUTPUT}")
    print(f"sha256={hashlib.sha256(payload.encode()).hexdigest()}")
    print(f"kernel={SLUG}")


if __name__ == "__main__":
    main()
