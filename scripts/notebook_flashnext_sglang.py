"""C25 builder extension. Every runtime dependency except packages is inline."""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from c24_sglang_prune import PRUNE25_SHA, load_plan
from c25_flashnext_runtime import validate_settings

ROOT = Path(__file__).resolve().parents[1]
SLUG = "arc2026-nvarc38-flashnext-sglang-v030-20261016"
REFERENCE = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-first-fp32ssm-v030-20261006.ipynb"
REFERENCE_SHA = "3e3bbcb7483b63ebb3e6397fe7007fe676dd45d657b5e5b22bb2d4989732a70f"
TONIGHT = ROOT / "notebooks/arc2026-n24-fp8-triton-nvarclong-nvslot2-v030-20261015.ipynb"
TONIGHT_SHA = "cbc58af30a8213d847a829d10f78e982935c74ea841439e1178053c149282ab9"
WHEELHOUSE = "jcole75/c24-sglang-0-5-21-cu130-py312-sm89"
WHEEL_MANIFEST_SHA = "dc3fb7bf4f27dbae1b2d0da578475b0bdb3e2809bdd7fb9349fa564f2b02dde0"
MODEL = "keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
NVARC_CELLS = (1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 29, 30, 31, 32)
INLINE_PATH = "/kaggle/working/nvarc_opencode_l4_readable_20260922/bundle"
MODULES = ("c24_sglang_canary.py", "c24_sglang_prune.py", "c23c_flashnext_budget.py", "c25_flashnext_runtime.py")

EARLY_FALLBACK = '''# Complete fallback before runtime imports, NVARC, installs, or any model.
_c25_working = Path('/kaggle/working')
_c25_working.mkdir(parents=True, exist_ok=True)
if INLINE_VALIDATION_INFO.get('enabled'):
    _c25_input = Path(INLINE_VALIDATION_INFO['challenge_path'])
else:
    _c25_input = next(p for p in (
        Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json'),
        Path('/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json')) if p.is_file())
_c25_tasks = json.loads(_c25_input.read_text())
_c25_fallback = {t: [{'attempt_1': [[0]], 'attempt_2': [[0]]} for _ in task['test']]
                 for t, task in _c25_tasks.items()}
for _c25_name in ('c25_initial_fallback.json', 'submission.json'):
    _c25_path = _c25_working / _c25_name
    _c25_tmp = _c25_path.with_name(_c25_path.name + '.tmp')
    _c25_tmp.write_text(json.dumps(_c25_fallback) + '\\n')
    _c25_tmp.replace(_c25_path)
print('C25 complete fallback saved before either model:', len(_c25_fallback), 'tasks')
del _c25_tasks, _c25_fallback
'''

PRIMARY_BARRIER = '''# Keep the canonical NVARC invocation unchanged; restore structural output on failure.
_c25_receipt = json.loads(primary_receipt_path.read_text())
if _c25_receipt.get('status') != 'success':
    _c25_saved = Path('/kaggle/working/c25_initial_fallback.json')
    _, _c25_shape = _inspect_submission(submission_path, challenges)
    if not _c25_shape.get('valid'):
        _atomic_write_bytes(submission_path, _c25_saved.read_bytes())
    raise RuntimeError('NVARC primary did not pass its canonical completion gate; fallback saved')
'''

FINAL_CELL = '''# Run the configured ARC solver and write its final Kaggle submission.
# All NVARC cells above are identical to the 38.61 reference.
import hashlib
import sys
for _c25_name, _c25_expected in INLINE_SOURCE_SHA256.items():
    _c25_file = INLINE_ROOT / _c25_name
    if hashlib.sha256(_c25_file.read_bytes()).hexdigest() != _c25_expected:
        raise RuntimeError('inline source hash mismatch: ' + _c25_name)
sys.path.insert(0, str(INLINE_ROOT / 'scripts'))
from c25_flashnext_runtime import run as run_flashnext
STATE = run_flashnext(SETTINGS, INLINE_VALIDATION_INFO, INLINE_ROOT)
WORK = Path('/kaggle/working') / SETTINGS['run_id']
if INLINE_VALIDATION_INFO.get('enabled'):
    # The original eight checks run only after the server and clients stop.
    finish_inline_acceptance(INLINE_VALIDATION_INFO, STATE, WORK)
elif STATE.get('status') == 'error':
    print('Optional LLM phase failed; cumulative full submission retained:', STATE.get('error'))
'''


def load_frozen(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"frozen C25 reference changed: {path.name}")
    return json.loads(data)


def code(source):
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                source=source.splitlines(keepends=True))


def kernel_metadata(code_file=SLUG + ".ipynb"):
    # The old 38.61 metadata's three datasets were 27B-serving assets. NVARC
    # uses its model source and third-party Unsloth dependency kernel source.
    return dict(id="jcole75/" + SLUG, title=SLUG, code_file=code_file, language="python",
        kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
        enable_internet=False, machine_shape="NvidiaL4", docker_image=DOCKER,
        dataset_sources=[WHEELHOUSE], model_sources=[
            "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1", MODEL],
        kernel_sources=["sorokin/pip-install-unsloth-flash-patch"],
        competition_sources=["arc-prize-2026-arc-agi-2"])


def settings_source(cfg):
    """Keep serving knobs readable even with a 25-KB embedded mask."""
    first = ("llm", "llm_streams", "max_context", "batched_tokens", "kv_dtype",
             "token_stall_minutes", "direct_stream_tokens_per_second", "prune_mask_sha256")
    keys = list(first) + [key for key in cfg if key not in first and key != "prune_mask"]
    lines = ["# Edit serving values here; NVARC's frozen settings.py cell stays unchanged.\n",
             "# Rate 0 means unmeasured: retain full caps. Enter C24's per-resident-stream rate after validation.\n",
             "SETTINGS = {\n"]
    lines += [f"    {key!r}: {cfg[key]!r},\n" for key in keys]
    lines += ["    # Frozen mask JSON, embedded verbatim; replacing it requires its independent SHA256.\n",
              "    'prune_mask': (\n"]
    lines += [f"        {line!r}\n" for line in cfg["prune_mask"].splitlines(keepends=True)]
    return "".join(lines) + "    ),\n}\nMETA = SETTINGS\n"


def check_contract(notebook, api):
    ref = load_frozen(REFERENCE, REFERENCE_SHA)
    positions = []
    for index in NVARC_CELLS:
        if notebook["cells"].count(ref["cells"][index]) != 1:
            raise ValueError(f"C25 changed frozen NVARC/acceptance cell {index}")
        positions.append(notebook["cells"].index(ref["cells"][index]))
    if positions != sorted(positions):
        raise ValueError("C25 reordered frozen NVARC/acceptance cells")
    if notebook["cells"].count(code(EARLY_FALLBACK)) != 1 or api.source(notebook["cells"][2]) != EARLY_FALLBACK:
        raise ValueError("C25 early complete fallback must precede NVARC imports")
    if api.source(notebook["cells"][-1]) != FINAL_CELL:
        raise ValueError("C25 final runtime invocation changed")
    cfg = api.literal(notebook, "SETTINGS")
    validate_settings(cfg)
    _, inline = api.inline_files(notebook)
    required = {"scripts/" + name for name in MODULES} | {"scripts/direct_arm.py", "scripts/arcprize_system_prompt.txt"}
    if not required <= set(inline):
        raise ValueError("missing inline Flash-Next runtime source")
    if cfg["wheel_manifest_sha256"] != WHEEL_MANIFEST_SHA:
        raise ValueError("C24 wheelhouse identity drift")
    if cfg["llm"] != "flashnext-sglang":
        raise ValueError("wrong C25 solver")


def build(options, api):
    ref = load_frozen(REFERENCE, REFERENCE_SHA)
    tonight = load_frozen(TONIGHT, TONIGHT_SHA)
    for i in NVARC_CELLS:
        if ref["cells"][i] != tonight["cells"][i]:
            raise ValueError(f"reference NVARC cells disagree at {i}")
    nb = copy.deepcopy(tonight)
    old_settings = api.literal(nb, "SETTINGS")
    mask_path = Path(options.prune_mask) if options.prune_mask else ROOT / "configs/flashnext/prune25_arc2_capture_20261016.json"
    mask_sha = options.prune_mask_sha256 if options.prune_mask else PRUNE25_SHA
    plan = load_plan(mask_path, mask_sha)
    # Retain only knobs consumed by the unchanged NVARC handoff/direct policy.
    keep = ("hidden_max_seconds", "visible_max_seconds", "hidden_archive_reserve_seconds",
            "visible_archive_reserve_seconds", "kgmon_target_fraction", "direct_visible_max_tokens",
            "direct_visible_reasoning_effort", "direct_launch_reserve_seconds", "direct_min_useful_tokens")
    cfg = {key: old_settings[key] for key in keep}
    # Match the unchanged first-cell public acceptance clock explicitly.
    cfg["visible_max_seconds"] = 4200
    cfg.update(llm="flashnext-sglang", run_id=SLUG, served_model_name="flashnext-c25", server_port=8025,
        wheel_dataset=WHEELHOUSE, model_source=MODEL, wheel_manifest_sha256=WHEEL_MANIFEST_SHA,
        llm_streams=options.llm_streams, prune_mask=mask_path.read_text(), prune_mask_sha256=mask_sha,
        max_context=options.max_context, batched_tokens=options.sglang_batched_tokens, kv_dtype=options.kv_dtype,
        server_startup_seconds=4200, mem_fraction_static=.97, token_stall_minutes=10,
        gpu_release_timeout_seconds=60, gpu_max_used_mib_before_launch=512, poll_seconds=5,
        direct_max_tokens=102400, direct_attempts=1, direct_reasoning_effort="xhigh",
        direct_chain_tests=True, direct_second_guess=True, direct_slot_policy="direct_first",
        direct_stream_tokens_per_second=0.0)
    validate_settings(cfg)
    api.set_source(nb["cells"][7], settings_source(cfg))
    api.set_source(nb["cells"][0], """# NVARC 38.61 settings + pruned Flash-Next / stock SGLang

Build-only C25 candidate. NVARC runs first with the unchanged 38.61 cells and
time caps, then releases all four GPUs before the isolated SGLang environment.
SETTINGS controls streams, prune mask, context, prefill cap, KV dtype and token
stall watchdog. All custom source is inline; attached assets are dependencies
and weights. Stock SGLang 0.5.21 + frozen prune25 / FA2 observations,
C26 in-place expert Marlin repack and unused swizzled-scale omission;
TP4+EP4, MTP0, native host FP8 PLE, vision off, qwen3 reasoning parser.

Hidden: xhigh, ARC Prize prompt, 102400 first-turn cap, one attempt, chain-tests
and second guess. Checkpoint sampling defaults; smallest task chains first.
Slots: LLM first, NVARC top, LLM follow-up, NVARC second, distinct valid grids.
Public: unchanged four-task acceptance panel, reduced NVARC augmentations and
no-thinking direct requests; all eight runtime checks must pass within 4200 s.
Public integration is not a hidden accuracy or throughput result.

An early complete fallback precedes both models. One server restart is allowed
on death or native decode-token stall; completed answers and pending second
guesses resume from an atomic checkpoint. Global clocks include all setup.

The C26 canary determines final stream/rate settings. Long-context
GPU fit, live acceptance and speed remain unverified in this CPU-only build.
""".replace("frozen prune25", f"frozen prune{(512-plan['count'])/512*100:g}"))
    api.set_source(nb["cells"][6], "## Flash-Next / stock SGLang settings\n")
    api.set_source(nb["cells"][33], "## Sequential four-L4 inference and cumulative publication\n")
    header = api.source(nb["cells"][25]).split("\n", 1)[0]
    api.set_source(nb["cells"][25], header + "\n" + (ROOT / "scripts/direct_arm.py").read_text())
    api.set_source(nb["cells"][35], FINAL_CELL)
    original_cells = nb["cells"]
    nb["cells"] = []
    layout, added = {}, []
    for i, cell in enumerate(original_cells):
        if i == 35:
            for name in MODULES:
                added.append(len(nb["cells"]))
                nb["cells"].append(code(f"%%writefile {INLINE_PATH}/scripts/{name}\n" + (ROOT / "scripts" / name).read_text()))
        layout[str(i)] = len(nb["cells"])
        nb["cells"].append(cell)
        if i in (1, 17):
            added.append(len(nb["cells"]))
            nb["cells"].append(code(EARLY_FALLBACK if i == 1 else PRIMARY_BARRIER))
    _, inline = api.inline_files(nb)
    api._set_literal(nb, "INLINE_SOURCE_SHA256", {name: api.sha256(data) for name, data in inline.items()})
    nb["metadata"].update(c25_reference_layout=layout, c25_added_cells=added,
                          c25_reference_sha256=REFERENCE_SHA, c25_tonight_sha256=TONIGHT_SHA)
    nb["metadata"].setdefault("kaggle", {}).update(accelerator="nvidiaL4", isInternetEnabled=False,
        isGpuEnabled=True, kernelRunTimeout=43200)
    check_contract(nb, api)
    report = api.check_notebook(nb, tonight)
    report.update(base=str(TONIGHT.relative_to(ROOT)), base_sha256=TONIGHT_SHA, options=asdict(options),
        nvarc_reference=str(REFERENCE.relative_to(ROOT)), nvarc_reference_sha256=REFERENCE_SHA,
        nvarc_cells_byte_identical=list(NVARC_CELLS), kernel_metadata=kernel_metadata())
    return nb, report
