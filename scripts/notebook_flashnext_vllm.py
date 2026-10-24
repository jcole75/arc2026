"""C26 builder extension: NVARC 38.61 cells + Flash-Next keep-384 on stock vLLM 0.30 via Son's fast-load path.

Like notebook_flashnext_sglang (C25) the frozen NVARC cells and the C25 controller are reused; the serving stack
is vLLM 0.30 with the fnx_overlay loader (flashnext_vllm/jobs/fnx_kaggle_load), fed by four attached inputs:
the public W4A16 + FP8-PLE hybrid, the keep-384 overlay (+ compile-cache pack), the offline venv tar parts
(venv notebook output) and the fast-load bundle (kaggle_fast.py, fnx_boot.py, plugin wheels). Every runtime
dependency except packages and weights is inline.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path

import notebook_flashnext_sglang as c25b
from c26_flashnext_vllm_runtime import validate_settings
import patch_direct_followup_gate

ROOT = Path(__file__).resolve().parents[1]
SLUG = "arc2026-nvarc38-flashnext-vllm-k384-v030-20261021"  # v1 (INT4 dense, Marlin): canaried 10-20, accuracy-broken stack
SLUG_V2 = "arc2026-nvarc38-fnx-k384-int8hum-v030-20261022"  # v2 (INT8 dense, bf16 KV, humming): <= 50 chars (Kaggle title cap)
SLUG_V2_MARLIN = "arc2026-nvarc38-fnx-k384-int8mar-v030-20261022"  # v2 with Marlin experts (humming OOMs on L4 TP4 at 4096 batched tokens, fnxacc-020)
SLUG_V3_FP8KV = "arc2026-nvarc38-fnx-int8mar-fp8kv-v030-20261022"  # v3: FP8 QSA main KV, 20 streams (fnxacc-028 10-22); 47 chars
TIMED_CELL = """# TEST build (builder --fnx-timed-visible-seconds): stay in Kaggle's visible mode but replace the four-task inline
# panel with the FULL public evaluation set and lift the visible caps to the hidden-run values, so the whole pipeline
# runs on evaluation-difficulty tasks for a timed window. Never submit this build.
import json as _tj, os as _to, time as _tt
from pathlib import Path as _TP
_T_SECONDS, _T_PRIMARY = {seconds}, {primary}
_src = _TP(INLINE_VALIDATION_INFO['source'])
_tasks = _tj.loads(_src.read_text())
_keys = sorted(_tasks)[:{limit}] if {limit} else sorted(_tasks)
_panel = {{k: {{'train': _tasks[k]['train'], 'test': [{{'input': r['input']}} for r in _tasks[k]['test']]}} for k in _keys}}
_TP(INLINE_VALIDATION_INFO['challenge_path']).write_text(_tj.dumps(_panel) + '\\n')
_started = float(INLINE_VALIDATION_INFO['started_unix'])
INLINE_VALIDATION_INFO.update(task_ids=_keys, primary_task_ids=_keys, deferred_task_ids=[], max_seconds=_T_SECONDS,
                              primary_seconds=_T_PRIMARY,
                              scope='TIMED TEST: full public evaluation set, hidden-run NVARC augmentation, hidden-run direct caps')
_to.environ['ARC_INLINE_PRIMARY_TASK_IDS'] = _tj.dumps(_keys)
_to.environ['ARC_INLINE_PRIMARY_STOP'] = str(_started + _T_PRIMARY)
_working = _TP('/kaggle/working')
_clock = {{'format_version': 2, 'start': _started, 'hard_stop': _started + _T_SECONDS, 'total_seconds': _T_SECONDS,
          'deadline_started_in_first_execution_cell': True, 'deadline_source': 'first-cell-public-evaluation-validation'}}
(_working / 'nvarc_opencode_clock.json').write_text(_tj.dumps(_clock) + '\\n')
(_working / 'inline_acceptance' / 'PLAN.json').write_text(_tj.dumps(INLINE_VALIDATION_INFO, indent=2) + '\\n')
print('TIMED TEST PANEL:', len(_keys), 'tasks', sum(len(v['test']) for v in _panel.values()), 'outputs; cap', _T_SECONDS, 's; NVARC primary', _T_PRIMARY, 's', flush=True)
"""


def timed_cell(options):
    return TIMED_CELL.format(seconds=int(options.fnx_timed_visible_seconds), primary=int(options.fnx_timed_nvarc_seconds),
                             limit=int(options.fnx_timed_task_limit))
BUNDLE = "jcole75/arc2fnx-load-bundle"
OVERLAY = "jcole75/arc2fnx-k384jack-overlay"
OVERLAY_DATASET = OVERLAY  # set per build (an INT8-dense overlay lives in its own dataset)
HYBRID = "mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino"  # public: W4A16 experts + FP8 PLE, 125 GB
VENV_KERNEL = "jcole75/arc2fnx-venv-vllm030"
MODULES = c25b.MODULES + ("c26_flashnext_vllm_runtime.py",)
# The visible-skip quota saver as its own cell right after the frozen first NVARC cell (which defines
# hidden_rerun(), json and Path), so the frozen cells stay byte-identical (notebook_visible_skip edits the first
# code cell in place, which the C25/C26 contract forbids).
SKIP_CELL = "import os\n" + __import__("notebook_visible_skip").HEADER.replace("{marker}", __import__("notebook_visible_skip").MARKER)
FINAL_CELL = c25b.FINAL_CELL.replace("from c25_flashnext_runtime import run as run_flashnext",
                                     "from c26_flashnext_vllm_runtime import run as run_flashnext")
assert FINAL_CELL != c25b.FINAL_CELL


ACTIVE_SLUG = SLUG


def kernel_metadata(code_file=None):
    global OVERLAY_DATASET
    code_file = code_file or ACTIVE_SLUG + ".ipynb"
    return dict(id="jcole75/" + ACTIVE_SLUG, title=ACTIVE_SLUG, code_file=code_file, language="python",
        kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
        enable_internet=False, machine_shape="NvidiaL4", docker_image=c25b.DOCKER,
        dataset_sources=[BUNDLE, OVERLAY_DATASET, HYBRID],
        model_sources=["sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"],
        kernel_sources=["sorokin/pip-install-unsloth-flash-patch", VENV_KERNEL],
        competition_sources=["arc-prize-2026-arc-agi-2"])


def settings_source(cfg):
    first = ("llm", "llm_streams", "max_context", "batched_tokens", "kv_cache_dtype", "moe_backend", "indexer_kv_dtype", "direct_max_tokens",
             "direct_followup_gate", "token_stall_minutes", "direct_stream_tokens_per_second")
    keys = list(first) + [key for key in cfg if key not in first]
    lines = ["# Edit serving values here; NVARC's frozen settings.py cell stays unchanged.\n",
             "# Rate 0 means unmeasured: retain full caps.\n", "SETTINGS = {\n"]
    lines += [f"    {key!r}: {cfg[key]!r},\n" for key in keys]
    return "".join(lines) + "}\nMETA = SETTINGS\n"


TIMED_NVARC_OVERRIDES = ("    TRAIN_AUG_PERMUTE_N = 1", "    INFERENCE_AUG_EXACT_COUNT = 2", "    RESCORE_AUG_EXACT_COUNT = 2")


def timed_settings_cell(cell):
    """Timed TEST builds: drop NVARC's public-validation fast pass from settings.py (other cells unchanged)."""
    text = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    if not (text.startswith("%%writefile settings.py") and "if PUBLIC_VALIDATION:" in text):
        return cell
    for line in TIMED_NVARC_OVERRIDES:
        if line not in text:
            raise ValueError(f"timed build: NVARC visible override {line.strip()!r} not found")
        text = text.replace(line, "    pass  # timed TEST keeps the hidden " + line.strip().split(" =")[0], 1)
    return {**cell, "source": text}


def apply_timed_nvarc(nb, api):
    """In place: timed settings.py plus the runtime hash guard that accepts it (both frozen cells change together)."""
    nb["cells"] = [timed_settings_cell(c) for c in nb["cells"]]
    runtime, _ = api.inline_files(nb)
    accepted = api.literal(nb, "expected_runtime_hashes")
    accepted["settings.py"] = list(dict.fromkeys(api._runtime_hashes(runtime["settings.py"])))
    api._set_literal(nb, "expected_runtime_hashes", accepted)
    return nb


def check_contract(notebook, api):
    ref = c25b.load_frozen(c25b.REFERENCE, c25b.REFERENCE_SHA)
    positions = []
    if api.literal(notebook, "SETTINGS").get("timed_visible_seconds"):
        ref = apply_timed_nvarc(copy.deepcopy(ref), api)
    for index in c25b.NVARC_CELLS:
        want = ref["cells"][index]
        if notebook["cells"].count(want) != 1:
            raise ValueError(f"C26 changed frozen NVARC/acceptance cell {index}")
        positions.append(notebook["cells"].index(want))
    if positions != sorted(positions):
        raise ValueError("C26 reordered frozen NVARC/acceptance cells")
    cfg = api.literal(notebook, "SETTINGS")
    validate_settings(cfg)
    fallback_at = 2
    if cfg.get("timed_visible_seconds"):
        if not api.source(notebook["cells"][2]).startswith("# TEST build (builder --fnx-timed-visible-seconds)"):
            raise ValueError("C26 timed-visible TEST build must place the panel-swap cell right after the frozen first cell")
        fallback_at = 3
    if cfg.get("visible_skip_cell"):
        if api.source(notebook["cells"][2]) != SKIP_CELL or notebook["cells"].count(c25b.code(SKIP_CELL)) != 1:
            raise ValueError("C26 visible-skip cell must directly follow the frozen first NVARC cell")
        fallback_at = 3
    if notebook["cells"].count(c25b.code(c25b.EARLY_FALLBACK)) != 1 or api.source(notebook["cells"][fallback_at]) != c25b.EARLY_FALLBACK:
        raise ValueError("C26 early complete fallback must precede NVARC imports")
    if api.source(notebook["cells"][-1]) != FINAL_CELL:
        raise ValueError("C26 final runtime invocation changed")
    _, inline = api.inline_files(notebook)
    required = {"scripts/" + name for name in MODULES} | {"scripts/direct_arm.py", "scripts/arcprize_system_prompt.txt"}
    if not required <= set(inline):
        raise ValueError("missing inline Flash-Next runtime source")
    if cfg["direct_followup_gate"] and b"--nvarc-submission" not in inline["scripts/direct_arm.py"]:
        raise ValueError("follow-up gate enabled but the inline client lacks --nvarc-submission")


def build(options, api):
    ref = c25b.load_frozen(c25b.REFERENCE, c25b.REFERENCE_SHA)
    tonight = c25b.load_frozen(c25b.TONIGHT, c25b.TONIGHT_SHA)
    for i in c25b.NVARC_CELLS:
        if ref["cells"][i] != tonight["cells"][i]:
            raise ValueError(f"reference NVARC cells disagree at {i}")
    nb = copy.deepcopy(tonight)
    old_settings = api.literal(nb, "SETTINGS")
    keep = ("hidden_max_seconds", "visible_max_seconds", "hidden_archive_reserve_seconds",
            "visible_archive_reserve_seconds", "kgmon_target_fraction", "direct_visible_max_tokens",
            "direct_visible_reasoning_effort", "direct_launch_reserve_seconds", "direct_min_useful_tokens")
    cfg = {key: old_settings[key] for key in keep}
    cfg["visible_max_seconds"] = 4200
    global OVERLAY_DATASET, ACTIVE_SLUG
    OVERLAY_DATASET = options.fnx_overlay_dataset or OVERLAY
    v2 = options.fnx_dense_bits != "INT4" or options.fnx_moe_backend != "marlin" or options.fnx_kv_cache != "int4_per_token_head"
    ACTIVE_SLUG = (SLUG_V2 if options.fnx_moe_backend == "humming" else SLUG_V2_MARLIN) if v2 else SLUG
    if options.fnx_kv_cache == "fp8_e4m3":
        ACTIVE_SLUG = SLUG_V3_FP8KV
    if options.fnx_timed_visible_seconds:
        ACTIVE_SLUG = f"arc2026-fnx-{'fp8kv' if options.fnx_kv_cache == 'fp8_e4m3' else 'bf16kv'}-evaltimed{options.fnx_timed_visible_seconds // 3600}h-20261022"
    cap = options.direct_max_tokens or 65536
    cfg.update(llm="flashnext-vllm", run_id=ACTIVE_SLUG, served_model_name="fnx", server_port=8043,
        bundle_dataset=BUNDLE, overlay_dataset=OVERLAY_DATASET, hybrid_dataset=HYBRID, venv_kernel=VENV_KERNEL,
        llm_streams=options.llm_streams, max_context=options.max_context, batched_tokens=options.sglang_batched_tokens,
        indexer_kv_dtype=options.kv_dtype, gpu_memory_utilization=0.96,
        kv_cache_dtype=options.fnx_kv_cache, moe_backend=options.fnx_moe_backend, dense_bits=options.fnx_dense_bits,
        ssm_state_dtype=options.fnx_ssm_state,
        direct_tail_pass=bool(options.tail_pass),
        direct_tail_resume=bool(getattr(options, "tail_resume", False)),
        direct_tail_branch=int(getattr(options, "tail_branch", 0) or 0),
        overlay_dataset_name=options.fnx_overlay_dataset or OVERLAY,
        server_startup_seconds=3000, token_stall_minutes=10, gpu_release_timeout_seconds=60,
        gpu_max_used_mib_before_launch=512, poll_seconds=5,
        direct_max_tokens=cap, direct_attempts=1, direct_reasoning_effort="xhigh",
        direct_chain_tests=True, direct_second_guess=True, direct_slot_policy="direct_first",
        direct_followup_gate=bool(options.followup_gate), direct_stream_tokens_per_second=0.0,
        visible_skip_cell=bool(options.visible_skip))
    if options.fnx_timed_visible_seconds:  # TEST build: full public evaluation set in visible mode, hidden-run caps
        cfg["visible_max_seconds"] = float(options.fnx_timed_visible_seconds)
        cfg["direct_visible_max_tokens"] = cap
        cfg["direct_visible_reasoning_effort"] = "xhigh"
        cfg["timed_visible_seconds"] = options.fnx_timed_visible_seconds
        cfg["timed_nvarc_seconds"] = options.fnx_timed_nvarc_seconds
    validate_settings(cfg)
    api.set_source(nb["cells"][7], settings_source(cfg))
    api.set_source(nb["cells"][0], f"""# NVARC 38.61 settings + Flash-Next keep-384 / stock vLLM 0.30 (C26)

NVARC runs first with the unchanged 38.61 cells and time caps, then releases all
four GPUs before the isolated vLLM venv (offline tar parts from the venv
notebook). Flash-Next keep-384 (Jack's prune25 mask) loads through the
fnx_overlay loader over the public W4A16 + FP8-PLE hybrid with Son's INT4
stack ({options.fnx_dense_bits} dense / QSA / HC-up, KV {options.fnx_kv_cache}, MoE {options.fnx_moe_backend},
{options.kv_dtype} indexer cache,
TP4 + EP4, host-offloaded PLE, qwen3 reasoning parser, no MTP); compile caches
come from the overlay dataset's pack (192 s to a served completion, 19-Oct).

Hidden: xhigh, ARC Prize prompt, {cap} first-turn cap, one attempt, chain-tests
and second guess{' gated by NVARC (skipped when NVARC top differs)' if options.followup_gate else ''}.
Slots: LLM first, NVARC top, LLM follow-up, NVARC second, distinct valid grids.
Public: unchanged four-task acceptance panel, reduced NVARC augmentations and
no-thinking direct requests.

An early complete fallback precedes both models. One server restart is allowed
on death or decode-token stall; completed answers and pending second guesses
resume from an atomic checkpoint. Global clocks include all setup.
""")
    api.set_source(nb["cells"][6], "## Flash-Next / stock vLLM settings\n")
    api.set_source(nb["cells"][33], "## Sequential four-L4 inference and cumulative publication\n")
    header = api.source(nb["cells"][25]).split("\n", 1)[0]
    client = (ROOT / "scripts/direct_arm.py").read_text()
    if options.followup_gate:
        client = patch_direct_followup_gate.patch(client)
    api.set_source(nb["cells"][25], header + "\n" + client)
    api.set_source(nb["cells"][35], FINAL_CELL)
    original_cells = nb["cells"]
    nb["cells"] = []
    layout, added = {}, []
    for i, cell in enumerate(original_cells):
        if i == 35:
            for name in MODULES:
                added.append(len(nb["cells"]))
                nb["cells"].append(c25b.code(f"%%writefile {c25b.INLINE_PATH}/scripts/{name}\n" + (ROOT / "scripts" / name).read_text()))
        layout[str(i)] = len(nb["cells"])
        nb["cells"].append(cell)
        if i == 1 and options.visible_skip:
            added.append(len(nb["cells"]))
            nb["cells"].append(c25b.code(SKIP_CELL))
        if i == 1 and options.fnx_timed_visible_seconds:
            added.append(len(nb["cells"]))
            nb["cells"].append(c25b.code(timed_cell(options)))
        if i in (1, 17):
            added.append(len(nb["cells"]))
            nb["cells"].append(c25b.code(c25b.EARLY_FALLBACK if i == 1 else c25b.PRIMARY_BARRIER))
    if options.fnx_timed_visible_seconds:  # timed TEST: NVARC keeps its hidden-run augmentation (10-23: the visible
        # fast pass answered 47/172 in 36 min and handed Flash-Next clock a hidden run would not give it)
        apply_timed_nvarc(nb, api)
    _, inline = api.inline_files(nb)
    api._set_literal(nb, "INLINE_SOURCE_SHA256", {name: api.sha256(data) for name, data in inline.items()})
    nb["metadata"].update(c25_reference_layout=layout, c25_added_cells=added,
                          c25_reference_sha256=c25b.REFERENCE_SHA, c25_tonight_sha256=c25b.TONIGHT_SHA)
    nb["metadata"].setdefault("kaggle", {}).update(accelerator="nvidiaL4", isInternetEnabled=False,
        isGpuEnabled=True, kernelRunTimeout=43200)
    check_contract(nb, api)
    report = api.check_notebook(nb, tonight)
    report.update(base=str(c25b.TONIGHT.relative_to(ROOT)), base_sha256=c25b.TONIGHT_SHA, options=asdict(options),
        nvarc_reference=str(c25b.REFERENCE.relative_to(ROOT)), nvarc_reference_sha256=c25b.REFERENCE_SHA,
        nvarc_cells_byte_identical=list(c25b.NVARC_CELLS), kernel_metadata=kernel_metadata())
    return nb, report
