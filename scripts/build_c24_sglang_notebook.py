#!/usr/bin/env python3
"""Deterministically embed all C24 code/mask in an offline notebook. No push."""
import argparse
import hashlib
import json
from pathlib import Path

from c24_sglang_prune import PRUNE25_SHA, load_plan

ROOT = Path(__file__).resolve().parents[1]
SLUG = "arc2026-flashnext-sglang-l4-canary-20261016"
MTP_SLUG = "arc2026-flashnext-sglang-mtp-l4-canary-20261017"
MTP_DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
WHEELHOUSE = "jcole75/c24-sglang-0-5-21-cu130-py312-sm89"
VISIBLE_SHA = "232264c58f825ee77327dcfc9f4e5cb2f83b8d997eb69032be1bf2205bbe1a83"


def build(mask_path=None, mask_sha256=None, *, mtp_steps=0, output_dir=None, bundle_dir=None, topk=10):
    if mtp_steps not in (0, 3, 6):
        raise ValueError("only MTP0 and the authorized MTP3 canary are supported")
    slug = MTP_SLUG if mtp_steps else SLUG
    names = ["c24_sglang_canary.py", "c24_sglang_prune.py", "c23c_flashnext_budget.py"]
    if mtp_steps:
        names.append("c27_sglang_mtp.py")
    sources = {name: (ROOT / "scripts" / name).read_text() for name in names}
    if mask_path is None:
        mask_path = ROOT / "configs/flashnext/prune25_arc2_capture_20261016.json"
        mask_sha256 = PRUNE25_SHA
    elif not mask_sha256:
        raise ValueError("a replacement mask requires an independent explicit SHA256")
    plan = load_plan(mask_path, mask_sha256)
    mask = Path(mask_path).read_text()
    hashes = {name: hashlib.sha256(src.encode()).hexdigest() for name, src in sources.items()}
    wh_manifest = Path("/media/jcole75/8T/arc2026-data/c24-sglang-0-5-21-cu130-py312-sm89/c24-wheelhouse-manifest.json")
    wh_sha = (hashlib.sha256(wh_manifest.read_bytes()).hexdigest() if wh_manifest.exists()
              and json.loads(wh_manifest.read_text()).get("status") == "cpu-validated-device-unverified"
              else "PENDING_FA2_BUILD")
    first = '''# Start the complete 130-minute clock before setup. No external code dataset.
import hashlib, json, os, pathlib, subprocess, sys, time
STARTED = time.time()
WORK = pathlib.Path('/kaggle/working/c24')
WORK.mkdir(parents=True, exist_ok=False)
CODE = WORK / 'code'
CODE.mkdir()
os.environ.update(C24_WORK=str(WORK), TZ='America/Chicago')
time.tzset()
# Placeholder is valid even if the offline dependencies or load fail.
input_root = next((p for p in (pathlib.Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2'),
                            pathlib.Path('/kaggle/input/arc-prize-2026-arc-agi-2'))
                   if (p / 'arc-agi_test_challenges.json').is_file()),
                  pathlib.Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2'))
train_file = input_root / 'arc-agi_training_challenges.json'
test_file = input_root / 'arc-agi_test_challenges.json'
if not train_file.is_file() or not test_file.is_file():
    raise RuntimeError('attach ARC-AGI-2 competition visible placeholder files')
visible = json.loads(test_file.read_text())
submission = {task_id: [{'attempt_1': [[0]], 'attempt_2': [[0]]} for _ in task['test']]
              for task_id, task in visible.items()}
pathlib.Path('/kaggle/working/submission.json').write_text(json.dumps(submission))
assert all(len(submission[k]) == len(v['test']) for k, v in visible.items())
# This serving canary is restricted to the visible training-task placeholders.
# Fail on a hidden rerun rather than silently treating it as training traffic.
training_ids = set(json.loads(train_file.read_text()))
if not set(visible).issubset(training_ids):
    raise RuntimeError('C24 requires visible placeholder task IDs from the training set')
del visible, submission, training_ids
os.environ['C24_TRAINING_CHALLENGES'] = str(train_file)
os.environ['C24_VISIBLE_CHALLENGES'] = str(test_file)
'''
    first += "os.environ['C24_VISIBLE_SHA256'] = " + repr(VISIBLE_SHA) + "\n"
    first += "if hashlib.sha256(test_file.read_bytes()).hexdigest() != os.environ['C24_VISIBLE_SHA256']:\n"
    first += "    raise RuntimeError('C24 is frozen to the public visible placeholder challenge file')\n"
    first += "(WORK / 'visible-input-receipt.json').write_text(json.dumps(dict(sha256=os.environ['C24_VISIBLE_SHA256'], bytes=test_file.stat().st_size, task_ids_verified_training=True)))\n"
    first += "SOURCES = " + repr(sources) + "\n"
    first += "MASK_TEXT = " + repr(mask) + "\n"
    first += "PRUNE_MASK_SHA256 = " + repr(mask_sha256) + "\n"
    first += "TOPK = " + repr(int(topk)) + "\n"
    first += "EMBEDDED_SHA256 = " + repr(hashes) + "\n"
    first += "os.environ['C24_WHEELHOUSE_SHA256'] = " + repr(wh_sha) + "\n"
    first += '''import hashlib
for name, source in SOURCES.items():
    assert hashlib.sha256(source.encode()).hexdigest() == EMBEDDED_SHA256[name]
    (CODE / name).write_text(source)
mask_file = WORK / 'prune-mask.json'
mask_file.write_text(MASK_TEXT)
# A replacement mask requires --mask and --mask-sha256 together.
# Do not invent a mask, edit the original checkpoint, or silently change precision.
assert hashlib.sha256(MASK_TEXT.encode()).hexdigest() == PRUNE_MASK_SHA256
os.environ.update(C24_PRUNE_MASK=str(mask_file),
                  C24_PRUNE_SHA256=PRUNE_MASK_SHA256, C24_TOPK=str(TOPK))
runtime = str(CODE / 'c24_sglang_canary.py')
watchdog_log = (WORK / 'watchdog.log').open('w')
watchdog = subprocess.Popen([sys.executable, runtime, '--watchdog', str(STARTED + 8995)],
                           stdout=watchdog_log, stderr=subprocess.STDOUT, start_new_session=True)
telemetry_log = (WORK / 'telemetry.log').open('w')
telemetry = subprocess.Popen([sys.executable, runtime, '--telemetry', str(STARTED + 8995)],
                            stdout=telemetry_log, stderr=subprocess.STDOUT, start_new_session=True)
print('C24 clock started; placeholder submission saved. Hard cap 130 min including install/load.')
'''
    run = '''# Owner executes this cell on Kaggle; building this notebook starts no GPU job.
import importlib.util
spec = importlib.util.spec_from_file_location('c24_controller', CODE / 'c24_sglang_canary.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
try:
    with (WORK / 'controller.log').open('w') as log:
        proc = controller.register(subprocess.Popen(
            [sys.executable, runtime, '--started', str(STARTED)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        status = proc.wait(timeout=max(1, STARTED + 8995 - time.time()))
    print((WORK / 'controller.log').read_text()[-6000:])
    for name in ('summary.json', 'failure.json', 'teardown.json', 'timeout.json', 'runtime.log', 'install.log'):
        p = WORK / name
        if p.exists():
            print(name, p.read_text()[-12000:])
    if status:
        raise RuntimeError('Canary failed closed; inspect c24/ artifacts. Placeholder submission is already saved.')
finally:
    if 'proc' in globals() and proc.poll() is None:
        controller.stop_group(proc.pid, controller.identity(proc.pid))
    controller.cleanup_owned()
    (WORK / 'DONE').write_text('notebook controller finished\\n')
'''
    def md(text):
        return dict(cell_type="markdown", metadata={}, source=text.splitlines(keepends=True))
    def code(text):
        compile(text, "c24-notebook-cell.py", "exec")
        return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=text.splitlines(keepends=True))
    note = """# C24 · Flash-Next / stock SGLang / four L4s

**Build only. No device result is claimed.** Offline Python3.12 + CUDA13.0;
stock SGLang 0.5.21; ABI-matched FA2; TP4+EP4; MTP0; host FP8 PLE;
vision omitted; unit-scale FP8 e4m3 QSA KV; frozen MASK_DESCRIPTION.
C26 reuses expert storage for Marlin repacking and omits unused swizzled scales.

Attach the prepared C24 wheelhouse and the public keithtyser RadixArk model.
The runtime verifies hashes and rejects incompatible Python, GPU or FA2 dispatch.
The wheelhouse is CPU-validated; the notebook itself performs device checks.
All runtime/pruning/budget code and the complete mask are inline below.

The 130-minute clock includes installation and loading (70-minute setup cap).
The two arms offer 4/8 streams for 20 minutes each. Prompts use the visible
test placeholders, verified against training IDs, cycling them when needed and
padded with their worked training examples to 59k tokens;
they are serving traffic, not accuracy results. Generation ignores EOS to keep
traffic active, with a 32768-token cap per request; completed requests recycle.
This forced-length policy is recorded and must not be treated as a dev score.

Artifacts in `/kaggle/working/c24`: install/load logs and time; exact launch;
four-rank pruning, FA2 and actual FP8/BF16-buffer receipts; 15-second GPU/host
samples; native running/queued, retraction, KV/state metrics; per-stream token
traces; aggregate and five-minute rates; cancellation/teardown receipts.
`/kaggle/working/submission.json` is a placeholder, saved before installation.

**Promotion requires deep per-resident-stream rate × budgeted resident streams
≥ approximately 300 generated tok/s AND independently verified pruned dev40
accuracy.** Unpruned reference: 23/40, 21/40; prune25 dev40: 22/40 (external).
Offered streams, a short-context peak, and a projection alone are insufficient.
"""
    tag = {448: "12.5", 384: "25", 320: "37.5", 256: "50"}[plan["count"]]
    note = note.replace("MASK_DESCRIPTION", f"prune{tag} ({plan['count']} experts)")
    if mtp_steps:
        from c27_sglang_mtp import DRAFTER, CONFIG_SHA, INDEX_SHA, memory_budget
        first = first.replace("WORK = pathlib.Path('/kaggle/working/c24')",
                              "WORK = pathlib.Path('/kaggle/working/c27')", 1)
        first = first.replace("130-minute", "150-minute").replace("Hard cap 130 min", "Hard cap 150 min")
        run = run.replace("'--started', str(STARTED)]", "'--started', str(STARTED), '--mtp-steps', %r]" % str(mtp_steps))
        run = run.replace("inspect c24/ artifacts", "inspect c27/ artifacts")
        note = f"""# C27 · Flash-Next / stock SGLang MTP3 / four L4s

**Prepared for owner execution; no MTP device result claimed.** Inherits all
C24 Kaggle fixes, stock SGLang 0.5.21, TP4+EP4, host FP8 PLE, FP8 QSA K/V,
BF16 recurrent state, FA2 on SM89 and C26 in-place NVFP4 Marlin repacking.
Only the target is pruned: prune{tag}, {plan['count']} experts/layer.

One unpruned public albucino INT4-g32/BF16 MTP layer runs with NEXTN (EAGLE),
three steps, topk1, four verify tokens, TP4+EP4, full-context FP8 draft KV.
No FR-Spec token map. A config-only view adapts compressed-tensors expert
matching; the stock draft implementation gains only a post-sharing observer.
Attach the C24 wheelhouse, keithtyser RadixArk target, public drafter and ARC-2
competition listed in the companion metadata. Use the pinned CUDA13 image.

The **150-minute total clock** starts before install/load; setup has a
100-minute cap. Arms offer **4 then 6 streams, 20 minutes each**. Frozen
visible training-task placeholder prompts start at 59k tokens; requests ignore
EOS, cap generation at 32768 and recycle. Prefill remains eager; supported
decode/speculative graph phases use stock settings. This is serving traffic,
with a placeholder submission saved before install, not an accuracy run.

Admission and an explicit page64 token-pool cap include target + draft weights,
full-context draft KV, per-slot state, verify snapshots/padding and runtime
reserves at mem-fraction 0.90. The runtime requires **>=1.5 GB free per L4 after
pool/graphs**, and checks again before each arm. Offered streams may queue;
actual resident streams and the observed pool are recorded separately.

Artifacts in `/kaggle/working/c27`: original C24 install/backend/rank receipts,
draft config/sharing receipts, budget, memory guard, launch/server info and logs,
15-second metrics and GPU/host samples, per-stream completion + native
speculative counters, count-weighted acceptance length/rate, and aggregate,
per-stream and five-minute throughput. Cancellation/teardown remains bounded.

Require sustained deep-context throughput around **300 generated tok/s** plus
independent pruned accuracy qualification for promotion. C24's steady windows
were about 131 tok/s (4 resident) and 163 tok/s (6 resident); MTP efficacy and
accuracy remain unmeasured. Do not submit this placeholder speed canary.
"""
    metadata = dict(id="jcole75/" + slug,
        title=slug if mtp_steps else "C24 Flash-Next SGLang L4 canary 20261016",
        code_file=slug + ".ipynb", language="python", kernel_type="notebook", is_private=True,
        enable_gpu=True, enable_tpu=False, enable_internet=False, machine_shape="NvidiaL4",
        dataset_sources=[WHEELHOUSE], model_sources=[
            "keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"],
        competition_sources=["arc-prize-2026-arc-agi-2"], kernel_sources=[])
    if mtp_steps:
        metadata["model_sources"].append(DRAFTER)
        metadata["docker_image"] = MTP_DOCKER_IMAGE
    nb = dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python", version="3.12"),
            kaggle=dict(accelerator="nvidiaL4", isInternetEnabled=False, isGpuEnabled=True,
                        language="python", sourceType="notebook", dataSources=[],
                        kernelRunTimeout=9000), c24_embedded_sha256=hashes,
            c24_mask_sha256=mask_sha256, c24_visible_input_sha256=VISIBLE_SHA),
        cells=[md(note), code(first), code(run)])
    if mtp_steps:
        nb["metadata"]["c27_mtp"] = dict(steps=mtp_steps, topk=1, draft_tokens=mtp_steps + 1, tp=4, ep=4,
            drafter=DRAFTER, draft_config_sha256=CONFIG_SHA, draft_index_sha256=INDEX_SHA,
            draft_pruned=False, token_map=None, offered=[4, 6], phase_seconds=1200,
            budget=memory_budget(plan["count"]))
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"{'c27' if mtp_steps else 'c24'}-{i:02d}"
    output = Path(output_dir) if output_dir is not None else ROOT / "notebooks"
    output.mkdir(parents=True, exist_ok=True)
    path = output / (slug + ".ipynb")
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    path.with_suffix(".kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if bundle_dir is not None:
        bundle = Path(bundle_dir)
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / path.name).write_bytes(path.read_bytes())
        (bundle / "kernel-metadata.json").write_bytes(path.with_suffix(".kernel-metadata.json").read_bytes())
    result = dict(notebook=str(path), bytes=path.stat().st_size, embedded=hashes,
                  bundle=str(bundle_dir) if bundle_dir is not None else None)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mask", type=Path)
    p.add_argument("--mask-sha256")
    p.add_argument("--topk", type=int, default=10, help="experts routed per token (speed-ceiling tests)")
    p.add_argument("--mtp-steps", type=int, choices=(0, 3, 6), default=0,
                   help="0 preserves C24; 3 builds the separately authorized C27 canary")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--bundle-dir", type=Path, help="prepare notebook + kernel-metadata.json locally; never push")
    a = p.parse_args()
    if a.mask is None and a.mask_sha256:
        p.error("--mask-sha256 requires --mask")
    build(a.mask, a.mask_sha256, mtp_steps=a.mtp_steps, output_dir=a.output_dir, bundle_dir=a.bundle_dir, topk=a.topk)
