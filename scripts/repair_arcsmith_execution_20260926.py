#!/usr/bin/env python3
"""Patch the frozen inline ARCsmith runtime without importing newer experiments."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

from repair_arcsmith_nvarc_runtime_20260925 import function, put, replace_assignment, replace_function, source


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'notebooks/arc2026-nvarc-arcsmith-fast-public-delivery-candidate-20260926.ipynb'
DEFAULT_OUTPUT = ROOT / 'notebooks/arc2026-nvarc-arcsmith-execution-clock-repair-20260926.ipynb'

STATX_SETUP = '''def install_proot_statx_compat(bundle):
    """Compile audited inline C; preload it only inside the PRoot guest."""
    source_path = Path(bundle) / "scripts/proot_statx_fallback.c"
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if source_sha256 != INLINE_SOURCE_SHA256["scripts/proot_statx_fallback.c"]:
        raise RuntimeError("PRoot statx compatibility source hash mismatch")
    output = Path(STATE["runtime"]["binaries"]["proot"]).parent / "libproot-statx-fallback.so"
    budget = min(30.0, remaining() - 5.0)
    if budget <= 0:
        raise TimeoutError("no time remaining to prepare PRoot statx compatibility")
    command = ["gcc", "-shared", "-fPIC", "-O2", "-o", str(output), str(source_path), "-ldl"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=budget, check=False)
    receipt = {"command": command, "returncode": completed.returncode,
               "stdout": completed.stdout, "stderr": completed.stderr,
               "source_sha256": source_sha256}
    if completed.returncode == 0:
        output.chmod(0o555)
        receipt["library_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        receipt["library_path"] = str(output)
    write_json("PROOT_STATX_COMPAT.json", receipt)
    if completed.returncode != 0:
        raise RuntimeError("PRoot statx compatibility build failed: " + completed.stderr[-2000:])
    os.environ["ARC_PROOT_STATX_SHIM"] = str(output)
    STATE["proot_statx_compat"] = receipt


'''

PROOT_STATX_SHIM_GUEST = "/opt/libproot-statx-fallback.so"


def patch_proot_statx_shim(text: str) -> str:
    """Apply the minimal PRoot statx repair to one frozen runner source.

    The notebook embeds a historical runner whose PRoot implementation is
    otherwise retained byte-for-byte.  This callable changes only the three
    PRoot construction functions: it validates an exact shared object, binds
    it at a fixed guest path, and sets ``LD_PRELOAD`` *inside* the guest.  The
    caller can compile ``scripts/proot_statx_fallback.c`` and set
    ``ARC_PROOT_STATX_SHIM`` before the native probe; omitted arguments then
    inherit that validated path.  Reapplying the callback is idempotent.
    """
    if not isinstance(text, str):
        raise TypeError("runner source must be text")
    if "PROOT_STATX_SHIM_GUEST =" in text:
        compile(text, "frozen-opencode-arc-runner.py", "exec")
        return text
    anchor = 'PROOT_TRUSTED_PYTHON_GUEST_BIN = "/opt/arc-python/bin/python3"\n'
    if text.count(anchor) != 1:
        raise ValueError("frozen runner lacks the trusted PRoot Python anchor")
    text = text.replace(anchor, anchor + (
        "# PRoot 5.1.0 may return ENOENT from statx on bind-mounted paths.\n"
        "# Bun/OpenCode native tools use this audited guest-only fallback.\n"
        f"PROOT_STATX_SHIM_GUEST = {PROOT_STATX_SHIM_GUEST!r}\n"
    ), 1)
    helper = '''def _resolve_proot_statx_shim(path: str | Path | None) -> Path | None:
    """Resolve the exact guest-only statx fallback shared object."""
    if path is None:
        path = os.environ.get("ARC_PROOT_STATX_SHIM") or None
    if path is None:
        return None
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"PRoot statx shim must be one exact regular file: {resolved}")
    if not os.access(resolved, os.R_OK):
        raise PermissionError(f"PRoot statx shim is not readable: {resolved}")
    return resolved
'''
    target = function(text, "_ensure_proot_guest_target")
    text = text.replace(target, target + "\n\n" + helper.rstrip("\n"), 1)

    builder = function(text, "build_proot_sandbox_command")
    sig = "    extra_binds: tuple[tuple[Path, str], ...] = (),\n"
    if builder.count(sig) != 1:
        raise ValueError("frozen PRoot builder extra-bind anchor changed")
    builder = builder.replace(sig, sig + "    proot_statx_shim: str | Path | None = None,\n", 1)
    policy = (
        "    if network_policy != PROOT_NETWORK_POLICY:\n"
        "        raise ValueError(f\"unsupported PRoot network policy: {network_policy!r}\")\n"
    )
    if builder.count(policy) != 1:
        raise ValueError("frozen PRoot builder policy anchor changed")
    builder = builder.replace(policy, policy + "    statx_shim = _resolve_proot_statx_shim(proot_statx_shim)\n", 1)
    proc = "        binds.append((Path(\"/proc\"), \"/proc\"))\n"
    if builder.count(proc) != 1:
        raise ValueError("frozen PRoot builder proc-bind anchor changed")
    builder = builder.replace(
        proc, proc + "    if statx_shim is not None:\n"
        "        binds.append((statx_shim, PROOT_STATX_SHIM_GUEST))\n", 1,
    )
    result = "    result = [*launcher_prefix, str(resolved_proot), \"-v\", \"-1\", \"-r\", str(root)]\n"
    if builder.count(result) != 1:
        raise ValueError("frozen PRoot builder result anchor changed")
    builder = builder.replace(
        result,
        "    if statx_shim is not None:\n"
        "        existing_preload = supplied_env.get(\"LD_PRELOAD\", \"\")\n"
        "        supplied_env[\"LD_PRELOAD\"] = PROOT_STATX_SHIM_GUEST + (\n"
        "            f\":{existing_preload}\" if existing_preload else \"\"\n"
        "        )\n" + result,
        1,
    )
    text = replace_function(text, "build_proot_sandbox_command", builder)

    probe = function(text, "build_proot_python_runtime_probe_command")
    sig = "    proot_exposes_host_proc: bool = False,\n"
    if probe.count(sig) != 1:
        raise ValueError("frozen PRoot probe signature anchor changed")
    probe = probe.replace(sig, sig + "    proot_statx_shim: str | Path | None = None,\n", 1)
    call = "        trusted_python_prefix=prefix,\n"
    if probe.count(call) != 1:
        raise ValueError("frozen PRoot probe call anchor changed")
    probe = probe.replace(call, call + "        proot_statx_shim=proot_statx_shim,\n", 1)
    text = replace_function(text, "build_proot_python_runtime_probe_command", probe)

    agent = function(text, "run_opencode_agent")
    sig = "    proot_lib_dir: str | Path | None = None,\n"
    if agent.count(sig) != 1:
        raise ValueError("frozen OpenCode agent PRoot signature anchor changed")
    agent = agent.replace(sig, sig + "    proot_statx_shim: str | Path | None = None,\n", 1)
    call = "                    trusted_python_prefix=proot_python_prefix,\n"
    if agent.count(call) != 1:
        raise ValueError("frozen OpenCode agent PRoot call anchor changed")
    agent = agent.replace(call, call + "                    proot_statx_shim=proot_statx_shim,\n", 1)
    metadata = "            \"proot_native_tools_verified\": bool(\n"
    if agent.count(metadata) == 1 and '"proot_statx_shim":' not in agent:
        end = "            ),\n"
        start = agent.index(metadata)
        close = agent.index(end, start) + len(end)
        agent = agent[:close] + (
            "            \"proot_statx_shim\": (\n"
            "                str(_resolve_proot_statx_shim(proot_statx_shim))\n"
            "                if sandbox and sandbox_network_mode == \"proot\"\n"
            "                and _resolve_proot_statx_shim(proot_statx_shim) is not None\n"
            "                else None\n"
            "            ),\n"
        ) + agent[close:]
    text = replace_function(text, "run_opencode_agent", agent)
    compile(text, "frozen-opencode-arc-runner.py", "exec")
    return text


def continuous_public_command(text):
    old = '''    # CPU-verified public-only code-delivery canary; hidden command is unchanged.
    if isinstance(globals().get("INLINE_VALIDATION_INFO"), dict) and globals()["INLINE_VALIDATION_INFO"].get("enabled"):
        cmd.remove("--no-task-timeout")
        index = cmd.index("--no-write-rescue-timeout")
        cmd[index + 1] = "0"
        cmd += ["--stage-timeout", "480", "--code-delivery-reserve-seconds", "150"]
'''
    new = '''    # Allow continuous reasoning within the shared public execution clock.
    # No artificial source-write step cutoff or analysis/delivery restart.
    if isinstance(globals().get("INLINE_VALIDATION_INFO"), dict) and globals()["INLINE_VALIDATION_INFO"].get("enabled"):
        cmd.remove("--no-task-timeout")
        cmd.remove("--solver-tool-first")
        for flag in ("--max-unmodified-solver-steps", "--no-write-rescue-timeout"):
            cmd[cmd.index(flag) + 1] = "0"
        cmd += ["--stage-timeout", "4200", "--code-delivery-reserve-seconds", "0"]
'''
    if text.count(old) != 1:
        raise ValueError('Unexpected frozen runner command; reconcile before patching')
    return text.replace(old, new)


def shared_clock_validation(text):
    old = 'int(clock.get("total_seconds", -1)) != (2400 if CFG.PUBLIC_VALIDATION else 12 * 3600)'
    anchor = '    if (\n        not isinstance(clock, dict)\n'
    if text.count(old) != 1 or text.count(anchor) != 1:
        raise ValueError('Unexpected frozen shared-clock validation cell')
    expected = '''    expected_clock_seconds = (
        12 * 3600 if CFG.is_rerun() else int(INLINE_VALIDATION_INFO["max_seconds"])
    )
'''
    return text.replace(anchor, expected + anchor, 1).replace(
        old, 'int(clock.get("total_seconds", -1)) != expected_clock_seconds', 1,
    )


def build(notebook, runtime_patches=None):  # noqa: PLR0912
    result = copy.deepcopy(notebook)
    patches = runtime_patches or {}
    applied = set()
    settings_cells = 0
    clock_validation_cells = 0
    for cell in result['cells']:
        text = source(cell)
        if text.startswith('%%writefile ') and '/bundle/' in text.splitlines()[0]:
            header, body = text.split('\n', 1)
            name = header.split('/bundle/', 1)[1]
            if name in patches:
                body = patches[name](body)
                compile(body, name, 'exec')
                text = header + '\n' + body
                applied.add(name)
        elif 'def runner_command(' in text and not text.startswith('%%writefile '):
            text = continuous_public_command(text)
            text = text.replace(
                '"mode": "hidden_test",',
                '"mode": "hidden_test" if HIDDEN_RERUN else "public_evaluation_validation",',
                1,
            )
            if 'src/modules/opencode_arc_runner.py' in patches:
                anchor = 'def proot_cpu_probe(bundle):\n'
                assert text.count(anchor) == 1
                text = text.replace(anchor, STATX_SETUP + anchor, 1)
                anchor = '    _activate_solver_package(bundle)\n'
                # The runner also activates the solver immediately before the
                # main execution path.  Only the first occurrence is inside
                # ``proot_cpu_probe``; installing the shim there ensures the
                # native-tools probe and later PRoot stages share one receipt.
                assert text.count(anchor) >= 1
                text = text.replace(anchor, '    install_proot_statx_compat(bundle)\n' + anchor, 1)
        elif 'SETTINGS = ' in text and not text.startswith('%%writefile '):
            tree = ast.parse(text)
            settings = next(ast.literal_eval(n.value) for n in tree.body
                            if isinstance(n, ast.Assign) and any(
                                isinstance(t, ast.Name) and t.id == 'SETTINGS'
                                for t in n.targets))
            # MAX_SECONDS, the watchdog and publication all read this value.
            # The acceptance receipt alone does not set the runtime deadline.
            settings['visible_max_seconds'] = 4200
            text = replace_assignment(text, 'SETTINGS', settings)
            settings_cells += 1
        elif 'def prepare_inline_acceptance(' in text:
            old = "'max_seconds': 2400, 'primary_seconds': 1200,"
            assert text.count(old) == 1
            text = text.replace(old, "'max_seconds': 4200, 'primary_seconds': 1200,")
            text = text.replace(
                "'nvarc_augmentations':",
                "'arcsmith_policy': 'continuous reasoning; no forced delivery or unchanged-source step cap',\n"
                "            'nvarc_augmentations':",
            )
        elif 'shared deadline receipt was not started by the first execution cell' in text:
            text = shared_clock_validation(text)
            clock_validation_cells += 1
            # The receipt must identify the patched runtime, not the historical
            # six-file snapshot inherited from the source notebook.
            matches = [value for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Dict)
                       for key, value in zip(node.keys, node.values, strict=True)
                       if isinstance(key, ast.Constant) and key.value == 'fallback_source_sha256']
            if len(matches) != 1:
                raise ValueError('Frozen primary clock provenance changed')
            old_hashes = ast.get_source_segment(text, matches[0])
            text = text.replace(old_hashes, 'dict(INLINE_SOURCE_SHA256)', 1)
        put(cell, text)
        cell.pop('id', None)
    if applied != set(patches):
        raise ValueError(f'Runtime patches not applied: {set(patches) - applied}')
    if 'src/modules/opencode_arc_runner.py' in patches:
        prefix = '/kaggle/working/nvarc_opencode_l4_readable_20260922/bundle/'
        cell = {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': []}
        put(cell, '%%writefile ' + prefix + 'scripts/proot_statx_fallback.c\n'
            + (ROOT / 'scripts/proot_statx_fallback.c').read_text())
        runtime_index = next(i for i, c in enumerate(result['cells'])
                             if 'def proot_cpu_probe(bundle):' in source(c)
                             and not source(c).startswith('%%writefile '))
        result['cells'].insert(runtime_index, cell)
    if settings_cells != 1:
        raise ValueError(f'Expected one runtime SETTINGS cell, found {settings_cells}')
    if clock_validation_cells != 1:
        raise ValueError(f'Expected one shared-clock validation cell, found {clock_validation_cells}')
    manifest = {}
    for cell in result['cells']:
        text = source(cell)
        if text.startswith('%%writefile ') and '/bundle/' in text.splitlines()[0]:
            header, body = text.split('\n', 1)
            manifest[header.split('/bundle/', 1)[1]] = hashlib.sha256(body.encode()).hexdigest()
    # Preserve empty package entries that the verifier materializes separately.
    gate = next(c for c in result['cells'] if 'INLINE_SOURCE_SHA256 = ' in source(c))
    tree = ast.parse(source(gate))
    original = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'INLINE_SOURCE_SHA256' for t in n.targets))
    for name, digest in original.items():
        if name not in manifest:
            if digest != hashlib.sha256(b'').hexdigest():
                raise ValueError(f'Cannot silently omit inline source: {name}')
            manifest[name] = digest
    put(gate, replace_assignment(source(gate), 'INLINE_SOURCE_SHA256', manifest))
    result.setdefault('metadata', {}).setdefault('arc2026_readable_source', {})[
        'inline_source_files'
    ] = manifest
    put(result['cells'][0], '''# NVARC + ARCsmith: execution repair validation

Public integration run on the same four evaluation tasks (five outputs).
NVARC keeps the reduced public 8 training examples / 2 inference views /
2 rescoring views. Hidden competition settings remain 32/16/8.

ARCsmith reasons in one continuous session, stops on a training-verified
solver, and shares the remaining public clock. There is no eight-minute task
cutoff, forced delivery handoff, next-tool write requirement, or six-step
unchanged-source cutoff in this public test. The full public pipeline has a
70-minute clock. Launch validation with the repository wrapper's
`--provider-timeout-seconds 4500` to set a 75-minute provider cap
(at most 5 GPU-hours); notebook metadata alone does not set that cap.
Generation stops by minute 66, leaving two minutes for publication and two
for the existing archive reserve within the 70-minute pipeline clock.
Saved NVARC predictions remain protected; labels are used only by the final
host-side scorer. Runtime repair details are recorded in notebook metadata.

This is a diagnostic validation, not an official score or a demonstrated fix.
''')
    result.setdefault('metadata', {})['arcsmith_execution_repair'] = {
        'public_pipeline_seconds': 4200, 'provider_cap_seconds': 4500,
        'provider_cap_requires_launch_argument': True,
        'public_policy': 'continuous reasoning within remaining global budget',
        'patched_runtime_files': sorted(applied),
        'gpu_validated': False,
    }
    runtime_metadata = result['metadata'].setdefault('arcsmith_runtime_repair', {})
    runtime_metadata['status'] = 'Local continuous-execution clock repair; pending Kaggle GPU validation'
    runtime_metadata['public_code_delivery_candidate'] = {
        'task_seconds': 4200,
        'delivery_reserve_seconds': 0,
        'no_write_rescue_seconds': 0,
        'archive_reserve_seconds': 120,
        'publication_reserve_seconds': 120,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    notebook = build(json.loads(args.source.read_text()), execution_patches())
    args.output.write_text(json.dumps(notebook, indent=1) + '\n')
    print(args.output)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())


def execution_patches():
    def delivery_cap(text):
        fixed = function((ROOT / 'scripts/eval_opencode_precommit_reconcile_arc2.py').read_text(),
                         '_run_reserved_delivery_stage')
        assert 'max_unmodified_solver_steps_override=0' in fixed
        return replace_function(text, '_run_reserved_delivery_stage', fixed)

    def repl_lifecycle(text):
        # This is the exact frozen v10 REPL, not a newer research branch.
        expected = '65de5720734feb7bd922afde0fde09dba270f9d199f73433be262bfbeb622dc4'
        if hashlib.sha256(text.encode()).hexdigest() != expected:
            raise ValueError('Frozen REPL differs from audited v10 baseline')
        repaired = (ROOT / 'scripts/arc_training_repl.py').read_text()
        compile(repaired, 'arc_training_repl.py', 'exec')
        return repaired

    def repl_task_cleanup(text):
        class WrapCalls(ast.NodeTransformer):
            count = 0

            def visit_Call(self, node):
                node = self.generic_visit(node)
                target = node.func
                matched = isinstance(target, ast.Name) and target.id == 'evaluator'
                matched |= (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                            and target.value.id == 'protocol' and target.attr in (
                                'evaluate_adaptive_two_pass_task', 'evaluate_code_only_task'))
                if matched:
                    node.args.insert(0, target)
                    node.func = ast.Name(id='_evaluate_with_repl_cleanup', ctx=ast.Load())
                    self.count += 1
                return node

        for name, expected_calls in (('_evaluate_job', 3), ('_evaluate_progressive_view', 1)):
            tree = ast.parse(function(text, name))
            wrapper = WrapCalls()
            tree = wrapper.visit(tree)
            if wrapper.count != expected_calls:
                raise ValueError(f'Unexpected frozen evaluator calls in {name}: {wrapper.count}')
            text = replace_function(text, name, ast.unparse(ast.fix_missing_locations(tree)))
        helper = function((ROOT / 'scripts/run_nvarc_opencode_fallback.py').read_text(),
                          '_evaluate_with_repl_cleanup')
        return replace_function(text, '_evaluate_job', helper + '\n\n' + function(text, '_evaluate_job'))

    return {
        'scripts/eval_opencode_precommit_reconcile_arc2.py': delivery_cap,
        # Keep the historical runner and graft only the exact PRoot statx fix.
        'src/modules/opencode_arc_runner.py': patch_proot_statx_shim,
        'scripts/arc_training_repl.py': repl_lifecycle,
        'scripts/run_nvarc_opencode_fallback.py': repl_task_cleanup,
    }


if __name__ == '__main__':
    main()
