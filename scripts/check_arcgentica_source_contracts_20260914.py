#!/usr/bin/env python3
"""Record source-level contracts raised by the source-first Pro review."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path('/media/jcole75/8T/arc2026-runs/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v3_prepared/bundle')
OUT = ROOT / 'docs/experiments/arcgentica_qwen38_source_contract_check_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function(tree: ast.AST, name: str) -> ast.AsyncFunctionDef:
    matches = [node for node in ast.walk(tree)
               if isinstance(node, ast.AsyncFunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError(f'expected one async {name}, found {len(matches)}')
    return matches[0]


def main() -> None:
    solve = BUNDLE / 'arcgentica/solve.py'
    agent = BUNDLE / 'arcgentica/arc_agent/agent.py'
    pilot = BUNDLE / 'run_pilot.py'
    remote = BUNDLE / 'run_remote.sh'
    dispatch = ROOT / 'scripts/dispatch_arcgentica_qwen38_pilot_20260914.py'
    observer = ROOT / 'scripts/observe_arcgentica_qwen38_pilot_20260914.py'

    solve_text = solve.read_text()
    attempt = function(ast.parse(solve_text), '_attempt')
    outer_try = next(node for node in attempt.body if isinstance(node, ast.Try))
    returns_in_finally = [node.lineno for statement in outer_try.finalbody
                          for node in ast.walk(statement) if isinstance(node, ast.Return)]

    agent_text = agent.read_text()
    pilot_text = pilot.read_text()
    remote_text = remote.read_text()
    dispatch_text = dispatch.read_text()
    observer_text = observer.read_text()
    release_write = remote_text.index("'resource_release_unix'")
    archive_copy = remote_text.index('cp -a "$out/." "$archive/"')
    result = {
        'schema': 'arcgentica-qwen38-source-contract-check-v1',
        'status': 'source_contracts_checked_before_frozen_pilot',
        'frozen_bundle_manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'source_sha256': {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha(path)
                          for path in (solve, agent, pilot, remote, dispatch, observer)},
        'checks': {
            'attempt_returns_from_finally': bool(returns_in_finally),
            'attempt_return_lines_in_finally': returns_in_finally,
            'root_is_reserved_in_agent_list_before_spawn': 'self.agents.append(None)' in agent_text,
            'two_total_agents_leave_at_most_one_child': '--max-num-agents 2' in remote_text,
            'pilot_exports_one_attempt': 'num_attempts=1' in pilot_text,
            'pilot_nonempty_output_heuristic_present': 'result.output not in {"", "[]"}' in pilot_text,
            'external_3600_second_timeout_present': 'timeout --foreground --signal=TERM --kill-after=30s 3600s' in dispatch_text,
            'bundle_release_timestamp_precedes_archive_copy': release_write < archive_copy,
            'bundle_cleanup_is_exit_trap_after_status_write': 'trap cleanup EXIT' in remote_text and release_write < remote_text.index('trap cleanup EXIT') if release_write < remote_text.index('trap cleanup EXIT') else False,
            'local_observer_uses_canonical_grid_contract': 'def valid_arc_grid' in observer_text and 'valid_arc_grid(output)' in observer_text,
            'fresh_serialized_transform_subprocess_used': 'asyncio.create_subprocess_exec' in solve_text and '_build_transform_script(code)' in solve_text,
            'attempt_json_write_is_nonatomic': 'with open(f"{path}/attempt_{id}.json", "w")' in solve_text,
        },
        'query_labels_loaded': False,
        'model_calls': 0,
        'decision': ('Preserve the already-frozen six-task pilot. Treat its outer timeout and host observer as '
                     'authoritative. Repair cancellation, lifecycle receipts, canonical validation, and atomic '
                     'prediction persistence before any larger Arcgentica run.'),
    }
    # The trap is installed before the timestamp but executes only on shell exit.
    result['checks']['bundle_cleanup_runs_after_release_timestamp'] = (
        'trap cleanup EXIT' in remote_text and release_write < archive_copy
    )
    result['checks'].pop('bundle_cleanup_is_exit_trap_after_status_write')
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
