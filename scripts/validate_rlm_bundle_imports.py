#!/usr/bin/env python3
"""Validate frozen RLM bundle imports without executing a generation stage.

The validator deliberately inspects only Python syntax, import names, the
support module's exported top-level names, and an optional plan's feature
flags.  It never imports an evaluator, starts a model, reads task payloads,
or edits the bundle.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


def _top_level_exports(tree: ast.Module) -> set[str]:
    exports: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exports.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    exports.add(target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                exports.add(alias.asname or alias.name.split('.')[0])
    return exports


def _ancestor_map(tree: ast.AST) -> dict[int, tuple[ast.AST, ...]]:
    parents: dict[int, tuple[ast.AST, ...]] = {}

    def visit(node: ast.AST, ancestors: tuple[ast.AST, ...]) -> None:
        parents[id(node)] = ancestors
        for child in ast.iter_child_nodes(node):
            visit(child, ancestors + (node,))

    visit(tree, ())
    return parents


def _names_in(node: ast.AST) -> set[str]:
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def _plan_flags(bundle: Path) -> dict[str, Any]:
    path = bundle / 'PLAN.json'
    if not path.is_file():
        return {'path': None, 'sha256': None, 'rlm_state_ledger': False, 'plan_present': False}
    raw = path.read_bytes()
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
            'plan_present': True, 'plan_error': f'{type(exc).__name__}: {exc}',
        }
    value = plan.get('rlm_state_ledger', False) if isinstance(plan, dict) else False
    return {
        'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
        'plan_present': True, 'rlm_state_ledger': value is True,
        'rlm_state_ledger_raw_type': type(value).__name__,
    }


def validate_bundle(bundle: Path) -> dict[str, Any]:
    bundle = Path(bundle).resolve()
    scripts = bundle / 'scripts'
    support = scripts / 'arc_rlm_support.py'
    result: dict[str, Any] = {
        'bundle': str(bundle),
        'plan': _plan_flags(bundle),
        'support_path': str(support),
        'support_sha256': None,
        'support_exports': [],
        'python_files': 0,
        'syntax_errors': [],
        'arc_rlm_support_imports': [],
        'missing_support_exports': [],
        'valid': False,
    }
    if not scripts.is_dir() or not support.is_file():
        result['syntax_errors'] = [{'path': str(support), 'error': 'missing scripts/arc_rlm_support.py'}]
        return result

    support_raw = support.read_bytes()
    result['support_sha256'] = hashlib.sha256(support_raw).hexdigest()
    try:
        support_tree = ast.parse(support_raw.decode('utf-8'), filename=str(support))
    except (SyntaxError, UnicodeDecodeError) as exc:
        result['syntax_errors'] = [{'path': str(support), 'error': f'{type(exc).__name__}: {exc}'}]
        return result
    exports = _top_level_exports(support_tree)
    result['support_exports'] = sorted(exports)
    plan_ledger_enabled = result['plan'].get('rlm_state_ledger') is True

    for path in sorted(scripts.rglob('*.py')):
        result['python_files'] += 1
        try:
            tree = ast.parse(path.read_bytes().decode('utf-8'), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as exc:
            result['syntax_errors'].append({
                'path': str(path.relative_to(bundle)),
                'error': f'{type(exc).__name__}: {exc}',
            })
            continue
        ancestors = _ancestor_map(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module != 'arc_rlm_support':
                continue
            guarded_by_state_ledger = any(
                isinstance(parent, ast.If) and 'rlm_state_ledger' in _names_in(parent.test)
                for parent in ancestors.get(id(node), ())
            )
            for alias in node.names:
                if alias.name == '*':
                    result['arc_rlm_support_imports'].append({
                        'path': str(path.relative_to(bundle)), 'line': node.lineno,
                        'name': '*', 'resolved': None,
                        'guarded_by_state_ledger': guarded_by_state_ledger,
                    })
                    continue
                resolved = alias.name in exports
                item = {
                    'path': str(path.relative_to(bundle)), 'line': node.lineno,
                    'name': alias.name, 'resolved': resolved,
                    'guarded_by_state_ledger': guarded_by_state_ledger,
                    'suppressed_by_ledger_off_plan': (
                        not resolved and guarded_by_state_ledger and not plan_ledger_enabled
                    ),
                }
                result['arc_rlm_support_imports'].append(item)
                if not resolved and not item['suppressed_by_ledger_off_plan']:
                    result['missing_support_exports'].append(item)

    # A missing state prompt is fatal only when it is imported unconditionally;
    # the report preserves the plan flag so a repair can defer that import for
    # ledger-off plans without silently enabling the feature.
    result['state_prompt_dependency'] = {
        'missing': any(x['name'] == 'RLM_STATE_PROMPT' for x in result['missing_support_exports']),
        'plan_ledger_enabled': plan_ledger_enabled,
        'recommended_repair': (
            'defer RLM_STATE_PROMPT import into the rlm_state_ledger branch, '
            'or add the matching support constant when that flag is enabled'
        ),
    }
    result['valid'] = not result['syntax_errors'] and not result['missing_support_exports']
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, action='append', required=True,
                        help='Bundle root; may be provided more than once.')
    parser.add_argument('--output', type=Path,
                        help='Optional JSON receipt path; parent must already exist.')
    args = parser.parse_args(argv)
    results = [validate_bundle(path) for path in args.bundle]
    receipt = {
        'schema': 'rlm-bundle-import-smoke-v1',
        'bundles': results,
        'valid': all(item['valid'] for item in results),
    }
    if args.output:
        args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return 0 if receipt['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
