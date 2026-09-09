"""Independently audit a completed DRM eval12 Kaggle output download."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re

from drm_submission_coverage import summarize_coverage


ROOT = Path(__file__).resolve().parents[1]
BASELINE_COHORT_BALANCE = 'lpt_support_and_query_cost'
EXPECTED_AIRV_AUGMENTATIONS = 128
EXPECTED_TTT_BATCH_SIZE = 12
EXPECTED_EVAL_BATCH_SIZE = 32
_LOG_NONFINITE_RE = re.compile(
    r'(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?))(?![A-Za-z0-9_])',
    re.IGNORECASE,
)


def _nonfinite_kind(value) -> str | None:
    """Return a stable kind for a non-finite JSON number, if any."""
    if isinstance(value, Decimal):
        if value.is_finite():
            return None
        if value.is_nan():
            return 'nan'
        return 'negative_infinity' if value.is_signed() else 'positive_infinity'
    if isinstance(value, float):
        if math.isfinite(value):
            return None
        if math.isnan(value):
            return 'nan'
        return 'negative_infinity' if value < 0 else 'positive_infinity'
    return None


def _json_path(parts: tuple[object, ...]) -> str:
    rendered = ''
    for part in parts:
        if isinstance(part, int):
            rendered += f'[{part}]'
        else:
            rendered += f'.{part}'
    return rendered


def _walk_json(value, parts: tuple[object, ...] = ()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk_json(child, (*parts, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_json(child, (*parts, index))
    else:
        kind = _nonfinite_kind(value)
        if kind is not None:
            yield parts, kind


def _rescan_download_nonfinite(download: Path, report: dict) -> dict:
    """Recheck raw downloaded JSON/logs without trusting wrapper diagnostics."""
    allowed, unexpected = [], []
    json_count = log_count = 0
    for path in sorted(download.rglob('*.json')):
        json_count += 1
        try:
            document = json.loads(
                path.read_text(),
                parse_float=Decimal,
                parse_constant=Decimal,
            )
        except (OSError, ValueError) as exc:
            raise ValueError(f'Recheck could not parse JSON: {path}: {exc}') from exc
        is_candidate_document = (
            path.name == 'candidate_diagnostics.json'
            and document.get('candidate_ranking') == 'votes'
            and report.get('support_aux') == 'none'
        ) if isinstance(document, dict) else False
        for parts, kind in _walk_json(document):
            location = f'{path}{_json_path(parts)}'
            is_allowed = (
                is_candidate_document
                and kind == 'negative_infinity'
                and len(parts) == 5
                and parts[0] == 'queries'
                and isinstance(parts[1], int)
                and parts[2] == 'ranked_candidates'
                and isinstance(parts[3], int)
                and parts[4] == 'structure_score'
            )
            if is_allowed:
                allowed.append(location)
            else:
                unexpected.append({'path': location, 'kind': kind})

    log_nonfinite = []
    for path in sorted(download.rglob('*.log')):
        log_count += 1
        try:
            lines = path.read_text(errors='replace').splitlines()
        except OSError as exc:
            raise ValueError(f'Recheck could not read log: {path}: {exc}') from exc
        for line_number, line in enumerate(lines, start=1):
            for match in _LOG_NONFINITE_RE.finditer(line):
                log_nonfinite.append({
                    'path': str(path),
                    'line': line_number,
                    'token': match.group(0),
                })

    result = {
        'json_files_scanned': json_count,
        'log_files_scanned': log_count,
        'allowed_negative_infinity_count': len(allowed),
        'unexpected_json_nonfinite': unexpected,
        'log_nonfinite_lines': log_nonfinite,
        'passed': not unexpected and not log_nonfinite,
    }
    if not result['passed']:
        raise ValueError(
            'Independent nonfinite recheck failed: '
            f'{len(unexpected)} unexpected JSON values, '
            f'{len(log_nonfinite)} log lines'
        )
    return result


def _narrow_verification_recheck(download: Path, verification: dict, report: dict) -> dict:
    """Accept only the known wrapper false-positive failure combination."""
    expected_failures = ['nonfinite values were logged', 'eval12 score was unavailable']
    if verification.get('generation_returncode') != 0:
        raise ValueError('Narrow verification recheck requires generation_returncode=0')
    cohort_audit = verification.get('cohort_audit')
    if not isinstance(cohort_audit, dict) or cohort_audit.get('passed') is not True:
        raise ValueError('Narrow verification recheck requires a passing cohort audit')
    if verification.get('visible_diagnostic') is not True:
        raise ValueError('Narrow verification recheck requires visible_diagnostic=true')
    if verification.get('failures') != expected_failures:
        raise ValueError('Narrow verification recheck received unexpected wrapper failures')
    nonfinite_audit = verification.get('nonfinite_audit')
    if not isinstance(nonfinite_audit, dict) or nonfinite_audit.get('log_nonfinite_lines') != []:
        raise ValueError('Narrow verification recheck requires no logged nonfinite lines')
    rescan = _rescan_download_nonfinite(download, report)
    return {
        'accepted_wrapper_failures': expected_failures,
        'generation_returncode': 0,
        'cohort_audit_passed': True,
        'visible_diagnostic': True,
        'raw_verification_preserved': True,
        'rescan': rescan,
        'passed': True,
    }


def audit(download: Path, manifest: Path, *, variant: str = 'fixed',  # noqa: PLR0912, PLR0915
          recheck_verification: bool = False,
          expect_compile: bool | None = None) -> dict:
    variant = variant.strip().lower()
    if variant not in {'baseline', 'fixed'}:
        raise ValueError("variant must be 'baseline' or 'fixed'")
    fixed = variant == 'fixed'

    def read(relative):
        return json.loads((download / relative).read_text())

    def local(path):
        return download / Path(path).relative_to('/kaggle/working')

    report = read('drm-output/run_report.json')
    verification = read('verification.json')
    original_wrapper_failed = (
        verification.get('passed') is not True
        or verification.get('visible_diagnostic') is not True
    )
    narrow_recheck = None
    if original_wrapper_failed:
        if not recheck_verification:
            raise ValueError('Notebook did not pass its visible evaluation audit')
        narrow_recheck = _narrow_verification_recheck(download, verification, report)
    elif recheck_verification:
        raise ValueError('Narrow verification recheck is only for a failed wrapper audit')
    if report['status'] != 'complete' or report['competition_rerun'] is not True:
        raise ValueError('Incomplete generation or wrong generation branch')
    if fixed:
        if (report['cohort_balance'] != 'input_order'
                or report['ttt_deterministic_cuda'] is not True
                or report.get('ttt_deterministic_sdpa_backend') != 'flash'):
            raise ValueError('Selected deterministic/input-order recipe was not used')
    elif report['cohort_balance'] != BASELINE_COHORT_BALANCE:
        raise ValueError('Selected baseline cost-balanced recipe was not used')
    elif (report.get('ttt_deterministic_cuda') not in (None, False)
          or report.get('ttt_deterministic_sdpa_backend') not in (None, False)):
        raise ValueError('Baseline report unexpectedly enables deterministic TTT')
    if report.get('airv_augmentations_per_test_item') != EXPECTED_AIRV_AUGMENTATIONS:
        raise ValueError('Unexpected AIRV augmentation count')
    challenges = json.loads(local(report['challenge_path']).read_text())
    source = json.loads((ROOT / 'data/arc-agi-2_evaluation_challenges.json').read_text())
    expected_ids = sorted(source)[:12]
    if challenges != {task: source[task] for task in expected_ids}:
        raise ValueError('Downloaded challenge subset differs from frozen eval12 selection')
    submission = read('submission.json')
    if set(submission) != set(expected_ids) or len(report['cohorts']) != 4:
        raise ValueError('Wrong number of evaluation tasks or groups')
    coverage = summarize_coverage(challenges, submission, report)
    if not coverage['full_drm_coverage'] or coverage['both_empty'] or coverage['missing_second']:
        raise ValueError('Incomplete prediction coverage')

    hashes = json.loads(manifest.read_text())['runtime_sha256']
    if not fixed and len(hashes) != 64:
        raise ValueError('Baseline runtime manifest must contain exactly 64 files')
    if 'kaggle_drm_runner.py' not in hashes or 'finetune_checkpoint.py' not in hashes:
        raise ValueError('Runtime manifest lacks required executable sources')
    runtime = download / 'drm-runtime/DenoisingRecursionModels'
    for relative, digest in hashes.items():
        actual = hashlib.sha256((runtime / relative).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f'Downloaded runtime hash mismatch: {relative}')

    seen, groups = [], []
    compile_states = {}
    for label, details in sorted(report['cohorts'].items()):
        task_ids = details['task_ids']
        if details['status'] != 'complete' or len(task_ids) != 3:
            raise ValueError(f'Incomplete group: {label}')
        if (details.get('ttt_batch_size') != EXPECTED_TTT_BATCH_SIZE
                or details.get('eval_batch_size') != EXPECTED_EVAL_BATCH_SIZE):
            raise ValueError(f'Unexpected training/inference batch size: {label}')
        seen.extend(task_ids)
        checkpoint = local(details['adapted_checkpoint'])
        adaptation = json.loads((checkpoint.parent / 'finetune_report.json').read_text())
        state = json.loads((checkpoint.parent / 'latest_checkpoint.json').read_text())
        run_spec_path = checkpoint.parent.parent / 'run_spec.json'
        if run_spec_path.exists():
            run_spec = json.loads(run_spec_path.read_text())
            run_adaptation = run_spec.get('adaptation')
            compile_value = (
                run_adaptation.get('compile')
                if isinstance(run_adaptation, dict) else None
            )
            if not isinstance(compile_value, bool):
                compile_value = None
        else:
            compile_value = None
        compile_states[label] = compile_value
        if expect_compile is not None and compile_value != expect_compile:
            expected_text = 'true' if expect_compile else 'false'
            actual_text = 'missing' if compile_value is None else str(compile_value).lower()
            raise ValueError(
                f'Unexpected compile policy: {label} has {actual_text}, '
                f'expected {expected_text}'
            )
        if adaptation['adaptation']['optimizer_steps'] != 1750 or checkpoint.name != 'step_1750':
            raise ValueError(f'Wrong optimizer update count: {label}')
        if not state['is_final'] or not state['ema'] or state['step'] != 1750:
            raise ValueError(f'Wrong final EMA metadata: {label}')
        deterministic = adaptation.get('deterministic_cuda')
        if fixed:
            if (not isinstance(deterministic, dict)
                    or deterministic.get('enabled') is not True
                    or deterministic.get('sdpa_backend') != 'flash'):
                raise ValueError(f'Wrong CUDA training policy: {label}')
        elif deterministic not in (None, False):
            raise ValueError(f'Baseline cohort unexpectedly enables deterministic TTT: {label}')
        cleanup = details.get('storage_cleanup')
        if fixed and (not isinstance(cleanup, dict)
                      or cleanup.get('status') != 'cleaned'
                      or cleanup.get('removed_bytes', 0) <= 0
                      or checkpoint.exists()):
            raise ValueError(f'Completed group storage was not reclaimed: {label}')
        if details.get('submission_repair', {}).get('fallback_attempt_count', 0):
            raise ValueError(f'Fallback attempts in completed group: {label}')
        cohort_root = download / 'drm-output/cohorts' / label
        losses = []
        for log in cohort_root.rglob('*.log'):
            losses.extend(float(value) for value in re.findall(
                r'\blm_loss=([^\s]+)', log.read_text(errors='replace')))
        if not losses or not all(math.isfinite(value) for value in losses) or not any(value > 0 for value in losses):
            raise ValueError(f'No healthy training-loss evidence: {label}')
        group_submission = json.loads((checkpoint.parent.parent / 'submission.json').read_text())
        if set(group_submission) != set(task_ids):
            raise ValueError(f'Group prediction coverage mismatch: {label}')
        for task in task_ids:
            if submission[task] != group_submission[task]:
                raise ValueError(f'Merged predictions differ from group output: {task}')
            if len(submission[task]) != len(challenges[task]['test']):
                raise ValueError(f'Missing query prediction: {task}')
        groups.append({'group': label, 'task_ids': task_ids, 'optimizer_steps': 1750,
                       'logged_loss_samples': len(losses),
                       'compile': compile_value,
                       'reclaimed_bytes': cleanup.get('removed_bytes', 0)
                       if isinstance(cleanup, dict) else 0})
    if len(seen) != len(set(seen)) or set(seen) != set(expected_ids):
        raise ValueError('Invalid cohort partition')

    # Label access occurs only after all generation and artifact gates above.
    solutions = json.loads((ROOT / 'data/arc-agi-2_evaluation_solutions.json').read_text())
    points, query_hits, query_count, exact_tasks = 0.0, 0, 0, 0
    for task in expected_ids:
        hits = [any(row[key] == gold for key in ('attempt_1', 'attempt_2'))
                for row, gold in zip(submission[task], solutions[task], strict=True)]
        query_hits += sum(hits)
        query_count += len(hits)
        points += sum(hits) / len(hits)
        exact_tasks += all(hits)
    result = {'status': 'PASS', 'variant': variant, 'task_count': 12, 'query_count': query_count,
            'top2_official_points': points, 'top2_official_percent': 100 * points / 12,
            'top2_query_hits': query_hits, 'fully_solved_tasks': exact_tasks,
            'runtime_files_verified': len(hashes), 'groups': groups,
            'interpretation': 'Independent visible eval12 audit; not a hidden leaderboard score'}
    result['original_wrapper_failed'] = original_wrapper_failed
    result['narrow_recheck'] = narrow_recheck
    result['compile'] = {'expected': expect_compile, 'groups': compile_states}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--variant', choices=('fixed', 'baseline'), default='fixed')
    parser.add_argument('--recheck-verification', action='store_true',
                        help='Independently recheck the known wrapper false-positive failure')
    compile_group = parser.add_mutually_exclusive_group()
    compile_group.add_argument('--expect-compile', dest='expect_compile',
                               action='store_true', help='Require persisted compile=true')
    compile_group.add_argument('--expect-no-compile', dest='expect_compile',
                               action='store_false', help='Require persisted compile=false')
    parser.set_defaults(expect_compile=None)
    args = parser.parse_args()
    result = audit(args.download, args.manifest, variant=args.variant,
                   recheck_verification=args.recheck_verification,
                   expect_compile=args.expect_compile)
    (args.download / 'independent_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
