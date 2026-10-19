"""Strict capture and host-only reward accounting for native ARC RLVR."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
try:
    from .rlvr_integrity import require_tool_integrity
except ImportError:
    from rlvr_integrity import require_tool_integrity

SETUP = Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1')
MODEL = Path(os.environ.get('ARC2_RLVR_MODEL_PATH',
    '/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829'))
PYTHON = SETUP / 'venv-lego/bin/python'
SOURCE = SETUP / 'native_source'
DATA = Path(os.environ.get('ARC2_RLVR_DATASET_PATH', str(SETUP / 'dataset_holdout30_v3')))
INITIAL = SETUP / 'checkpoints/step_0/policy_adapter'
INITIAL_SHA = '5f40b85194af16becc2913b7751b0ef8d62cf6ce0eacaf7dfbf4ae946452a033'

def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()

def read_json(path: Path) -> Any:
    return json.loads(path.read_text())

def write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def parse_sse(text: str, *, require_complete: bool = True) -> dict[str, Any]:
    """Parse all entries, including multi-token chunks; never zip-truncate."""
    if not require_complete:
        text = text[:text.rfind("\n\n")+2]
    prompt, tokens, logprobs = None, [], []
    content, reasoning, finishes, usage = [], [], [], None
    done = False
    for event in text.replace('\r\n', '\n').split('\n\n'):
        payload = '\n'.join(line[5:].lstrip() for line in event.splitlines()
                            if line.startswith('data:'))
        if not payload:
            continue
        if payload.strip() == '[DONE]':
            done = True
            continue
        obj = json.loads(payload)
        if obj.get('error'):
            raise ValueError('upstream generation error')
        incoming = obj.get('prompt_token_ids')
        if incoming is not None:
            if prompt is not None and prompt != incoming:
                raise ValueError('prompt token IDs changed within one request')
            prompt = incoming
        if obj.get('usage'):
            usage = obj['usage']
        for choice in obj.get('choices', []):
            if choice.get('index', 0) != 0:
                raise ValueError('unexpected second completion')
            ids = choice.get('token_ids') or obj.get('token_ids') or []
            entries = (choice.get('logprobs') or {}).get('content') or []
            if len(ids) != len(entries):
                raise ValueError(f'token/logprob length mismatch: {len(ids)}/{len(entries)}')
            for token, entry in zip(ids, entries, strict=True):
                label = entry.get('token', '')
                if label != f'token_id:{token}':
                    raise ValueError('token identity differs from logprob entry')
                value = float(entry['logprob'])
                if type(token) is not int or token < 0 or not math.isfinite(value):
                    raise ValueError('invalid token or nonfinite logprob')
                tokens.append(token)
                logprobs.append(value)
            delta = choice.get('delta') or choice.get('message') or {}
            content.append(delta.get('content') or '')
            reasoning.append(delta.get('reasoning') or delta.get('reasoning_content') or '')
            if choice.get('finish_reason'):
                finishes.append(choice['finish_reason'])
    if not prompt or not tokens:
        raise ValueError('no captured model action or prompt identity')
    if require_complete and (not finishes or not done or not usage):
        raise ValueError('incomplete response or absent telemetry')
    if usage and (usage['completion_tokens'] != len(tokens) or usage['prompt_tokens'] != len(prompt)):
        raise ValueError('usage does not agree with exact token counts')
    tools = require_tool_integrity(text)
    return dict(prompt_token_ids=prompt, gen_token_ids=tokens,
                gen_logprobs=logprobs, content=''.join(content),
                reasoning=''.join(reasoning), finish_reason=finishes[-1] if finishes else None,
                stream_complete=bool(done and finishes and usage),
                cost_accounting='complete_server_usage' if usage else 'captured_prefix_only',
                tool_integrity=tools, parsed_tool_calls=tools['parsed_tool_calls'])

def parse_response(text: str) -> dict[str, Any]:
    if text.lstrip().startswith('{'):
        obj = json.loads(text)
        return parse_sse('data: ' + json.dumps(obj) + '\n\ndata: [DONE]\n\n')
    return parse_sse(text)

def load_capture(root: Path, *, stops: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    requests = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        metadata = read_json(folder / 'request.json')
        if metadata['method'] != 'POST':
            continue
        if metadata['path'].split('?')[0] != '/v1/chat/completions':
            raise ValueError('unexpected model endpoint')
        result = read_json(folder / 'result.json')
        body = folder / 'response.body'
        complete = result['complete'] and result['upstream_status'] == 200 and not result['error']
        matching_stops = [stop for stop in (stops or [])
                          if abs(result['finished_unix']-stop['stopped_unix']) <= 10
                          and result['started_unix'] <= stop['stopped_unix']+1]
        prefix_allowed = (not complete and bool(matching_stops)
                          and result['upstream_status'] == 200
                          and str(result['error']).startswith(('BrokenPipeError:', 'ConnectionResetError:'))
                          and not result['response_body_truncated'])
        if not complete and not prefix_allowed:
            raise ValueError(f'incomplete/failed request without a matching host stop: {folder.name}')
        if not body.exists() and prefix_allowed:
            body = folder / 'response.body.partial'
        if digest(body) != result['response_body_sha256']:
            raise ValueError('capture byte identity mismatch')
        request_path = folder / 'forwarded_request.body'
        if not request_path.exists():
            request_path = folder / 'request.body'
        request = read_json(request_path)
        if prefix_allowed:
            data = body.read_bytes()
            end = data.rfind(b'\n\n')
            if end < 0:
                # A native ARC worker may finish and freeze its solver while a
                # newly-opened streaming request is still receiving its first
                # SSE event.  The proxy then owns an exact byte prefix, but it
                # contains no complete model action that can be optimized.
                # Preserve all earlier complete requests and ignore only this
                # host-stopped, receipt-bound trailing fragment.
                if requests:
                    continue
                raise ValueError('no complete SSE event in controlled prefix')
            parsed = parse_sse(data[:end+2].decode('utf-8'), require_complete=False)
            parsed['controlled_stop_receipts'] = matching_stops
            parsed['interrupted_capture'] = True
        else:
            parsed = parse_response(body.read_text())
            parsed['interrupted_capture'] = False
        parsed.update(capture=str(folder), request_sha256=digest(request_path),
                      model=request['model'], tool_count=len(request.get('tools') or []),
                      chat_template_kwargs=request.get('chat_template_kwargs', {}))
        if __package__:
            from .rlvr_sampling import capture_sampling
        else:
            from rlvr_sampling import capture_sampling
        parsed['sampling'] = capture_sampling(request, result.get('usage_injection') or {})
        budget = (result.get('usage_injection') or {}).get('context_budget') or {}
        if budget.get('method') == 'chat_completion_render_v1':
            actual_prompt = parsed['prompt_token_ids']
            actual_sha = hashlib.sha256(json.dumps(actual_prompt, separators=(',', ':')).encode()).hexdigest()
            if (len(actual_prompt) != budget.get('prompt_tokens')
                    or actual_sha != budget.get('prompt_token_ids_sha256')
                    or budget.get('max_model_len') != 65536
                    or len(actual_prompt) + len(parsed['gen_token_ids']) > 65536):
                raise ValueError('completion renderer and actual captured prompt token IDs disagree')
        requests.append(parsed)
    if not requests:
        raise ValueError('episode has no captured model requests')
    return requests

def validate_data() -> dict[str, Any]:
    manifest = read_json(DATA / 'MANIFEST.json')
    for relative, expected in manifest['artifact_sha256'].items():
        if digest(DATA / relative) != expected:
            raise ValueError('dataset manifest mismatch: ' + relative)
    tasks = read_json(DATA / 'actor/train_challenges.json')
    heldout = set(manifest['heldout_ids'])
    development = set(manifest['splits']['development']['task_ids'])
    if len(heldout) != 30 or set(tasks) & (heldout | development):
        raise ValueError('forbidden split overlap')
    if set(tasks) != set(manifest['splits']['train']['task_ids']):
        raise ValueError('training split mismatch')
    if any(set(q) != {'input'} for t in tasks.values() for q in t['test']):
        raise ValueError('query output present in actor data')
    if set(tasks) & set(manifest.get('legacy_sanity_ids', [])):
        raise ValueError('legacy sanity tasks entered RL training')
    if manifest.get('evaluation_only_development'):
        validate_development(DATA)
    return tasks


def validate_development(data: Path = DATA):
    """Verify the frozen panel, its source and recorded RL-exposure exclusions."""
    manifest = read_json(data / 'MANIFEST.json')
    for relative, expected in manifest['artifact_sha256'].items():
        if digest(data / relative) != expected:
            raise ValueError('dataset checksum changed: ' + relative)
    split = manifest['splits']['development']
    panel = read_json(data / 'actor/development_challenges.json')
    ids = set(panel)
    if ids != set(split['task_ids']) or len(ids) != split['task_count']:
        raise ValueError('development panel incomplete')
    if ids & set(manifest['splits']['train']['task_ids']):
        raise ValueError('development overlaps RL training')
    heldout = set(manifest['heldout_ids'])
    if manifest.get('development_is_reserved_holdout'):
        if ids != heldout or len(heldout) != 30:
            raise ValueError('evaluation must use exactly the existing holdout30')
    elif ids & heldout:
        raise ValueError('development overlaps protected holdout')
    if any(set(q) != {'input'} for t in panel.values() for q in t['test']):
        raise ValueError('actor sees query labels')
    if sum(len(t['test']) for t in panel.values()) != split['query_count']:
        raise ValueError('development output count mismatch')
    if manifest.get('evaluation_only_development'):
        exposure = read_json(data / 'RL_EXPOSURE_AUDIT.json')
        if set(exposure['task_ids']) != set(manifest['exposed_rl_task_ids']):
            raise ValueError('RL exposure audit does not match manifest')
        if ids & set(exposure['task_ids']):
            raise ValueError('development has recorded RL exposure')
        if any(manifest['source_by_task'].get(k) != 'official_evaluation' for k in ids):
            raise ValueError('development must contain official evaluation tasks only')
    gold = read_json(data / 'grader/development_solutions.json')
    if set(gold) != ids or any(len(gold[k]) != len(t['test']) for k,t in panel.items()):
        raise ValueError('development label cardinality mismatch')
    return manifest, panel, gold

def valid_grid(grid: Any) -> bool:
    return (isinstance(grid, list) and 0 < len(grid) <= 30
            and all(isinstance(row, list) and 0 < len(row) <= 30 for row in grid)
            and len({len(row) for row in grid}) == 1
            and all(type(cell) is int and 0 <= cell <= 9 for row in grid for cell in row))

def exact_score(selected: list[dict], gold: list) -> float:
    if len(selected) != len(gold):
        raise ValueError('selected-query cardinality mismatch')
    hits = [any(valid_grid(row.get(key)) and row[key] == target
                for key in ('attempt_1', 'attempt_2'))
            for row, target in zip(selected, gold, strict=True)]
    return sum(hits) / len(hits)

def controlled_stage_stops(records_path: Path) -> list[dict[str, Any]]:
    """Bind permitted stream interruption to native host stage-stop receipts."""
    result = []
    records = read_json(records_path).get('records', [])
    phases = []
    for record in records:
        phases.append(record)
        second = record.get('second_answer_record')
        if second:
            if ((second.get('task_id'), second.get('test_index')) !=
                    (record.get('task_id'), record.get('test_index'))):
                raise ValueError('second-phase stop receipt has a foreign output identity')
            phases.append(second)
    for record in phases:
        for stage in record.get('stages', []):
            state = stage.get('model_result') or {}
            keys = ['timed_out', 'stopped_after_artifact', 'stopped_after_step_cap',
                    'stopped_after_unmodified_step_cap']
            reasons = [key for key in keys if state.get(key) is True]
            if not reasons or state.get('backend') != 'opencode':
                continue
            path = Path(state['event_log']).resolve()
            if not path.is_relative_to(records_path.parent.resolve()/'scratch'):
                raise ValueError('stage event path escaped its episode')
            if not path.is_file():
                raise ValueError('native stop event log missing')
            result.append(dict(stage=stage.get('name'), reasons=reasons,
                               stopped_unix=path.stat().st_mtime, event_sha256=digest(path)))
    return result
