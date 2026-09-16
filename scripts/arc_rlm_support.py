#!/usr/bin/env python3
"""Bounded depth-one RLM helpers for the training-only ARC REPL.

The model endpoint is the existing isolated loopback relay. Helper completions
share the root task deadline, and their full prompts, responses and usage are
journaled. Query inputs and labels are never loaded by this module.
"""
import fcntl
import json
import math
import time
from pathlib import Path
from urllib import request
from urllib.parse import urlparse

CONFIG_NAME = 'rlm_config.json'
JOURNAL_NAME = 'rlm_calls.jsonl'
STATE_NAME = '.rlm-call-count'
MAX_CALLS = 2
MAX_INPUT_CHARS = 24000
DEFAULT_HELPER_MAX_TOKENS = 8192
# The default remains the historical 8192-token helper request.  The larger
# ceiling is an explicit experiment knob; it is not enabled by old configs.
MAX_HELPER_TOKENS = 32768
# Compatibility alias used by older analysis/tests for the default cap.
MAX_TOKENS = DEFAULT_HELPER_MAX_TOKENS
DEFAULT_HELPER_WALL_SECONDS = 90.0
# Kept as a compatibility alias for old analysis code and receipts.  New
# runs should use the explicit helper_wall_seconds setting below.
CALL_SECONDS = DEFAULT_HELPER_WALL_SECONDS
# This is deliberately independent of the helper wall budget.  It is the
# existing relay-side safety ceiling for one HTTP connect/read.  A finite
# helper wall budget remains the effective cap because each request/read uses
# the smaller of this ceiling and the remaining wall budget.  A helper with
# both wall and task deadlines disabled is therefore transport-bounded rather
# than literally infinite.
TRANSPORT_IDLE_SECONDS = 1800.0

RLM_PROMPT = """The training examples are external context in a persistent Python REPL.
`train` is a list of dictionaries with integer grids at pair["input"] and
pair["output"]. Inspect the data programmatically; print selected examples,
objects, or summaries when useful. Variables and imports persist between cells.
For temporary analysis files, create `./.tmp` inside the current workspace and
use relative paths so the REPL and file tools can access the same files.

Run a cell with:
python3 arc_training_repl.py <<'PY'
for i, pair in enumerate(train):
    print(i, len(pair["input"]), len(pair["input"][0]),
          len(pair["output"]), len(pair["output"][0]))
PY

You can call `llm_query(question, context="", max_tokens=None)` from a cell to ask a helper model
about selected training examples or derived summaries. `context` can be a string,
list or dictionary; only that context and your question reach the helper.
You may omit the context argument when the question already contains the selected context.
Set `max_tokens` to a positive integer no larger than the configured helper cap
when a shorter answer is sufficient; omitting it uses that cap.
Its response is a dictionary with content, reasoning, error and finish_reason.
Use helper calls when useful for the transformation; they have no tools and their
suggestions are fallible. Up to two calls are available per task, each with the
configured helper output cap (8192 generated tokens by default) and a configurable
helper wall deadline (90 seconds by default), within your existing task deadline.
An experiment may set the helper
wall deadline to null for no helper-specific wall cap; the task deadline, token
limit, and transport safety ceiling still apply. Calls are sequential and do not
increase per-task simultaneous model requests.

RLM workspace cells use the configured helper-cell allowance, including cells
that do not call `llm_query`: this is 100 seconds with the default 90-second
helper wall setting, and scales with a finite setting. With a null helper wall
and no task deadline, RLM cells have no fixed cell alarm. The helper transport
still has its 1800-second per-connect/read safety ceiling, and the outer task
or stage deadline can still end the run. Non-RLM workspaces retain the
historical 10-second cell limit. Every cell returns up to 24000 characters.
Keep query inputs out of REPL cells and helper calls. Save the final general
transform(grid) in solver.py and verify it with the unchanged tests.py.
"""

RLM_STATE_PROMPT = """A compact inventory of the live REPL state is available with
`python3 arc_training_repl.py --state`. Use it when resuming after a summary or
when unsure which variables still exist. It reports variable names/types, the
training-data schema, solver.py hash, and last cell status without printing the
stored arrays. REPL_STATE.json retains the last observed inventory; --state
refreshes it from the live server. A changed session ID means the REPL restarted
and previous variables are gone. This inventory does not verify the solver;
use the unchanged tests.py to check the current code against training pairs.
"""


def external_context_readme():
    return '# ARC task workspace\n\n' + RLM_PROMPT + '\n'


def _helper_wall_seconds(config):
    """Return a finite positive helper wall budget, or None for uncapped.

    The default is applied here as well as by the CLI so older hand-built
    ``rlm_config.json`` files retain their 90-second behavior.
    """
    raw = config.get('helper_wall_seconds', DEFAULT_HELPER_WALL_SECONDS)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError('Helper wall deadline must be a positive number or null')
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError('Helper wall deadline must be a positive number or null') from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Helper wall deadline must be a positive number or null')
    return value


def _helper_max_tokens(config):
    """Return the configured helper output cap, preserving the old default.

    This is deliberately a separate setting from the REPL cell allowance and
    from ``helper_thinking_budget``.  Missing values in older fixtures retain
    the historical 8192-token request; larger values must be explicitly
    selected and stay within the serving admission ceiling.
    """
    raw = config.get('helper_max_tokens', DEFAULT_HELPER_MAX_TOKENS)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            f'Helper max tokens must be an integer from 1 through {MAX_HELPER_TOKENS}'
        )
    if not 0 < raw <= MAX_HELPER_TOKENS:
        raise ValueError(
            f'Helper max tokens must be an integer from 1 through {MAX_HELPER_TOKENS}'
        )
    return raw


def _timeout_kind(exc, deadline):
    """Classify a timeout as the absolute helper wall cap or an idle read cap."""
    if 'wall deadline' in str(exc).lower():
        return 'wall_deadline'
    if deadline is not None and time.time() >= deadline:
        return 'wall_deadline'
    return 'transport_idle'


def make_helper(workspace):
    workspace = Path(workspace)
    config = json.loads((workspace / CONFIG_NAME).read_text())
    task_deadline = float(config['deadline_unix']) if config['deadline_unix'] is not None else float('inf')
    parsed = urlparse(config['base_url'])
    if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('RLM helpers require the isolated local model endpoint')
    helper_model_id = config.get('helper_model_id')
    if helper_model_id is None:
        helper_model_id = config['model_id']
    elif not isinstance(helper_model_id, str) or not helper_model_id.strip():
        raise ValueError('Helper model ID must be a nonempty string')
    else:
        helper_model_id = helper_model_id.strip()
    helper_max_tokens = _helper_max_tokens(config)
    thinking_budget = config.get('helper_thinking_budget')
    if thinking_budget is not None:
        if (isinstance(thinking_budget, bool)
                or not isinstance(thinking_budget, int)
                or not 0 < thinking_budget < helper_max_tokens):
            raise ValueError('Helper thinking budget must leave room for a final answer')
    reasoning_effort = config.get('helper_reasoning_effort')
    if reasoning_effort not in {None, 'low', 'medium', 'xhigh'}:
        raise ValueError('Unsupported helper reasoning effort')
    helper_wall_seconds = _helper_wall_seconds(config)
    endpoint = config['base_url'].rstrip('/') + '/v1/arc-rlm/chat/completions'

    def query_impl(question, context, requested_max_tokens):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must be a nonempty string')
        if requested_max_tokens is None:
            output_cap = helper_max_tokens
        elif (isinstance(requested_max_tokens, bool)
              or not isinstance(requested_max_tokens, int)
              or not 0 < requested_max_tokens <= helper_max_tokens):
            raise ValueError(f'max_tokens must be an integer from 1 to {helper_max_tokens}')
        else:
            output_cap = requested_max_tokens
        if thinking_budget is not None and thinking_budget >= output_cap:
            raise ValueError('max_tokens must leave room for a final answer after helper thinking')
        context_text = context if isinstance(context, str) else json.dumps(context)
        prompt = question + '\n\nSelected training context:\n' + context_text
        if len(prompt) > MAX_INPUT_CHARS:
            raise ValueError('Select a smaller context: helper input exceeds 24000 characters')
        remaining = task_deadline - time.time()
        if remaining <= 5:
            raise TimeoutError('Original task deadline reached')
        # The REPL serves cells sequentially. Persist counts across stage restarts.
        count_path = workspace / STATE_NAME
        count = int(count_path.read_text()) if count_path.exists() else 0
        if count >= MAX_CALLS:
            raise RuntimeError('Two helper calls already used for this task')
        count_path.write_text(str(count + 1))
        started = time.time()
        deadline = None
        if helper_wall_seconds is not None:
            deadline = started + helper_wall_seconds
        if math.isfinite(task_deadline):
            task_deadline_cap = task_deadline - 2
            deadline = (
                task_deadline_cap
                if deadline is None
                else min(deadline, task_deadline_cap)
            )
        # Keep wall-clock timestamps for correlation with task journals, but
        # measure intervals with monotonic time so clock adjustments cannot
        # manufacture negative or inflated delivery latencies.
        request_started_unix = time.time()
        request_started_monotonic = time.monotonic()
        request_seed = int(config.get('seed', 20260909)) + count + 1
        payload = {
            'model': helper_model_id,
            'messages': [
                {'role': 'system', 'content': 'Help infer a general ARC transformation from the supplied training context. Explain useful hypotheses or code; identify uncertainty. You have no tools or query examples.'},
                {'role': 'user', 'content': prompt},
            ],
            'stream': True, 'stream_options': {'include_usage': True},
            'max_tokens': output_cap, 'temperature': 0.6,
            'seed': request_seed,
            'chat_template_kwargs': {'enable_thinking': True},
        }
        # Opt-in policy fields: absent values preserve frozen legacy behavior.
        # A total output cap alone can be exhausted entirely by reasoning.
        if thinking_budget is not None:
            payload['thinking_token_budget'] = thinking_budget
        if reasoning_effort is not None:
            payload['chat_template_kwargs']['reasoning_effort'] = reasoning_effort
        event = {'name': f'rlm_helper_{count + 1}', 'depth': 1, 'prompt': prompt,
                 'model_id': helper_model_id,
                 'started_unix': started, 'content': '', 'reasoning': '',
                 'usage': {}, 'usage_incomplete': True, 'finish_reason': None,
                 'terminal_marker_seen': False, 'response_complete': False,
                 'complete_answer_delivered': False,
                 'helper_deadline_unix': deadline,
                 'helper_deadline_seconds': (deadline - started if deadline is not None else None),
                 'helper_wall_seconds': helper_wall_seconds,
                 'transport_idle_seconds': TRANSPORT_IDLE_SECONDS,
                 'wall_deadline_enabled': deadline is not None,
                 'timeout_kind': None,
                 'request_started_unix': request_started_unix,
                 'response_headers_received_unix': None,
                 'first_sse_data_unix': None,
                 'first_reasoning_unix': None,
                 'first_final_content_unix': None,
                 'last_sse_data_unix': None,
                 'request_elapsed_seconds': None,
                 'response_headers_received_seconds': None,
                 'first_sse_data_seconds': None,
                 'first_reasoning_seconds': None,
                 'first_final_content_seconds': None,
                 'last_sse_data_seconds': None,
                 'sse_data_event_count': 0,
                 'sse_data_bytes': 0,
                 'error': None, 'max_tokens': output_cap,
                 # This is the seed placed in the child request.  A host relay
                 # may still rewrite it from an explicit process policy, so
                 # retain the outbound value for provenance rather than
                 # claiming server-side receipt here.
                 'request_seed': request_seed,
                 'helper_max_tokens': helper_max_tokens,
                 'thinking_token_budget': thinking_budget,
                 'reasoning_effort': reasoning_effort}
        # Write a start receipt so interrupted calls are not silently omitted.
        with (workspace / JOURNAL_NAME).open('a') as journal:
            journal.write(json.dumps({**event, 'event': 'started'}) + '\n')
        req = request.Request(endpoint, data=json.dumps(payload).encode(),
                              headers={'Content-Type': 'application/json'})
        try:
            if deadline is not None:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError('Helper call wall deadline reached')
                request_timeout = max(1.0, min(TRANSPORT_IDLE_SECONDS, remaining))
            else:
                request_timeout = TRANSPORT_IDLE_SECONDS
            with request.urlopen(req, timeout=request_timeout) as response:
                # These observations are at the client/relay boundary. They
                # include connection, queue, and proxy buffering time; they
                # do not identify vLLM scheduler wait separately.
                headers_unix = time.time()
                headers_monotonic = time.monotonic()
                event['response_headers_received_unix'] = headers_unix
                event['response_headers_received_seconds'] = (
                    headers_monotonic - request_started_monotonic
                )
                while True:
                    if deadline is not None:
                        remaining = deadline - time.time()
                        if remaining <= 0:
                            raise TimeoutError('Helper call wall deadline reached')
                        # A live stream may exceed the transport idle period in
                        # total, but each individual read must make progress.
                        socket_timeout = max(1.0, min(TRANSPORT_IDLE_SECONDS, remaining))
                    else:
                        socket_timeout = TRANSPORT_IDLE_SECONDS
                    response.fp.raw._sock.settimeout(socket_timeout)
                    line = response.readline()
                    if not line:
                        break
                    if not line.startswith(b'data:'):
                        continue
                    data = line[5:].strip()
                    data_unix = time.time()
                    data_monotonic = time.monotonic()
                    event['sse_data_event_count'] += 1
                    # Count the decoded SSE data payload, excluding framing.
                    event['sse_data_bytes'] += len(data)
                    if event['first_sse_data_unix'] is None:
                        event['first_sse_data_unix'] = data_unix
                        event['first_sse_data_seconds'] = (
                            data_monotonic - request_started_monotonic
                        )
                    event['last_sse_data_unix'] = data_unix
                    event['last_sse_data_seconds'] = (
                        data_monotonic - request_started_monotonic
                    )
                    if data == b'[DONE]':
                        event['terminal_marker_seen'] = True
                        break
                    chunk = json.loads(data)
                    if chunk.get('usage'):
                        event['usage'] = chunk['usage']
                        event['usage_incomplete'] = False
                    for choice in chunk.get('choices', []):
                        delta = choice.get('delta') or {}
                        content_delta = delta.get('content') or ''
                        reasoning_delta = delta.get('reasoning_content') or delta.get('reasoning') or ''
                        if content_delta and event['first_final_content_unix'] is None:
                            content_unix = time.time()
                            event['first_final_content_unix'] = content_unix
                            event['first_final_content_seconds'] = (
                                time.monotonic() - request_started_monotonic
                            )
                        if reasoning_delta and event['first_reasoning_unix'] is None:
                            reasoning_unix = time.time()
                            event['first_reasoning_unix'] = reasoning_unix
                            event['first_reasoning_seconds'] = (
                                time.monotonic() - request_started_monotonic
                            )
                        event['content'] += content_delta
                        event['reasoning'] += reasoning_delta
                        if choice.get('finish_reason'):
                            event['finish_reason'] = choice['finish_reason']
            if not event['terminal_marker_seen'] or not event['finish_reason']:
                raise RuntimeError('Incomplete helper stream: missing terminal marker or finish reason')
            event['response_complete'] = True
        except TimeoutError as exc:
            event['timeout_kind'] = _timeout_kind(exc, deadline)
            event['error'] = f'{type(exc).__name__}: {exc}'
        except Exception as exc:
            nested_reason = getattr(exc, 'reason', None)
            if isinstance(nested_reason, TimeoutError):
                event['timeout_kind'] = _timeout_kind(nested_reason, deadline)
            event['error'] = f'{type(exc).__name__}: {exc}'
        if not event['response_complete']:
            event['usage_incomplete'] = True
        event['complete_answer_delivered'] = (
            event['response_complete'] and event['finish_reason'] == 'stop'
            and bool(event['content'].strip()))
        event['seconds'] = time.time() - started
        event['request_elapsed_seconds'] = time.monotonic() - request_started_monotonic
        with (workspace / JOURNAL_NAME).open('a') as journal:
            journal.write(json.dumps({**event, 'event': 'finished'}) + '\n')
        return {key: event[key] for key in ('content', 'reasoning', 'finish_reason', 'error')}

    def llm_query(question, context="", max_tokens=None):
        # Reject concurrent calls, including user-created REPL threads. One
        # helper replaces the waiting root request instead of adding streams.
        with (workspace / '.rlm-request.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('A helper request is already active for this task') from exc
            return query_impl(question, context, max_tokens)

    return llm_query


def helper_stages(workspace):
    path = Path(workspace) / JOURNAL_NAME
    stages = {}
    order = []

    def invalid_stage(line_number, reason):
        """Keep malformed journal evidence visible without counting it."""
        name = f'rlm_journal_invalid_{line_number}'
        return name, {
            'event': 'malformed',
            'name': name,
            # Invalid metadata must not be counted as a depth-one helper call.
            'depth': 0,
            'prompt': '',
            'content': '',
            'reasoning': '',
            'usage': {},
            'usage_incomplete': True,
            'finish_reason': None,
            'terminal_marker_seen': False,
            'response_complete': False,
            'complete_answer_delivered': False,
            'error': f'Invalid helper journal event at line {line_number}: {reason}'[:1000],
            'audit_invalid_metadata': True,
        }

    if path.exists():
        try:
            lines = path.read_text().splitlines()
        except (OSError, UnicodeError) as exc:
            name, event = invalid_stage(0, f'{type(exc).__name__}: {exc}')
            order.append(name)
            stages[name] = event
            lines = []
        for line_number, line in enumerate(lines, 1):
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, TypeError) as exc:
                name, invalid = invalid_stage(line_number, f'{type(exc).__name__}: {exc}')
                order.append(name)
                stages[name] = invalid
                continue
            if not isinstance(event, dict):
                name, invalid = invalid_stage(line_number, 'event is not a JSON object')
                order.append(name)
                stages[name] = invalid
                continue
            event_name = event.get('name')
            if not isinstance(event_name, str) or not event_name.strip():
                name, invalid = invalid_stage(line_number, 'event name is missing or not a nonempty string')
                order.append(name)
                stages[name] = invalid
                continue
            # A malformed depth could otherwise satisfy ``depth == 1`` in
            # downstream accounting (for example, JSON ``true``).  Keep old
            # journals without a depth field readable, but reject bad values.
            if 'depth' in event and (
                isinstance(event['depth'], bool)
                or not isinstance(event['depth'], int)
                or event['depth'] != 1
            ):
                name, invalid = invalid_stage(line_number, 'depth is not the expected integer 1')
                order.append(name)
                stages[name] = invalid
                continue
            if 'usage' in event and not isinstance(event['usage'], dict):
                name, invalid = invalid_stage(line_number, 'usage is not a JSON object')
                order.append(name)
                stages[name] = invalid
                continue
            if event_name not in stages:
                order.append(event_name)
            stages[event_name] = event
    result = [stages[name] for name in order]
    for stage in result:
        stage['model_result'] = {'usage': stage.get('usage') or {},
                                 'error': stage.get('error'),
                                 'finish_reason': stage.get('finish_reason')}
    return result
