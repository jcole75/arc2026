#!/usr/bin/env python3
"""Explicit receipted generation defaults; original and forwarded bytes are retained."""
import json
import datetime
import os
import re
import capture_openai_http_traffic as native
from rlvr_eval_policy import POLICY

original_prepare = native.prepare_usage_request


def pin_system_date(payload, iso_date):
    """Pin only OpenCode's environment date; retain all other prompt bytes."""
    day = datetime.date.fromisoformat(iso_date)
    if day.isoformat() != iso_date:
        raise ValueError('system prompt date must be YYYY-MM-DD')
    weekday = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')[day.weekday()]
    month = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')[day.month-1]
    fixed = f"  Today's date: {weekday} {month} {day.day:02d} {day.year}"
    original_dates = []
    for message in payload.get('messages', []):
        if message.get('role') != 'system':
            continue
        text = message.get('content')
        if not isinstance(text, str):
            raise ValueError('system date pin requires text system messages')
        if '<env>' not in text:
            continue
        if text.count('<env>') != 1 or text.count('</env>') != 1:
            raise ValueError('unrecognized OpenCode environment date block')
        before, rest = text.split('<env>', 1)
        env, after = rest.split('</env>', 1)
        lines = re.findall(r"(?m)^  Today's date: [A-Z][a-z]{2} [A-Z][a-z]{2} \d{2} \d{4}$", env)
        if len(lines) != 1:
            raise ValueError('missing or ambiguous OpenCode environment date')
        original_dates.append(lines[0])
        message['content'] = before+'<env>'+env.replace(lines[0], fixed)+'</env>'+after
    if payload.get('tools') and len(original_dates) != 1:
        raise ValueError('solver request must contain exactly one environment date')
    return {'fixed_iso_date': iso_date, 'original_date_lines': original_dates,
            'forwarded_date_line': fixed if original_dates else None,
            'applied': bool(original_dates)}


def prepare(body, *, method, path, enabled, sampling=None):
    forwarded, receipt = original_prepare(body, method=method, path=path, enabled=enabled)
    if method.upper() != 'POST' or path.split('?', 1)[0] != '/v1/chat/completions':
        return forwarded, receipt
    payload = json.loads(forwarded)
    system_date = os.environ.get('ARC2_EVAL_SYSTEM_DATE')
    if system_date:
        receipt['system_prompt_date'] = pin_system_date(payload, system_date)
    sampling = POLICY['sampling'] if sampling is None else sampling
    for key, value in sampling.items():
        if payload.get(key) is not None and payload[key] != value:
            raise ValueError('request sampling conflicts with frozen policy: '+key)
        payload[key] = value
    kwargs = dict(payload.get('chat_template_kwargs') or {})
    kwargs.setdefault('enable_thinking', True)
    kwargs.setdefault('reasoning_effort', 'xhigh')
    if payload.get('tools') and (kwargs['enable_thinking'] is not True or kwargs['reasoning_effort'] != 'xhigh'):
        raise ValueError('tool-bearing request conflicts with explicit thinking policy')
    payload['chat_template_kwargs'] = kwargs
    receipt.update(evaluation_policy=POLICY['version'], sampling=sampling,
                   chat_template_kwargs=kwargs)
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode(), receipt


if __name__ == '__main__':
    native.prepare_usage_request = prepare
    native.main()
