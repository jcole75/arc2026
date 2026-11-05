"""Bound model context in tokens, including retained reasoning and tool schemas."""
from __future__ import annotations

from functools import lru_cache
import json


@lru_cache(maxsize=2)
def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


class ContextBudget:
    def __init__(self, cfg, tools):
        self.limit = cfg.get('context_tokens', cfg.get('max_model_len',65536)-cfg.get('turn_tokens',12288)-2048)
        self.tokenizer = None
        if cfg.get('tokenizer_json'):
            self.tokenizer = load_tokenizer(cfg['tokenizer_json'])
        self.overhead = self.count(json.dumps(tools)) + 256

    @lru_cache(maxsize=512)
    def count(self, text):
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        # Conservative fallback for ASCII grids, code, and English prose.
        return len(text.encode('utf-8'))

    def message(self, m):
        n = 32
        content = m.get('content') or ''
        if isinstance(content, list):
            for part in content:
                n += self.count(part.get('text','')) if part.get('type')=='text' else 8192
        else:
            n += self.count(content)
        n += self.count(m.get('reasoning_content') or m.get('reasoning') or '')
        n += self.count(json.dumps(m.get('tool_calls',[])))
        return n

    def total(self, messages):
        return self.overhead + sum(self.message(m) for m in messages)

    def trim(self, messages):
        if self.total(messages) <= self.limit:
            return messages
        # Keep original examples and complete assistant/tool groups. Trim with
        # headroom to preserve reusable prefixes between consecutive calls.
        note={'role':'user','content':'Older exploration was removed. Python state persists. Continue with the best rule and submit.'}
        starts=[i for i,m in enumerate(messages) if i>=2 and m['role']=='assistant']
        for cut in starts[1:]:
            candidate=messages[:2]+[note]+messages[cut:]
            if self.total(candidate) <= self.limit*0.80:
                return candidate
        # An unusually long final reasoning block can itself exceed context.
        # Retain its action and feedback; the original problem always survives.
        candidate=messages[:2]+([note]+messages[starts[-1]:] if starts else messages[2:])
        # The 80% target is headroom, not a reason to discard a useful final
        # thought that already fits the hard context limit.
        if self.total(candidate)<=self.limit:
            return candidate
        for i,m in enumerate(candidate[2:],2):
            if m.get('reasoning_content'):
                candidate[i]={k:v for k,v in m.items() if k!='reasoning_content'}
        if self.total(candidate)>self.limit:
            raise ValueError('Original task and latest tool feedback exceed the configured context budget')
        return candidate
