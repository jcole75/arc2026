"""Minimal OpenAI-compatible transport; API experiments have a hard dollar cap."""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .grids import atomic_json


def read_json_response(response, deadline):
    # Some API gateways send whitespace keepalives before their final JSON.
    # A socket inactivity timeout alone does not bound such a response's wall
    # time. Read one available chunk at a time and refresh the remaining limit.
    chunks=[]
    while True:
        left=deadline-time.monotonic()
        if left<=0:raise TimeoutError('Model response wall deadline reached')
        try:response.fp.raw._sock.settimeout(left)
        except (AttributeError,OSError):pass
        read=getattr(response,'read1',response.read)
        chunk=read(65536)
        if not chunk:break
        chunks.append(chunk)
    return json.loads(b''.join(chunks))


class Budget:
    def __init__(self, path, limit):
        self.path, self.limit, self.lock = Path(path), limit, threading.Lock()
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else []

    def reserve(self, amount):
        with self.lock:
            spent = sum(e["cost_usd"] for e in self.entries)
            if spent + amount > self.limit:
                raise RuntimeError(f"API budget exhausted: ${spent:.4f} committed, limit ${self.limit:.2f}")
            self.entries.append({"time": time.time(), "cost_usd": amount, "state": "reserved"})
            idx = len(self.entries)-1
            atomic_json(self.path, self.entries)
            return idx

    def settle(self, idx, cost, usage):
        with self.lock:
            self.entries[idx].update(cost_usd=cost, state="settled", usage=usage)
            atomic_json(self.path, self.entries)


def recover_calls(text):
    calls = []
    for i, body in enumerate(re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)):
        try:
            d = json.loads(body)
            args = d.get("arguments", {})
            calls.append({"id": f"recovered-{i}", "type": "function", "function": {
                "name": d["name"], "arguments": json.dumps(args) if isinstance(args,dict) else args}})
        except (ValueError, KeyError):
            # Qwen3.8's native tool format uses XML function/parameter tags.
            match=re.search(r'<function=([^>]+)>(.*?)</function>',body,re.S)
            if match:
                params={name:value.strip('\n') for name,value in re.findall(
                    r'<parameter=([^>]+)>(.*?)</parameter>',match[2],re.S)}
                calls.append({'id':f'recovered-{i}','type':'function','function':{
                    'name':match[1],'arguments':json.dumps(params)}})
    return calls


class ChatClient:
    def __init__(self, base_url, model, key=None, budget=None, temperature=0.8, effort="medium", thinking_budget=6144, engine='vllm', recovery=None):
        self.base_url, self.model, self.key, self.budget = base_url.rstrip("/"), model, key, budget
        self.temperature, self.effort, self.thinking_budget = temperature, effort, thinking_budget
        self.engine = engine
        self.recovery = recovery
        self.is_openrouter = "openrouter.ai" in base_url
        self.is_flash_api = self.is_openrouter and model == "qwen/qwen3.8-flash"
        self.input_price = 0.15e-6 if self.is_flash_api else 0.039e-6
        self.output_price = 0.47e-6 if self.is_flash_api else 1.25e-6

    def chat(self, messages, max_tokens, seed, timeout=900, tools=None, force=None, effort=None, thinking=True):
        payload = dict(model=self.model, messages=messages, temperature=self.temperature,
                       top_p=0.95, max_tokens=max_tokens, seed=seed)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = ({"type":"function", "function":{"name":force}} if force else "auto")
        if self.is_openrouter:
            if self.is_flash_api:
                payload["reasoning"] = {"max_tokens":min(self.thinking_budget or 8192,max_tokens-2048), "exclude":False} if thinking else {"enabled":False}
                # Alibaba exposes automatic tool choice, but no forced function.
                if tools:
                    payload["tool_choice"] = "auto"
                    if force:
                        payload["tools"] = [t for t in tools if t["function"]["name"] == force]
            else:
                payload["reasoning"] = {"effort": effort or self.effort, "exclude": False} if thinking else {"enabled": False}
            # Pin the price and quantization used in this experiment. Unrestricted
            # fallback providers can charge more than the reservation calculation.
            payload["provider"] = {"only": ["Alibaba" if self.is_flash_api else "Chutes"], "allow_fallbacks": False, "require_parameters": True}
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": thinking, "reasoning_effort": effort or self.effort,
                                               "preserve_thinking": True}
            payload["top_k"] = 20
            if thinking and self.thinking_budget:
                cap = min(self.thinking_budget, max_tokens-2048)
                if self.engine == 'sglang':
                    payload['custom_params'] = {'thinking_budget':cap}
                else:
                    payload["thinking_token_budget"] = cap
        reservation = None
        if self.budget:
            # The chosen model is $0.039/M input and $1.25/M output (2026-10-28).
            # Character count is a conservative prompt token bound for these ASCII prompts.
            bound = len(json.dumps(payload))*self.input_price + max_tokens*self.output_price
            reservation = self.budget.reserve(bound*1.05 + 0.001)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.base_url+"/chat/completions", data=json.dumps(payload).encode(), headers=headers)
        t0 = time.monotonic()
        transient_retries = 0
        generation = None
        for retry in range(9):
            try:
                if self.recovery is not None:
                    current = self.recovery(self.base_url, t0+timeout, failed=retry>0)
                    if generation is not None and current is not None and current != generation:
                        # The server was replaced while this turn waited. The
                        # turn's context is intact; give it a fresh time limit
                        # and do not count the crash as a transport failure.
                        t0 = time.monotonic();transient_retries = 0
                    generation = current
                left = timeout-(time.monotonic()-t0)
                if left <= 0:
                    raise TimeoutError("Model request deadline reached")
                with urllib.request.urlopen(req, timeout=left) as r:
                    body = read_json_response(r,t0+timeout)
                break
            except urllib.error.HTTPError as e:
                raw = e.read().decode(errors="replace")
                if e.code == 429 and retry < 8 and time.monotonic()-t0+45 < timeout:
                    time.sleep(min(45, 5*2**retry))
                    continue
                if e.code in (500,502,503,504) and transient_retries<2 and retry<8 and time.monotonic()-t0+15<timeout:
                    # A failed response can still have consumed billable model
                    # work. Keep its full reservation and reserve the retry too.
                    if self.budget:reservation=self.budget.reserve(bound*1.05+0.001)
                    transient_retries+=1;time.sleep(2*transient_retries)
                    continue
                if reservation is not None and e.code in (400,401,403,404,429):
                    self.budget.settle(reservation,0.0,{"rejected_http_status":e.code})
                try:
                    detail = json.loads(raw).get("error",{})
                    raw = str(detail.get("message","")) + " " + str(detail.get("metadata",{}).get("raw",""))
                except ValueError:
                    pass
                raise RuntimeError(f"Model HTTP {e.code}: {raw[:1000]}") from None
            except (urllib.error.URLError,TimeoutError,OSError,ValueError):
                if transient_retries>=2 or retry>=8 or time.monotonic()-t0+15>=timeout:
                    raise
                if self.budget:reservation=self.budget.reserve(bound*1.05+0.001)
                transient_retries+=1;time.sleep(2*transient_retries)
        if "choices" not in body:
            raise RuntimeError("Model did not return choices: " + str(body.get("error", "unknown"))[:500])
        usage = body.get("usage", {})
        if reservation is not None:
            cost = usage.get("cost")
            if cost is None:
                cost = usage.get("prompt_tokens", 0)*self.input_price + usage.get("completion_tokens",max_tokens)*self.output_price
            self.budget.settle(reservation, float(cost), usage)
        choice = body["choices"][0]; msg = choice.get("message", {})
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        calls = msg.get("tool_calls") or recover_calls(content) or recover_calls(reasoning)
        return {"content": content, "reasoning": reasoning, "calls": calls,
                "finish": choice.get("finish_reason"), "usage": usage, "seconds": time.monotonic()-t0,
                "transport_retries":transient_retries}
