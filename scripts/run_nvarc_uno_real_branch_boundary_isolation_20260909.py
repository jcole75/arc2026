#!/usr/bin/env python3
"""Real-model sibling-cache test; forced prefixes are diagnostics, never ARC answers."""
import json
import sys
import time
from pathlib import Path

import run_nvarc_uno_incremental_dfs_root_v5_20260909 as prototype
import run_nvarc_uno_full4b_teacher_equivalence_20260909 as gate

ROOT = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_real_branch_boundary_isolation_20260909')
PREPARED = prototype.DEFAULT_ROOT


def main():
    import torch
    prototype.validate_prepared(PREPARED)
    plan = json.loads((PREPARED / 'PLAN.json').read_text())
    assert not (ROOT / 'STATUS.json').exists(), 'refusing to overwrite prior run'
    started = time.time()
    save = lambda name, value: prototype.atomic_json(ROOT / name, value)
    save('STATUS.json', {'status': 'running', 'started_unix': started})
    sys.path.insert(0, plan['uno_source']['source_root'])
    from nano_vllm_uno.engine.branch_dfs import BranchKVRunner
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.utils.context import reset_context
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(plan['model']['path'], local_files_only=True)
    prompt = json.loads(Path(plan['prompt_bundle']['path']).read_text())['prompts'][0]
    ids = tokenizer.encode(prompt['text'], add_special_tokens=False)
    # Diagnostic token prefix ending exactly at a physical KV page boundary.
    # No generated answers or labels are used in this truncation.
    ids = ids[:2560]
    config = gate.runner_config(Path(plan['model']['path']), len(ids), 931,
                                teacher=Path(plan['teacher_adapter']['path']))
    config.num_kvcache_blocks = 32
    config.decode_timing = False
    runner = ModelRunner(config, 0, [])
    evaluator = BranchKVRunner(runner, Sequence, reset_context)
    states = []
    try:
        parent, _ = evaluator.prefill(ids)
        states.append(parent)
        parent_pages = list(parent.sequence.block_table)
        before = runner.kv_cache[:, :, parent_pages].clone()
        a, a_logits = evaluator.advance(parent, 0)
        states.append(a)
        b, _ = evaluator.advance(parent, 1)
        states.append(b)
        c, c_logits = evaluator.advance(a, 2)
        states.append(c)
        repeated_a, repeated_a_logits = evaluator.advance(parent, 0)
        states.append(repeated_a)
        repeated_c, repeated_c_logits = evaluator.advance(repeated_a, 2)
        states.append(repeated_c)
        torch.cuda.synchronize()
        checks = {
            'parent_cache_unchanged': torch.equal(before, runner.kv_cache[:, :, parent_pages]),
            'same_child_logits_after_sibling': torch.equal(a_logits, repeated_a_logits),
            'same_grandchild_logits_after_sibling': torch.equal(c_logits, repeated_c_logits),
            'private_writable_tail_pages': len({s.sequence.block_table[-1] for s in states}) == len(states),
            'parent_on_page_boundary': len(ids) % runner.block_size == 0,
            'full_parent_pages_shared': a.sequence.block_table[:-1] == parent_pages and b.sequence.block_table[:-1] == parent_pages,
            'child_frontier_correct': a.cached_tokens == len(ids) + 1 and len(a.tokens) == len(ids) + 1,
            'grandchild_frontier_correct': c.cached_tokens == len(ids) + 2 and len(c.tokens) == len(ids) + 2,
        }
        copies = evaluator.pages.page_copies
        for state in reversed(states):
            evaluator.close(state)
        states.clear()
        checks['all_pages_reclaimed'] = evaluator.pages.free_pages == 32 and evaluator.pages.live_pages == 0
        result = {'status': 'complete' if all(checks.values()) else 'failed',
                  'checks': checks, 'page_copies': copies, 'started_unix': started,
                  'finished_unix': time.time(), 'prompt': prompt['name'], 'diagnostic_prefix_tokens': len(ids),
                  'prototype_plan_sha256': prototype.sha256(PREPARED / 'PLAN.json'),
                  'scope': 'Page-boundary parent and forced token prefixes 0, 1, 0->2; cache isolation only, no ARC score or speed claim',
                  'query_labels_used': False}
        save('RESULT.json', result)
        save('STATUS.json', result)
        print(json.dumps(result), flush=True)
        assert all(checks.values()), checks
    except Exception as exc:
        save('ERROR.json', {'status': 'failed', 'error': repr(exc), 'finished_unix': time.time()})
        raise
    finally:
        for state in reversed(states):
            if not state.closed:
                evaluator.close(state)
        runner.exit()


if __name__ == '__main__':
    main()
