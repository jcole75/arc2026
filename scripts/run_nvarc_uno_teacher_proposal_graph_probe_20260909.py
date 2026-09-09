#!/usr/bin/env python3
"""Teacher versus teacher+proposal, full greedy outputs; CUDA-graph component diagnostic."""
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time
import run_nvarc_uno_full4b_teacher_equivalence_20260909 as gate

ROOT = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_proposal_graph_probe_20260909')
REF = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2')
PROPOSAL = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_bf16_canary_20260909/adapter')
CAP = 1024


def run():
    import torch
    from transformers import AutoTokenizer
    assert not (ROOT / 'STARTED.json').exists(), 'Fresh root required'
    plan = json.loads((REF / 'PLAN.json').read_text())
    gate.validate_source(Path(plan['uno_source']['source_root']), Path(plan['uno_source']['manifest_path']))
    gate.validate_adapter(Path(plan['teacher_adapter']['path']))
    prompts = json.loads((REF / 'PROMPTS.json').read_text())
    assert prompts['query_outputs_included'] is False
    tokenizer = AutoTokenizer.from_pretrained(plan['model']['path'], local_files_only=True)
    rows = []
    for variant, mapping in [('identity', {}), ('colors_shift1', str.maketrans('0123456789', '1234567890'))]:
        for p in prompts['prompts']:
            text = p['text'].translate(mapping)
            rows.append((variant + '_' + p['name'], tokenizer.encode(text, add_special_tokens=False)))
    binding = {'script_sha256': gate.sha256(Path(__file__)), 'gate_script_sha256': gate.sha256(Path(gate.__file__)),
               'source_manifest_sha256': gate.sha256(Path(plan['uno_source']['manifest_path'])),
               'teacher_weights_sha256': gate.sha256(Path(plan['teacher_adapter']['path']) / 'adapter_model.safetensors'),
               'proposal_weights_sha256': gate.sha256(PROPOSAL / 'adapter_model.safetensors'),
               'proposal_config_sha256': gate.sha256(PROPOSAL / 'adapter_config.json'),
               'model': plan['model'], 'exact_prompt_tokens': rows,
               'scope': 'Same Uno teacher, AR width1 versus proposal width4; c1 CUDA graphs; no HF losslessness, ARC score, DFS or end-to-end TTT claim',
               'max_new_tokens': CAP, 'query_outputs_read': False, 'source_modified': False}
    gate.atomic_json(ROOT / 'STARTED.json', {'started_unix': time.time(), **binding})
    sys.path.insert(0, plan['uno_source']['source_root'])
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.sampling_params import SamplingParams
    from nano_vllm_uno.utils.context import reset_context
    config = dataclasses.replace(gate.runner_config(Path(plan['model']['path']), max(len(ids) for _, ids in rows), CAP,
            teacher=Path(plan['teacher_adapter']['path'])), gated_lora_path=str(PROPOSAL),
            max_diffusion_block_size=4, cuda_graph_block_sizes=[1, 4], enforce_eager=False)
    torch.manual_seed(20260909)
    runner = ModelRunner(config, 0, [])
    records = []
    def generate(ids, width):
        seq = gate._direct_sequence(Sequence, runner, ids, CAP)
        params = SamplingParams(temperature=0.0, max_tokens=CAP, stop_token_ids=[15], mask_token_id=13,
                                noise_mode='deterministic_uniform', noise_salt=20260909, diffusion_block_size=width)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = list((runner.run([seq], True, params) or [[]])[0])
        while len(out) < CAP and (not out or out[-1] != 15):
            new = (runner.run([seq], False, params) or [[]])[0]
            if not new:
                break
            out.extend(new)
        torch.cuda.synchronize()
        return {'tokens': [int(t) for t in out], 'seconds': time.perf_counter()-start,
                'eos': bool(out and out[-1] == 15), 'cap_hit': len(out) >= CAP, 'stats': dict(seq.stats)}
    try:
        # Warm every prefill shape before measured generations.
        for _, ids in rows:
            gate.runtime_prefill(runner, Sequence, reset_context, ids, CAP)
        for width in (1, 4):
            print('warmup', width, flush=True)
            warm = generate(rows[0][1], width)
            gate.atomic_json(ROOT / f'WARMUP_{width}.json', warm)
        for i, (name, ids) in enumerate(rows):
            record = {'name': name, 'prompt_tokens': len(ids)}
            for width in ((1, 4) if i % 2 == 0 else (4, 1)):
                print(name, width, flush=True)
                record[str(width)] = generate(ids, width)
                gate.atomic_json(ROOT / 'CURRENT.json', record)
            a, b = record['1'], record['4']
            record['exact_complete_match'] = bool(a['tokens'] == b['tokens'] and a['eos'] and b['eos'] and not a['cap_hit'] and not b['cap_hit'])
            record['status'] = 'inconclusive' if a['cap_hit'] or b['cap_hit'] else 'pass' if record['exact_complete_match'] else 'fail'
            record['generation_speedup'] = a['seconds']/b['seconds']
            records.append(record)
            gate.atomic_json(ROOT / 'RECORDS.json', records)
    finally:
        runner.exit()
    gate.atomic_json(ROOT / 'RESULT.json', {'status': 'complete' if all(r['status']=='pass' for r in records) else 'failed_or_inconclusive',
        'finished_unix': time.time(), 'records': records, 'binding': binding,
        'pooled_generation_speedup': sum(r['1']['seconds'] for r in records)/sum(r['4']['seconds'] for r in records),
        'limitations': ['One task and one trained teacher; six context/color variants', 'Single measured pair per prompt after warmup',
                        'Same resident teacher/proposal engine; AR role excludes proposal on clean rows',
                        'CUDA-graph c1 component timings; no DFS, rescoring, training or startup speedup claim']})


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        gate.atomic_json(ROOT / 'ERROR.json', {'status': 'failed', 'finished_unix': time.time(), 'error': repr(exc)})
        raise
