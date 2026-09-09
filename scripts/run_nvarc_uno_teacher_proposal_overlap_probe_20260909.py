#!/usr/bin/env python3
"""Six-way, order-balanced teacher/proposal GPU diagnostic, no query labels."""
import dataclasses
import json
from pathlib import Path
import sys
import time
import run_nvarc_uno_full4b_teacher_equivalence_20260909 as gate

ROOT = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_proposal_overlap_probe_20260909')
REF = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2')
GRAPH = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_proposal_graph_probe_20260909')
PROPOSAL = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_bf16_canary_20260909/adapter')
CAP = 1024
WIDTH_ORDER = [1, 4, 4, 1]


def run():
    import torch
    assert not (ROOT / 'STARTED.json').exists(), 'Fresh root required'
    plan = json.loads((REF / 'PLAN.json').read_text())
    plan['uno_source'] = {'source_root': str(ROOT / 'source'), 'manifest_path': str(ROOT / 'SOURCE_MANIFEST.json')}
    gate.validate_source(Path(plan['uno_source']['source_root']), Path(plan['uno_source']['manifest_path']))
    gate.validate_adapter(Path(plan['teacher_adapter']['path']))
    reference = json.loads((GRAPH / 'RESULT.json').read_text())
    assert reference['status'] == 'complete' and reference['binding']['query_outputs_read'] is False
    rows = reference['binding']['exact_prompt_tokens']
    assert len(rows) == 6
    binding = {'script_sha256': gate.sha256(Path(__file__)), 'gate_script_sha256': gate.sha256(Path(gate.__file__)),
        'source_manifest_sha256': gate.sha256(Path(plan['uno_source']['manifest_path'])),
        'reference_sha256': gate.sha256(GRAPH / 'RESULT.json'),
        'teacher_weights_sha256': gate.sha256(Path(plan['teacher_adapter']['path']) / 'adapter_model.safetensors'),
        'proposal_weights_sha256': gate.sha256(PROPOSAL / 'adapter_model.safetensors'),
        'proposal_config_sha256': gate.sha256(PROPOSAL / 'adapter_config.json'),
        'model': plan['model'], 'exact_prompt_tokens': rows, 'width_order': WIDTH_ORDER,
        'scope': 'c6 within-task support/color variants, same trained teacher, graph telemetry, no ARC/DFS/end-to-end claim',
        'max_new_tokens': CAP, 'query_outputs_read': False, 'source_modified': True, 'source_change': 'overlap proposal A with base plus teacher, same arithmetic'}
    for key in ('teacher_weights_sha256', 'proposal_weights_sha256', 'proposal_config_sha256'):
        assert binding[key] == reference['binding'][key], key
    gate.atomic_json(ROOT / 'STARTED.json', {'started_unix': time.time(), **binding})
    sys.path.insert(0, plan['uno_source']['source_root'])
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.sampling_params import SamplingParams
    config = dataclasses.replace(gate.runner_config(Path(plan['model']['path']), max(len(ids) for _, ids in rows), CAP,
        teacher=Path(plan['teacher_adapter']['path'])), gated_lora_path=str(PROPOSAL),
        max_diffusion_block_size=4, cuda_graph_block_sizes=[1, 4],
        cuda_graph_batch_sizes=[1, 2, 3, 4, 5, 6], max_num_seqs=6,
        max_num_batched_tokens=sum(len(ids) for _, ids in rows), num_kvcache_blocks=100,
        enforce_eager=False)
    torch.manual_seed(20260909)
    runner = ModelRunner(config, 0, [])
    records = []

    def generate(width):
        sequences = []
        page_offset = 0
        for name, ids in rows:
            seq = gate._direct_sequence(Sequence, runner, ids, CAP)
            seq.block_table = [page_offset + n for n in seq.block_table]
            page_offset += len(seq.block_table)
            sequences.append(seq)
        assert page_offset <= config.num_kvcache_blocks
        assert len({p for s in sequences for p in s.block_table}) == page_offset
        params = SamplingParams(temperature=0.0, max_tokens=CAP, stop_token_ids=[15], mask_token_id=13,
            noise_mode='deterministic_uniform', noise_salt=20260909, diffusion_block_size=width)
        hits, misses = runner.cuda_graph_hits, runner.cuda_graph_misses
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = [list(ts) for ts in runner.run(sequences, True, params)]
        while True:
            active = [i for i, tokens in enumerate(outputs) if len(tokens) < CAP and (not tokens or tokens[-1] != 15)]
            if not active:
                break
            chunks = runner.run([sequences[i] for i in active], False, params)
            assert len(chunks) == len(active)
            for i, chunk in zip(active, chunks):
                if not chunk:
                    raise RuntimeError(f'decoder returned no progress for {rows[i][0]}')
                outputs[i].extend(chunk)
        torch.cuda.synchronize()
        return {'width': width, 'seconds': time.perf_counter()-start,
            'cuda_graph_hits': runner.cuda_graph_hits-hits, 'cuda_graph_misses': runner.cuda_graph_misses-misses,
            'rows': [{'name': name, 'tokens': list(map(int, tokens)), 'eos': bool(tokens and tokens[-1] == 15),
                      'cap_hit': len(tokens) >= CAP, 'stats': dict(seq.stats)}
                     for (name, _), tokens, seq in zip(rows, outputs, sequences)]}
    try:
        gate.atomic_json(ROOT / 'GRAPH_CAPTURE.json', runner.cuda_graph_memory)
        for width in (1, 4):
            print('warmup', width, flush=True)
            gate.atomic_json(ROOT / f'WARMUP_{width}.json', generate(width))
        for index, width in enumerate(WIDTH_ORDER):
            gate.atomic_json(ROOT / 'CURRENT.json', {'case': index+1, 'cases': len(WIDTH_ORDER), 'width': width})
            print('measured', index, width, flush=True)
            records.append(generate(width))
            gate.atomic_json(ROOT / 'RECORDS.json', records)
    finally:
        runner.exit()
    ref_tokens = [r['tokens'] for r in records[0]['rows']]
    checks = [dict(width=r['width'], exact_complete=all(row['tokens']==ref and row['eos'] and not row['cap_hit']
        for row, ref in zip(r['rows'], ref_tokens)), graph_hits=r['cuda_graph_hits']) for r in records]
    totals = {str(w): sum(r['seconds'] for r in records if r['width']==w) for w in (1, 4)}
    gate.atomic_json(ROOT / 'RESULT.json', {'status': 'complete' if all(c['exact_complete'] and c['graph_hits']>0 for c in checks) else 'failed_or_inconclusive',
        'finished_unix': time.time(), 'records': records, 'checks': checks, 'binding': binding,
        'summed_generation_seconds': totals, 'speedups': {w: totals['1']/t for w,t in totals.items()},
        'limitations': ['Six variants of one task, one teacher adapter; two measured repetitions per width',
            'No task-parallel distinct-adapter serving, actual DFS, rescoring, training or L4 claim',
            'Previous c1 teacher outputs are not fed to the decoder; equality here is against c6 AR control']})


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        gate.atomic_json(ROOT / 'ERROR.json', {'status':'failed','finished_unix':time.time(),'error':repr(exc)})
        raise
