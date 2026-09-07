#!/usr/bin/env python3
"""Audit compact assistant-only token boundaries without loading model weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from prepare_opencode_compaction_requests import verify_manifest
from train_qwen38_opencode_full_context_awbc_checkpoint_arm import verify_tokenizer, MODEL_MARKER_SHA256


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_tokenizer_for_plan(path, plan):
    if 'tokenizer_sha256' not in plan:
        verify_tokenizer(path)
        return
    if set(plan['tokenizer_sha256'])!={'tokenizer.json','tokenizer_config.json','chat_template.jinja'}:
        raise ValueError('planned tokenizer file set differs')
    for name,expected in plan['tokenizer_sha256'].items():
        if Path(name).name!=name or digest(path/name)!=expected:
            raise ValueError('planned tokenizer identity mismatch')


def check_model(path, tokenizer, expected_marker=None):
    if digest(path/'SNAPSHOT_COMPLETE.json') != (expected_marker or MODEL_MARKER_SHA256):
        raise ValueError('model snapshot marker mismatch')
    config = json.loads((path/'config.json').read_text())
    generation_path=path/'generation_config.json'
    generation = json.loads(generation_path.read_text()) if generation_path.exists() else {}
    if config.get('model_type') != 'qwen3_5' or config.get('architectures') != ['Qwen3_5ForConditionalGeneration']:
        raise ValueError('model architecture mismatch')
    text_config = config.get('text_config', config)
    generation_override_required=False
    if not generation:
        if (tokenizer.convert_tokens_to_ids('<|im_end|>')!=tokenizer.eos_token_id
            or tokenizer.convert_tokens_to_ids('<|endoftext|>')!=text_config.get('eos_token_id')
            or tokenizer.pad_token_id!=text_config.get('eos_token_id')):
            raise ValueError('unrecognized Qwen generation defaults')
        generation={'eos_token_id':[tokenizer.eos_token_id,text_config['eos_token_id']],
                    'pad_token_id':tokenizer.pad_token_id}
        generation_override_required=True
    if text_config['vocab_size'] < len(tokenizer):
        raise ValueError('tokenizer exceeds model vocabulary')
    # Qwen supplies the chat terminator in generation_config, while config uses
    # endoftext. Both must be supported; do not rewrite either source artifact.
    stop = generation.get('eos_token_id', text_config.get('eos_token_id'))
    stop = stop if isinstance(stop, list) else [stop]
    if tokenizer.eos_token_id not in stop or text_config.get('eos_token_id') not in stop:
        raise ValueError('generation termination mapping mismatch')
    if tokenizer.pad_token_id != generation.get('pad_token_id', text_config.get('pad_token_id')):
        raise ValueError('generation padding mapping mismatch')
    return {'model_vocab_size':text_config['vocab_size'], 'tokenizer_length':len(tokenizer),
            'model_eos_token_id':text_config.get('eos_token_id'), 'generation_eos_token_ids':stop,
            'tokenizer_eos_token_id':tokenizer.eos_token_id, 'pad_token_id':tokenizer.pad_token_id,
            'generation_config_sha256':digest(generation_path) if generation_path.exists() else None,
            'explicit_generation_override_required':generation_override_required}


def encode_row(row, tokenizer, maximum):
    messages = row['messages']
    if [m['role'] for m in messages] != ['system', 'user', 'assistant']:
        raise ValueError('unexpected learner roles')
    prefix = tokenizer.apply_chat_template(messages[:2], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    complete = tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
    if not complete.startswith(prefix):
        raise ValueError('rendered assistant boundary is not an exact prefix')
    ids = tokenizer.encode(complete, add_special_tokens=False)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    if ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError('tokenized assistant boundary is not an exact prefix')
    if len(ids) > maximum:
        raise ValueError(f'sequence exceeds frozen limit: {len(ids)} > {maximum}')
    if len(ids) <= len(prefix_ids):
        raise ValueError('empty assistant target')
    labels = [-100] * len(prefix_ids) + ids[len(prefix_ids):]
    return {'id': row['id'], 'task_id': row['task_id'], 'input_ids': ids,
            'labels': labels, 'task_weight': row['task_weight'],
            'prefix_tokens': len(prefix_ids), 'assistant_tokens': len(ids)-len(prefix_ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    corpus_manifest = verify_manifest(args.corpus)
    manifest = json.loads((args.corpus/'manifest.json').read_text())
    if manifest['status'] != 'READY_FOR_TOKENIZATION':
        raise ValueError('corpus does not meet frozen task and repair admission')
    if manifest['plan_sha256'] != digest(args.plan):
        raise ValueError('training plan changed after corpus assembly')
    source = args.corpus/'train.jsonl'
    if manifest['train_sha256'] != digest(source):
        raise ValueError('learner corpus identity mismatch')
    full_plan = json.loads(args.plan.read_text())
    plan = full_plan['training']
    verify_tokenizer_for_plan(args.tokenizer, full_plan)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True,
                                              trust_remote_code=False)
    model_check = check_model(args.model, tokenizer, full_plan.get('snapshot_marker_sha256'))
    rows = [json.loads(line) for line in source.read_text().splitlines() if line]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('empty or duplicate learner transitions')
    encoded = [encode_row(r, tokenizer, plan['max_sequence_length']) for r in rows]
    updates = min(plan['maximum_optimizer_updates'],
                  math.ceil(len(rows)/plan['gradient_accumulation_steps']))
    args.output.mkdir(parents=True)
    tokens = args.output/'tokens.jsonl'
    tokens.write_text(''.join(json.dumps(r)+'\n' for r in encoded))
    report = {'schema': 'opencode-compact-tokenization-v1', 'status': 'PASS',
              'corpus_manifest_sha256': corpus_manifest, 'train_sha256': digest(source),
              'plan_sha256': digest(args.plan), 'tokens_sha256': digest(tokens),
              'rows': len(rows), 'maximum_tokens': max(len(r['input_ids']) for r in encoded),
              'assistant_tokens': sum(r['assistant_tokens'] for r in encoded),
              'optimizer_updates': updates, 'checkpoint_updates': sorted({math.ceil(updates/2), updates}),
              'enable_thinking': False, 'truncated_rows': 0, 'model_check': model_check,
              'training_launched': False, 'gpu_memory_probe_required': True}
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.output/'SHA256SUMS').write_text(''.join(
        f'{digest(p)}  {p.name}\n' for p in sorted(args.output.iterdir()) if p.is_file()))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
