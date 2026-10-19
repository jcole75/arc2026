"""Frozen, task-diverse pretraining rows from the local augmented NVARC corpus."""
from __future__ import annotations
import hashlib
import json
import random
import re
from pathlib import Path

from standalone.qwen27_compact_ttt.compact_vocab import CompactVocabCodec
from standalone.qwen27_compact_ttt.extended_protocol import encode_example, color_map, row_key
from standalone.qwen27_compact_ttt.protocol import atomic_json, sha256
from src.modules.qwen38_light_ttt_airv import normalize_grid

DEFAULT_DATASET = Path('/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced')


def digit_grid(value):
    if not isinstance(value, str):
        return None
    lines=value.strip().splitlines()
    if not lines or any(not line or any(char not in '0123456789' for char in line)
                        for line in lines):
        return None
    return normalize_grid([[int(char) for char in line] for line in lines])


def pairs_from_messages(messages):
    if not isinstance(messages, list) or len(messages)<4 or len(messages)%2:
        return None
    pairs=[]
    for user,assistant in zip(messages[::2],messages[1::2]):
        if user.get('role')!='user' or assistant.get('role')!='assistant':
            return None
        query,target=digit_grid(user.get('content')),digit_grid(assistant.get('content'))
        if query is None or target is None:
            return None
        pairs.append({'input':query,'output':target})
    return pairs


def puzzle_root(name):
    return re.sub(r'-\d{2,3}$','',str(name))


def prepare(tokenizer, *, dataset_root=DEFAULT_DATASET, prior_vocab,
            output_dir, seed=20260928, max_length=4096, count=500):
    from datasets import load_from_disk
    root=Path(dataset_root)
    manifest_path=root/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    holdout=manifest.get('holdout',{})
    if holdout.get('excluded_arc_task_ids')!=30 or holdout.get('exact_pair_hashes_excluded',0)<144:
        raise ValueError('NVARC dataset lacks holdout30 exclusion receipt')
    if not Path(output_dir).is_relative_to('/media/jcole75/8T/arc2026-runs'):
        raise ValueError('Pretraining output must be on mounted 8T')
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=False)
    dataset=load_from_disk(str(root/'train'))
    rng=random.Random(seed)
    old=json.loads(Path(prior_vocab).read_text())['compact_to_source']
    seen_roots,seen_rows=set(),set()
    selected=[]
    attempts=0
    for index in rng.sample(range(len(dataset)),min(len(dataset),10000)):
        attempts+=1
        sample=dataset[index]
        name=sample.get('puzzle_name')
        stem=puzzle_root(name)
        if stem in seen_roots:
            continue
        pairs=pairs_from_messages(sample.get('messages'))
        if not pairs:
            continue
        task={'train':pairs,'test':[{'input':pairs[-1]['input']}]}
        row=encode_example(tokenizer,str(name),task,len(pairs)-1,'identity',color_map(None),None)
        if len(row['input_ids'])>max_length:
            continue
        key=row_key(row)
        if key in seen_rows:
            continue
        row['dataset_index']=index
        row['puzzle_root']=stem
        row['phase']='pretraining'
        selected.append(row)
        seen_roots.add(stem)
        seen_rows.add(key)
        if len(selected)==count:
            break
    if len(selected)!=count:
        raise ValueError(f'Only {len(selected)} valid task-distinct pretraining rows')
    retained=list(old)
    included=set(retained)
    for row in selected:
        for source_id in row['input_ids']:
            if source_id not in included:
                included.add(source_id)
                retained.append(source_id)
    codec=CompactVocabCodec(tokenizer,tuple(retained),tokenizer.vocab_size)
    for row in selected:
        row['input_ids']=codec.map_ids(row['input_ids'])
        row['labels']=codec.encode_ids(row['labels'],allow_ignore=True)
    codec.save(output_dir/'compact_vocab.json')
    atomic_json(output_dir/'encoded_rows.json',selected)
    receipt={'schema':'qwen27-nvarc-pretrain500-v1','dataset_root':str(root),
        'dataset_manifest_sha256':sha256(manifest_path),
        'dataset_state_sha256':sha256(root/'train/state.json'),
        'prior_vocab_sha256':sha256(Path(prior_vocab)),
        'seed':seed,'steps':count,'batch_size':1,'max_length':max_length,
        'source_dataset_row_count':len(dataset),'attempted_indices':attempts,
        'distinct_puzzle_roots':len(seen_roots),
        'sources':{source:sum(r['task_id'].startswith(source+'-') for r in selected)
                   for source in sorted({r['task_id'].split('-')[0] for r in selected})},
        'sequence_lengths':[len(r['input_ids']) for r in selected],
        'supervised_token_count':sum(sum(v!=-100 for v in r['labels']) for r in selected),
        'compact_vocab_size':len(codec),
        'encoded_rows_sha256':sha256(output_dir/'encoded_rows.json'),
        'compact_vocab_sha256':sha256(output_dir/'compact_vocab.json'),
        'row_keys_sha256':hashlib.sha256(''.join(sorted(seen_rows)).encode()).hexdigest(),
        'query_solutions_visible':False}
    atomic_json(output_dir/'pretrain_protocol.json',receipt)
    return receipt
