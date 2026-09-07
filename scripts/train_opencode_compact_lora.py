#!/usr/bin/env python3
"""Run the frozen, bounded compact-trajectory LoRA after independent admission."""
import argparse
import json
import math
from pathlib import Path
import random
import signal
import subprocess
import time
from types import SimpleNamespace

from prepare_opencode_compaction_requests import verify_manifest
from tokenize_opencode_compact_sft import digest, encode_row, check_model, verify_tokenizer_for_plan
from train_qwen38_opencode_full_context_awbc_checkpoint_arm import (
    durable_json, enable_checkpointing, linear_targets, load_model,
    selective_loss, verify_tokenizer,
)


def schedule(rows, plan):
    order = list(range(len(rows)))
    random.Random(plan['seed']).shuffle(order)
    size = plan['gradient_accumulation_steps']
    return [order[i:i+size] for i in range(0, len(order), size)][:plan['maximum_optimizer_updates']]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'tokens', 'plan', 'model', 'tokenizer', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    corpus_sha = verify_manifest(args.corpus)
    token_sha = verify_manifest(args.tokens)
    corpus = json.loads((args.corpus/'manifest.json').read_text())
    audit = json.loads((args.tokens/'report.json').read_text())
    full_plan = json.loads(args.plan.read_text())
    plan = full_plan['training']
    if corpus['status'] != 'READY_FOR_TOKENIZATION' or audit['status'] != 'PASS':
        raise ValueError('data admission incomplete')
    if audit['corpus_manifest_sha256'] != corpus_sha:
        raise ValueError('token audit refers to different corpus')
    if not audit['plan_sha256'] == corpus['plan_sha256'] == digest(args.plan):
        raise ValueError('plan identity mismatch')
    if audit['train_sha256'] != digest(args.corpus/'train.jsonl') or audit['tokens_sha256'] != digest(args.tokens/'tokens.jsonl'):
        raise ValueError('training input identity mismatch')
    if plan['epochs'] != 1 or plan['dtype'] != 'bfloat16':
        raise ValueError('unsupported training contract')
    verify_tokenizer_for_plan(args.tokenizer, full_plan)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    check_model(args.model, tokenizer, full_plan.get('snapshot_marker_sha256'))
    rows = [json.loads(line) for line in (args.corpus/'train.jsonl').read_text().splitlines() if line]
    tokens = [json.loads(line) for line in (args.tokens/'tokens.jsonl').read_text().splitlines() if line]
    if tokens != [encode_row(row, tokenizer, plan['max_sequence_length']) for row in rows]:
        raise ValueError('live tokenization differs from audited loss boundaries')
    batches = schedule(rows, plan)
    checkpoints = sorted({math.ceil(len(batches)/2), len(batches)})
    if audit['optimizer_updates'] != len(batches) or audit['checkpoint_updates'] != checkpoints:
        raise ValueError('checkpoint schedule changed')
    receipt = {'status':'PREFLIGHT_PASS', 'corpus_manifest_sha256':corpus_sha,
               'token_manifest_sha256':token_sha, 'plan_sha256':digest(args.plan),
               'batch_transition_ids':[[rows[i]['id'] for i in b] for b in batches],
               'checkpoints':checkpoints, 'training_launched':False}
    if args.preflight_only:
        print(json.dumps(receipt, indent=2))
        return
    nfs = Path('/lambda/nfs/east-3')
    if not nfs.is_mount() or not args.output.resolve().is_relative_to(nfs):
        raise ValueError('training artifacts require mounted GH200 NFS')
    active = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'], text=True).strip()
    if active:
        raise ValueError('GPU has existing compute owners; refusing training launch')
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 CUDA required')
    args.output.mkdir(parents=True)
    durable_json(args.output/'preflight.json', receipt)
    def expired(signum, frame):
        raise TimeoutError('frozen training runtime bound exceeded')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(plan['runtime_bound_seconds'])
    started = time.monotonic()
    torch.manual_seed(plan['seed'])
    model = load_model(args.model, False).to('cuda')
    targets = linear_targets(model)
    model = get_peft_model(model, LoraConfig(r=plan['lora_rank'], lora_alpha=plan['lora_alpha'],
        lora_dropout=plan['lora_dropout'], bias='none', task_type=TaskType.CAUSAL_LM, target_modules=targets))
    enable_checkpointing(model)
    model.train()
    parameters = [v for v in model.parameters() if v.requires_grad]
    examples = [SimpleNamespace(**r) for r in tokens]
    longest = max(examples, key=lambda r:len(r.input_ids))
    torch.cuda.reset_peak_memory_stats()
    probe = selective_loss(model, longest, 'cuda')
    if not torch.isfinite(probe):
        raise ValueError('nonfinite memory-probe loss')
    probe.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, plan['gradient_clip'], error_if_nonfinite=True)
    durable_json(args.output/'memory_probe.json', {'status':'PASS', 'id':longest.id,
        'tokens':len(longest.input_ids), 'loss':float(probe.detach()), 'gradient_norm':float(norm),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(), 'optimizer_updates':0})
    model.zero_grad(set_to_none=True)
    del probe
    torch.cuda.empty_cache()
    torch.manual_seed(plan['seed'])
    optimizer = torch.optim.AdamW(parameters, lr=plan['learning_rate'], weight_decay=0)
    mean_weight = sum(r.task_weight for r in examples)/len(examples)
    trace = []
    for update, batch in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for index in batch:
            example = examples[index]
            loss = selective_loss(model, example, 'cuda')
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            (loss * example.task_weight / mean_weight / len(batch)).backward()
            losses.append({'id':example.id, 'loss':float(loss.detach())})
        norm = torch.nn.utils.clip_grad_norm_(parameters, plan['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        entry = {'update':update, 'losses':losses, 'gradient_norm':float(norm),
                 'elapsed_seconds':time.monotonic()-started}
        trace.append(entry)
        durable_json(args.output/'progress.json', entry)
        print(json.dumps(entry), flush=True)
        if update in checkpoints:
            destination = args.output/f'checkpoint-{update}'
            model.save_pretrained(destination/'adapter')
            durable_json(destination/'receipt.json', {'status':'SAVED', 'update':update,
                'plan_sha256':digest(args.plan), 'promoted':False})
    tokenizer.save_pretrained(args.output/'tokenizer')
    durable_json(args.output/'COMPLETE.json', {'status':'TRAINING_COMPLETE', 'trace':trace,
        'targets':targets, 'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'matched_evaluation_complete':False, 'promoted':False})
    signal.alarm(0)


if __name__ == '__main__':
    main()
