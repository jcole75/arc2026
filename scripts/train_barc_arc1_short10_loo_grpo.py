#!/usr/bin/env python3
"""Support-only leave-one-out GRPO adaptation of BARC on the frozen ARC-1 short10."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
import torch.nn.functional as F

import eval_barc_arc15_hard10 as barc
import eval_barc_arc1_short10_airv64 as short10
import eval_barc_color_alias_compat as aliases

RUN = barc.BASE / 'arc2026-runs/barc/arc1_eval_short10_loo_grpo_v2_20260912'
GROUP_SIZE = 4
MAX_NEW_TOKENS = 768
TEMPERATURE = 0.8
LEARNING_RATE = 2e-5
CLIP_EPSILON = 0.2
KL_BETA = 0.02
SEED = 20260915


def fold_schedule(panel, challenges):
    ids = short10.task_ids(panel)
    folds = [(tid, holdout) for tid in ids for holdout in range(len(challenges[tid]['train']))]
    assert len(folds) == 27, f'Expected 27 support-only folds, got {len(folds)}'
    return sorted(folds, key=lambda pair: hashlib.sha256(f'{SEED}:{pair[0]}:{pair[1]}'.encode()).hexdigest())


def fold_task(challenges, tid, holdout):
    # Deliberately access only support pairs; original task['test'] is never copied.
    support = challenges[tid]['train']
    assert len(support) >= 2 and 0 <= holdout < len(support)
    task = {'train': [pair for i, pair in enumerate(support) if i != holdout],
            'test': [{'input': support[holdout]['input']}]}
    assert all(set(pair) == {'input'} for pair in task['test'])
    return task, support[holdout]['output']


def reward_program(code, task, heldout_output, run_root):
    execution = barc.execute(code, task, 0, run_root)
    predicted = execution.get('prediction')
    heldout = aliases.metric(predicted, heldout_output)
    visible = execution.get('checks', [])
    assert len(visible) == len(task['train']) or not visible
    visible_exact = sum(c.get('exact', False) for c in visible) / len(task['train'])
    visible_cell = sum(c.get('cell_accuracy', 0.0) for c in visible) / len(task['train'])
    reward = (4.0 * heldout['exact'] + 1.5 * heldout['accuracy'] + 0.25 * heldout['shape']
              + 0.5 * visible_exact + 0.25 * visible_cell) if predicted is not None else 0.0
    return {'reward': reward, 'heldout_exact': heldout['exact'],
            'heldout_shape': heldout['shape'], 'heldout_pixel_accuracy': heldout['accuracy'],
            'visible_exact_fraction': visible_exact, 'visible_cell_accuracy': visible_cell,
            'execution_error': execution.get('error') or execution.get('test_error')}


def completion_logps(model, ids, prompt_len):
    sequence = torch.tensor([ids], dtype=torch.long, device='cuda')
    logits = model(input_ids=sequence, attention_mask=torch.ones_like(sequence), use_cache=False).logits
    relevant = logits[:, prompt_len - 1:-1].float()
    labels = sequence[:, prompt_len:].unsqueeze(-1)
    return torch.gather(F.log_softmax(relevant, dim=-1), 2, labels).squeeze(-1)[0]


@torch.inference_mode()
def sample_group(model, tokenizer, prompt):
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors='pt')
    prompt_ids = encoded['input_ids'][0].tolist()
    inputs = encoded['input_ids'].repeat(GROUP_SIZE, 1).to('cuda')
    masks = encoded['attention_mask'].repeat(GROUP_SIZE, 1).to('cuda')
    outputs = model.generate(input_ids=inputs, attention_mask=masks,
                             do_sample=True, temperature=TEMPERATURE, top_p=1.0,
                             max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id, use_cache=True)
    completions = []
    texts = []
    for row in outputs:
        ids = row[len(prompt_ids):].tolist()
        if tokenizer.eos_token_id in ids:
            ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
        if not ids:
            ids = [tokenizer.eos_token_id]
        completions.append(ids)
        texts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return prompt_ids, completions, texts


def load_policy(adapter_checkpoint=None):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(barc.MODEL, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(
        barc.MODEL, local_files_only=True, quantization_config=quant,
        device_map={'': 0}, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={'use_reentrant': False})
    if adapter_checkpoint is None:
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                                bias='none', task_type='CAUSAL_LM',
                                                target_modules=['q_proj', 'v_proj']))
    else:
        model = PeftModel.from_pretrained(base, adapter_checkpoint, is_trainable=True)
    return model, tokenizer


def protocol(panel):
    return {
        'panel_sha256': barc.digest(panel), 'challenge_sha256': barc.digest(short10.CHALLENGES),
        'task_ids': short10.task_ids(panel), 'fold_count': 27,
        'fold': 'Withhold one support pair; prompt contains other support pairs and only withheld input',
        'original_test_pairs_in_training': False,
        'group_size': GROUP_SIZE, 'temperature': TEMPERATURE, 'top_p': 1.0,
        'max_new_tokens': MAX_NEW_TOKENS, 'seed': SEED,
        'reward': 'Invalid withheld prediction 0; else 4*heldout_exact + 1.5*heldout_cell + 0.25*heldout_shape + 0.5*visible_exact_fraction + 0.25*visible_cell',
        'advantage': 'Within-fold reward centering / sqrt(variance+1e-8); skip zero-variance folds',
        'update': 'One clipped sequence-token GRPO update per fold',
        'clip_epsilon': CLIP_EPSILON, 'kl_beta': KL_BETA,
        'learning_rate': LEARNING_RATE, 'lora_rank': 8, 'lora_alpha': 16,
        'lora_targets': ['q_proj', 'v_proj'], 'quantization': '4-bit NF4, double quant, BF16 compute',
        'reference_policy': 'Unadapted BARC base with LoRA disabled',
        'model_revision': '12052180d2fe61e7bddf7e945b69fd94ab11b655',
        'source_commit': subprocess.check_output(['git', '-C', str(barc.SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        'common_library_sha256': barc.digest(barc.SOURCE / 'seeds/common.py'),
        'color_alias_worker_sha256': hashlib.sha256(aliases.WORKER.encode()).hexdigest(),
        'script_sha256': barc.digest(__file__),
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'bitsandbytes')},
    }


def preflight(args):
    raw = json.loads(short10.CHALLENGES.read_text())
    ids = short10.task_ids(args.panel)
    assert all(set(pair) == {'input'} for tid in ids for pair in raw[tid]['test'])
    data = {tid: {'train': raw[tid]['train']} for tid in ids}
    del raw
    folds = fold_schedule(args.panel, data)
    receipt = protocol(args.panel)
    prompts = []
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(barc.MODEL, local_files_only=True)
    for i, (tid, holdout) in enumerate(folds):
        task, _ = fold_task(data, tid, holdout)
        prompt = tokenizer.apply_chat_template(barc.messages(task, 0), tokenize=False,
                                               add_generation_prompt=True)
        prompts.append({'fold_index': i, 'task_id': tid, 'withheld_support_index': holdout,
                        'prompt': prompt, 'prompt_tokens': len(tokenizer.encode(prompt, add_special_tokens=False))})
    assert len(prompts) == 27
    return data, prompts, receipt


def train(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('BF16 CUDA required')
    data, prompts, receipt = preflight(args)
    args.run_root.mkdir(parents=True, exist_ok=True)
    target = args.run_root / 'protocol.json'
    if target.exists():
        assert json.loads(target.read_text()) == receipt, 'Resume protocol changed'
    else:
        barc.save(target, receipt)
        barc.save(args.run_root / 'fold_prompts.json', prompts)
    assert json.loads((args.run_root / 'fold_prompts.json').read_text()) == prompts
    if (args.run_root / 'TRAINING_COMPLETE.json').exists():
        print('Already complete', flush=True)
        return
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    checkpoints = args.run_root / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    completed = sorted(int(path.name.split('_')[1]) for path in checkpoints.glob('fold_*/state.pt')
                       if (path.parent / 'adapter' / 'adapter_model.safetensors').exists())
    last = completed[-1] if completed else -1
    if completed:
        assert completed == list(range(last + 1)), 'Checkpoint gap'
    adapter_checkpoint = checkpoints / f'fold_{last:02d}' / 'adapter' if last >= 0 else None
    model, tokenizer = load_policy(adapter_checkpoint)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert trainable and all(parameter.is_cuda for parameter in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.0)
    if last >= 0:
        state = torch.load(checkpoints / f'fold_{last:02d}' / 'state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer'])
    barc.WORKER = aliases.WORKER
    started = time.monotonic()
    updates = 0 if last < 0 else state['updates']
    for fold_index in range(last + 1, len(prompts)):
        item = prompts[fold_index]
        tid = item['task_id']
        holdout = item['withheld_support_index']
        task, heldout_output = fold_task(data, tid, holdout)
        prompt = item['prompt']
        torch.manual_seed(SEED + fold_index)
        torch.cuda.manual_seed_all(SEED + fold_index)
        rollout_path = args.run_root / f'fold_{fold_index:02d}_rollout.json'
        if rollout_path.exists():
            rollout = json.loads(rollout_path.read_text())
            assert rollout['prompt_sha256'] == hashlib.sha256(prompt.encode()).hexdigest()
            prompt_ids, completion_ids = rollout['prompt_ids'], rollout['completion_ids']
            rewards = rollout['rewards']
        else:
            prompt_ids, completion_ids, texts = sample_group(model, tokenizer, prompt)
            rewards = [reward_program(barc.parse_code(text), task, heldout_output, args.run_root)
                       for text in texts]
            rollout = {'fold_index': fold_index, 'task_id': tid, 'withheld_support_index': holdout,
                       'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                       'prompt_ids': prompt_ids, 'completion_ids': completion_ids,
                       'texts': texts, 'rewards': rewards,
                       'original_test_pairs_in_prompt_or_reward': False}
            barc.save(rollout_path, rollout)
        values = [float(result['reward']) for result in rewards]
        mean = sum(values) / GROUP_SIZE
        variance = sum((value - mean) ** 2 for value in values) / GROUP_SIZE
        advantages = [(value - mean) / math.sqrt(variance + 1e-8) for value in values]
        if variance > 1e-12:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.config.use_cache = False
            model.eval()
            with torch.no_grad():
                old_logps = [completion_logps(model, prompt_ids + completion, len(prompt_ids)).detach().cpu()
                             for completion in completion_ids]
                with model.disable_adapter():
                    reference_logps = [completion_logps(model, prompt_ids + completion, len(prompt_ids)).detach().cpu()
                                       for completion in completion_ids]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            kls = []
            for completion, old_cpu, reference_cpu, advantage in zip(
                    completion_ids, old_logps, reference_logps, advantages):
                current = completion_logps(model, prompt_ids + completion, len(prompt_ids))
                old = old_cpu.to('cuda')
                reference = reference_cpu.to('cuda')
                ratio = torch.exp(current - old)
                clipped = ratio.clamp(1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON)
                policy_loss = -torch.minimum(ratio * advantage, clipped * advantage)
                delta = reference - current
                kl = torch.exp(delta) - delta - 1.0
                loss = (policy_loss + KL_BETA * kl).mean() / GROUP_SIZE
                loss.backward()
                losses.append(float(loss.detach().cpu()) * GROUP_SIZE)
                kls.append(float(kl.mean().detach().cpu()))
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            updates += 1
        else:
            losses = []
            kls = []
        checkpoint = checkpoints / f'fold_{fold_index:02d}'
        checkpoint.mkdir(exist_ok=True)
        model.save_pretrained(checkpoint / 'adapter')
        state_path = checkpoint / 'state.pt'
        temp_state = checkpoint / 'state.pt.tmp'
        torch.save({'optimizer': optimizer.state_dict(), 'updates': updates}, temp_state)
        os.replace(temp_state, state_path)
        barc.save(args.run_root / 'PROGRESS.json', {
            'folds_complete': fold_index + 1, 'folds_total': len(prompts),
            'updates': updates, 'last_task': tid, 'last_holdout': holdout,
            'last_rewards': values, 'last_reward_variance': variance,
            'last_losses': losses, 'last_kls': kls,
            'elapsed_seconds': time.monotonic() - started,
        })
        print('FOLD', fold_index + 1, '/', len(prompts), tid, 'holdout', holdout,
              'rewards', [round(v, 3) for v in values], 'updated', variance > 1e-12,
              'seconds', round(time.monotonic() - started, 1), flush=True)
    model.save_pretrained(args.run_root / 'adapter')
    tokenizer.save_pretrained(args.run_root / 'adapter')
    barc.save(args.run_root / 'TRAINING_COMPLETE.json', {
        'folds_complete': len(prompts), 'updates': updates,
        'adapter_weights_sha256': barc.digest(args.run_root / 'adapter' / 'adapter_model.safetensors'),
        'protocol_sha256': barc.digest(args.run_root / 'protocol.json'),
        'elapsed_seconds': time.monotonic() - started,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'train'))
    parser.add_argument('--panel', type=Path, default=short10.PANEL)
    parser.add_argument('--run-root', type=Path, default=RUN)
    args = parser.parse_args()
    if args.mode == 'preflight':
        _, prompts, receipt = preflight(args)
        print(json.dumps({'folds': len(prompts), 'max_prompt_tokens': max(p['prompt_tokens'] for p in prompts),
                          'protocol': receipt}, indent=2))
    else:
        train(args)
