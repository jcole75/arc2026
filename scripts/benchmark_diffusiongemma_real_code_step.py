#!/usr/bin/env python3
"""One representative Nemotron code-prompt DiffusionGemma LoRA throughput gate."""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion


MODEL = Path('/model')
OUT = Path('/output')
SAMPLE = Path('/sample/sample.json')
OUT.mkdir(parents=True, exist_ok=True)
started = time.time()

processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
model = DiffusionGemmaForBlockDiffusion.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
    # The vision tower wraps projections in ClippableLinear, but the text
    # encoder and denoising decoder use bare nn.Linear. Target those only.
    target_modules=(r'.*(?:encoder\.language_model|decoder)\..*'
                    r'(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'),
))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
model.train()
trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert trainable_count > 0
trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
print(json.dumps({'trainable_count': trainable_count, 'trainable_modules': len(trainable_names),
                  'first_trainable': trainable_names[:12],
                  'last_trainable': trainable_names[-12:]}), flush=True)
torch.cuda.reset_peak_memory_stats()

sample = json.loads(SAMPLE.read_text())
messages = sample['messages']
prompt = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors='pt',
)[0].to('cuda')
target_text = sample['target_code']
eos = tokenizer.eos_token_id
if isinstance(eos, (list, tuple)):
    eos = eos[0]
full_target = tokenizer.encode(target_text, add_special_tokens=False) + [eos]
canvas = int(model.base_model.model.config.canvas_length)
target = full_target[:canvas]
assert 0 < len(target) <= canvas, (len(target), canvas)
print(json.dumps({'prompt_tokens': prompt.numel(), 'full_target_tokens': len(full_target),
                  'sample_source_index': sample.get('source_index')}), flush=True)
pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
x0 = torch.tensor(target + [pad] * (canvas - len(target)), device='cuda')
mask = torch.arange(canvas, device='cuda') < len(target)
torch.manual_seed(20260912)
corrupt = x0.clone()
random_mask = torch.rand(canvas, device='cuda') < 0.5
corrupt[random_mask] = torch.randint(
    0, int(model.base_model.model.config.text_config.vocab_size),
    (canvas,), device='cuda',
)[random_mask]

optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
optimizer.zero_grad(set_to_none=True)
step_started = time.time()
with torch.autocast('cuda', dtype=torch.bfloat16):
    output = model(
        input_ids=prompt.unsqueeze(0),
        decoder_input_ids=corrupt.unsqueeze(0),
        self_conditioning_logits=None,
    )
    logits = output.logits[0].float()
    print(json.dumps({'logits_require_grad': logits.requires_grad,
                      'encoder_require_grad': (output.encoder_last_hidden_state.requires_grad
                                               if output.encoder_last_hidden_state is not None else None)}), flush=True)
    assert logits.shape[0] == canvas, logits.shape
    loss = torch.nn.functional.cross_entropy(logits[mask], x0[mask])
assert torch.isfinite(loss), loss
loss.backward()
gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
grad_norm = sum(float(g.detach().float().norm()) for g in gradients)
assert gradients and grad_norm > 0, (len(gradients), grad_norm)
optimizer.step()
receipt = {
    'status': 'passed', 'model': 'google/diffusiongemma-26B-A4B-it',
    'input_method': 'decoder_input_ids',
    'prompt_tokens': prompt.numel(), 'target_tokens': len(target),
    'full_target_tokens': len(full_target),
    'canvas_tokens': canvas, 'loss': float(loss.detach()),
    'gradient_tensors': len(gradients), 'gradient_norm_sum': grad_norm,
    'trainable_parameters': trainable_count,
    'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30,
    'elapsed_seconds': time.time() - started,
    'step_seconds': time.time() - step_started,
    'torch_version': torch.__version__,
}
(OUT / 'BENCHMARK_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt), flush=True)
