#!/usr/bin/env python3
"""Train a memory-bounded 27B LoRA on verified concise ARC pseudocode and code."""
from __future__ import annotations
import argparse, gc, json, math, random, time
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F

try:
    from train_qwen35_9b_pseudocode_distill_lora import Example, load_rows, atomic_json, sha256_file
    from train_qwen35_arc_text_lora import _enable_checkpointing, _language_linear_target_modules
except ModuleNotFoundError:
    from scripts.train_qwen35_9b_pseudocode_distill_lora import Example, load_rows, atomic_json, sha256_file
    from scripts.train_qwen35_arc_text_lora import _enable_checkpointing, _language_linear_target_modules

SCHEMA='qwen38-27b-pseudocode-direct-distill-lora-v1'
PLAN_SCHEMA='qwen38-27b-pseudocode-direct-self-distillation-v1'

SYSTEM_PROMPT = "You solve ARC tasks by inferring one general executable rule."

def encode_direct_rows(tokenizer: Any, rows: list[dict[str, Any]], max_length: int) -> tuple[list[Example], dict[str, int]]:
    """Encode the exact Qwen no-thinking generation prefix used by vLLM."""
    examples=[]; skipped_long=0
    for row in rows:
        prefix=tokenizer.apply_chat_template(
            [{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":row["messages"][0]["content"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        suffix=row["messages"][1]["content"]+"<|im_end|>"
        prefix_ids=list(tokenizer(prefix,add_special_tokens=False)["input_ids"]); suffix_ids=list(tokenizer(suffix,add_special_tokens=False)["input_ids"]); ids=prefix_ids+suffix_ids
        if len(ids)>max_length: skipped_long+=1; continue
        examples.append(Example(row["task_id"],ids,[-100]*len(prefix_ids)+suffix_ids))
    return examples,{"rows":len(rows),"kept":len(examples),"skipped_long":skipped_long}

def causal_target_positions(example: Any) -> list[int]:
    """Return logit positions that predict assistant tokens only."""
    return [i-1 for i in range(1,len(example.labels)) if example.labels[i] != -100]

def selective_loss(model: Any, example: Any, device: torch.device) -> torch.Tensor:
    ids=torch.tensor([example.input_ids],dtype=torch.long,device=device)
    positions=causal_target_positions(example)
    if not positions: raise RuntimeError('assistant target has no causal positions')
    pos=torch.tensor(positions,dtype=torch.long,device=device)
    logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),logits_to_keep=pos,use_cache=False).logits
    targets=ids[:,pos+1]
    return F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.reshape(-1))

def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-path',required=True); ap.add_argument('--corpus',type=Path,required=True); ap.add_argument('--plan',type=Path,required=True); ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--max-length',type=int,default=8192); ap.add_argument('--max-updates',type=int,default=32); ap.add_argument('--gradient-accumulation',type=int,default=4); ap.add_argument('--learning-rate',type=float,default=5e-6); ap.add_argument('--lora-r',type=int,default=8); ap.add_argument('--lora-alpha',type=int,default=16); ap.add_argument('--seed',type=int,default=20260907); ap.add_argument('--trust-remote-code',action='store_true'); ap.add_argument('--longest-first',action='store_true',help='Put the longest retained example first; intended for worst-case memory smoke tests.')
    a=ap.parse_args()
    if a.output_dir.exists(): raise SystemExit(f'refusing to overwrite {a.output_dir}')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise SystemExit('BF16 CUDA is required')
    if min(a.max_length,a.max_updates,a.gradient_accumulation,a.lora_r,a.lora_alpha)<=0: raise SystemExit('positive training settings required')
    plan=json.loads(a.plan.read_text())
    if plan.get('schema') != PLAN_SCHEMA: raise SystemExit('unexpected plan schema')
    rows=load_rows(a.corpus); forbidden=set(plan['benchmark_excluded_task_ids']); corpus_ids={r['task_id'] for r in rows}
    if forbidden & corpus_ids: raise SystemExit('benchmark task leaked into corpus')
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tokenizer=AutoTokenizer.from_pretrained(a.model_path,trust_remote_code=a.trust_remote_code,local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token or tokenizer.unk_token
    examples,stats=encode_direct_rows(tokenizer,rows,a.max_length)
    if not examples: raise RuntimeError(f'no examples after tokenization: {stats}')
    random.Random(a.seed).shuffle(examples); random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    a.output_dir.mkdir(parents=True); device=torch.device('cuda')
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    base=AutoModelForCausalLM.from_pretrained(a.model_path,torch_dtype=torch.bfloat16,quantization_config=quant,device_map={'':0},low_cpu_mem_usage=True,trust_remote_code=a.trust_remote_code,local_files_only=True)
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True)
    targets=_language_linear_target_modules(base)
    model=get_peft_model(base,LoraConfig(r=a.lora_r,lora_alpha=a.lora_alpha,lora_dropout=0.0,bias='none',task_type=TaskType.CAUSAL_LM,target_modules=targets))
    _enable_checkpointing(model); model.train(); params=[p for p in model.parameters() if p.requires_grad]; opt=torch.optim.AdamW(params,lr=a.learning_rate)
    started=time.perf_counter(); update=0; micro=0; tokens=assistant_tokens=0; losses=[]; order=list(range(len(examples))); opt.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats(device)
    while update<a.max_updates:
        if a.longest_first:
            order.sort(key=lambda i: len(examples[i].input_ids), reverse=True)
        else:
            random.Random(a.seed+update).shuffle(order)
        for idx in order:
            ex=examples[idx]; loss=selective_loss(model,ex,device); (loss/a.gradient_accumulation).backward(); micro+=1; tokens+=len(ex.input_ids); assistant_tokens+=len(causal_target_positions(ex)); losses.append(float(loss.detach().cpu()))
            if micro%a.gradient_accumulation==0:
                torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad(set_to_none=True); update+=1
                row={'update':update,'max_updates':a.max_updates,'loss':sum(losses[-a.gradient_accumulation:])/a.gradient_accumulation,'tokens_seen':tokens,'assistant_tokens_seen':assistant_tokens,'elapsed_seconds':time.perf_counter()-started}
                print(json.dumps(row),flush=True); atomic_json(a.output_dir/'PROGRESS.json',{'status':'running',**row})
                if update in {16,a.max_updates}:
                    cp=a.output_dir/f'checkpoint-{update:04d}'; model.save_pretrained(cp); tokenizer.save_pretrained(cp); atomic_json(cp/'receipt.json',{'schema':SCHEMA,'update':update})
            if update>=a.max_updates: break
    model.save_pretrained(a.output_dir/'adapter'); tokenizer.save_pretrained(a.output_dir/'adapter'); torch.cuda.synchronize(device)
    receipt={'schema':SCHEMA,'status':'complete','model_path':str(Path(a.model_path).resolve()),'corpus':{'path':str(a.corpus.resolve()),'sha256':sha256_file(a.corpus)},'plan':{'path':str(a.plan.resolve()),'sha256':sha256_file(a.plan)},'benchmark_overlap':sorted(forbidden&corpus_ids),'task_count':len(corpus_ids),'examples':stats,'max_updates':a.max_updates,'gradient_accumulation':a.gradient_accumulation,'learning_rate':a.learning_rate,'lora_r':a.lora_r,'lora_alpha':a.lora_alpha,'longest_first':a.longest_first,'tokens_seen':tokens,'assistant_tokens_seen':assistant_tokens,'assistant_only_selective_logits':True,'lora_target_modules':targets,'peak_memory_mib':torch.cuda.max_memory_allocated(device)/2**20,'elapsed_seconds':time.perf_counter()-started,'query_labels_visible_to_model':False}
    atomic_json(a.output_dir/'TRAINING_COMPLETE.json',receipt); atomic_json(a.output_dir/'PROGRESS.json',{'status':'complete','update':update,'elapsed_seconds':receipt['elapsed_seconds']}); print(json.dumps(receipt,indent=2,sort_keys=True)); del model,base; torch.cuda.empty_cache(); gc.collect(); return 0
if __name__=='__main__': raise SystemExit(main())
