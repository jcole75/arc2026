#!/usr/bin/env python3
"""Measure long-context QLoRA memory on visible holdout demonstrations only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from standalone.qwen27_compact_ttt.run_smoke import configure_storage, require_free_gpu
from standalone.qwen27_compact_ttt.compact_vocab import CompactVocabCodec, compact_model_vocab
from standalone.qwen27_compact_ttt.extended_protocol import encode_example, color_map
from standalone.qwen27_compact_ttt.wrapper_checkpoint import keep_multimodal_checkpoint_names
from standalone.qwen27_compact_ttt.protocol import atomic_json


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-path',type=Path,required=True)
    ap.add_argument('--prior-run',type=Path,required=True)
    ap.add_argument('--challenge-file',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args()
    configure_storage()
    assert args.output_dir.is_relative_to('/media/jcole75/8T/arc2026-runs')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report={'status':'started','gpu_admission':require_free_gpu(),'task_id':'16b78196'}
    atomic_json(args.output_dir/'probe.json',report)
    from unsloth import FastModel
    import torch
    import bitsandbytes as bnb
    from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
    tok=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    vocab=json.loads((args.prior_run/'compact_vocab.json').read_text())['compact_to_source']
    codec=CompactVocabCodec(tok,tuple(vocab),tok.vocab_size)
    task=json.loads(args.challenge_file.read_text())[report['task_id']]
    assert all(set(x)=={'input'} for x in task['test'])
    options=[encode_example(tok,report['task_id'],task,i,'identity',color_map(None),None)
             for i in range(len(task['train']))]
    row=max(options,key=lambda x:len(x['input_ids']))
    infer=encode_example(tok,report['task_id'],task,None,'identity',color_map(None),None,test_index=0)
    report['train_tokens']=len(row['input_ids'])
    report['inference_prompt_tokens']=len(infer['input_ids'])
    train_ids=codec.map_ids(row['input_ids'])
    labels=codec.encode_ids(row['labels'],allow_ignore=True)
    infer_ids=codec.map_ids(infer['input_ids'])
    source_config=json.loads((args.model_path/'config.json').read_text())
    source_config['quantization_config']['bnb_4bit_compute_dtype']='bfloat16'
    source_config['text_config']['dtype']='bfloat16'
    source_config['dtype']='bfloat16'
    view=args.output_dir/'model_load_view'; view.mkdir()
    for asset in args.model_path.iterdir():
        if asset.is_file() and asset.name!='config.json':
            (view/asset.name).symlink_to(asset.resolve())
    atomic_json(view/'config.json',source_config)
    try:
        start=time.perf_counter()
        with keep_multimodal_checkpoint_names():
            model,_=FastModel.from_pretrained(model_name=str(view),max_seq_length=8192,
                dtype=torch.bfloat16,load_in_4bit=True,device_map={'':0},
                use_gradient_checkpointing='unsloth',local_files_only=True,
                use_exact_model_name=True,trust_remote_code=False,
                auto_model=Qwen3_5ForConditionalGeneration)
        torch.cuda.synchronize()
        report['model_load_seconds']=time.perf_counter()-start
        quant=[m for m in model.modules() if isinstance(m,bnb.nn.Linear4bit)]
        if len(quant)!=352 or any(m.weight.quant_state is None for m in quant):
            raise RuntimeError('NF4 load invalid')
        report['vocab_surgery']=compact_model_vocab(model,codec)
        model=FastModel.get_peft_model(model,r=8,lora_alpha=16,lora_dropout=0,bias='none',
            finetune_vision_layers=False,finetune_language_layers=True,
            finetune_attention_modules=True,finetune_mlp_modules=True,
            modules_to_save=['embed_tokens','lm_head'],
            use_gradient_checkpointing='unsloth',random_state=20260928,
            temporary_location=str(args.output_dir/'unsloth_buffers'))
        for name,param in model.named_parameters():
            if param.requires_grad and '.modules_to_save.' in name:
                param.data=param.data.float()
        FastModel.for_training(model,use_gradient_checkpointing='unsloth')
        model.config.use_cache=False
        if hasattr(model.config,'text_config'): model.config.text_config.use_cache=False
        model.enable_input_require_grads()
        ids=torch.tensor([train_ids],device='cuda:0')
        targets=torch.tensor([labels],device='cuda:0')
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=model(input_ids=ids,attention_mask=torch.ones_like(ids),
                         labels=targets,use_cache=False)
        if not torch.isfinite(output.loss): raise RuntimeError('Nonfinite long-context loss')
        output.loss.backward(); torch.cuda.synchronize()
        report['train_forward_backward_seconds']=time.perf_counter()-tick
        report['train_peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
        report['train_peak_reserved_gib']=torch.cuda.max_memory_reserved()/2**30
        report['train_loss']=float(output.loss.detach())
        del output,ids,targets
        FastModel.for_inference(model)
        ids=torch.tensor([infer_ids],device='cuda:0')
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                max_new_tokens=1,do_sample=False,use_cache=True,
                pad_token_id=codec.pad_token_id,eos_token_id=codec.eos_token_id)
        torch.cuda.synchronize()
        report['inference_prefill_seconds']=time.perf_counter()-tick
        report['inference_prefill_peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
        report['inference_prefill_peak_reserved_gib']=torch.cuda.max_memory_reserved()/2**30
        report['status']='complete'
    except BaseException as exc:
        report['status']='failed';report['error']=repr(exc)
        raise
    finally:
        atomic_json(args.output_dir/'probe.json',report)
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
