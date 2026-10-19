#!/usr/bin/env python3
"""Run 500 task-distinct NVARC QLoRA updates on compact Qwen3.8-27B."""
from __future__ import annotations
import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from standalone.qwen27_compact_ttt.run_smoke import configure_storage,require_free_gpu
from standalone.qwen27_compact_ttt.protocol import atomic_json,sha256


def check_preparation(prepared):
    protocol=json.loads((prepared/'pretrain_protocol.json').read_text())
    if protocol['schema']!='qwen27-nvarc-pretrain500-v1' or protocol['steps']!=500:
        raise ValueError('Wrong pretraining protocol')
    if protocol['compact_vocab_sha256']!=sha256(prepared/'compact_vocab.json'):
        raise ValueError('Compact vocabulary changed')
    if protocol['encoded_rows_sha256']!=sha256(prepared/'encoded_rows.json'):
        raise ValueError('Frozen training rows changed')
    rows=json.loads((prepared/'encoded_rows.json').read_text())
    roots=[row['puzzle_root'] for row in rows]
    if len(rows)!=500 or len(set(roots))!=500:
        raise ValueError('Expected 500 distinct puzzle roots')
    if any(len(row['input_ids'])>protocol['max_length'] or
           len(row['input_ids'])!=len(row['labels']) or
           not any(v!=-100 for v in row['labels']) for row in rows):
        raise ValueError('Invalid supervised rows')
    return protocol,rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-path',type=Path,required=True)
    ap.add_argument('--prepared',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--verify-only',action='store_true')
    a=ap.parse_args()
    configure_storage()
    protocol,rows=check_preparation(a.prepared)
    if a.verify_only:
        print(json.dumps({'status':'verified','rows':len(rows),
                          'digest':protocol['encoded_rows_sha256']}))
        return
    if not a.output_dir.is_relative_to('/media/jcole75/8T/arc2026-runs'):
        raise ValueError('Model artifacts must stay on mounted 8T')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    result={'status':'starting','steps_requested':500,'steps':[],
        'prepared_protocol_sha256':sha256(a.prepared/'pretrain_protocol.json'),
        'encoded_rows_sha256':protocol['encoded_rows_sha256'],
        'query_solutions_visible':False,'gpu_admission':require_free_gpu()}
    result_path=a.output_dir/'run.json'
    atomic_json(result_path,result)
    started=time.perf_counter()
    try:
        # Unsloth needs to patch the runtime before importing transformers/torch.
        from unsloth import FastModel
        import torch
        import bitsandbytes as bnb
        from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
        from standalone.qwen27_compact_ttt.compact_vocab import CompactVocabCodec,compact_model_vocab
        from standalone.qwen27_compact_ttt.wrapper_checkpoint import keep_multimodal_checkpoint_names
        torch.manual_seed(protocol['seed'])
        random.seed(protocol['seed'])
        torch.cuda.manual_seed_all(protocol['seed'])
        tokenizer=AutoTokenizer.from_pretrained(a.model_path,local_files_only=True)
        if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
        source_ids=json.loads((a.prepared/'compact_vocab.json').read_text())['compact_to_source']
        codec=CompactVocabCodec(tokenizer,tuple(source_ids),tokenizer.vocab_size)
        for row in rows:
            if max(row['input_ids'])>=len(codec):
                raise RuntimeError('Training row exceeds compact vocabulary')
        config=json.loads((a.model_path/'config.json').read_text())
        config['quantization_config']['bnb_4bit_compute_dtype']='bfloat16'
        config['text_config']['dtype']='bfloat16'; config['dtype']='bfloat16'
        view=a.output_dir/'model_load_view';view.mkdir()
        for asset in a.model_path.iterdir():
            if asset.is_file() and asset.name!='config.json':
                (view/asset.name).symlink_to(asset.resolve())
        atomic_json(view/'config.json',config)
        source=a.output_dir/'source';source.mkdir()
        code=Path(__file__).parent
        result['source_hashes']={}
        for name in ('run_nvarc_pretrain.py','nvarc_pretraining.py','compact_vocab.py',
                     'wrapper_checkpoint.py','protocol.py','extended_protocol.py',
                     'run_smoke.py'):
            file=code/name
            result['source_hashes'][name]=sha256(file)
            shutil.copy2(file,source/name)
        for name in ('qwen38_light_ttt_airv.py','arc_tools.py'):
            file=ROOT/'src/modules'/name
            result['source_hashes']['dependency_'+name]=sha256(file)
            shutil.copy2(file,source/('dependency_'+name))
        result['package_versions']={name:importlib.metadata.version(name)
            for name in ('torch','transformers','unsloth','peft','bitsandbytes')}
        result['compact_vocab_size']=len(codec)
        result['status']='loading'
        atomic_json(result_path,result)
        tick=time.perf_counter()
        with keep_multimodal_checkpoint_names():
            model,_=FastModel.from_pretrained(model_name=str(view),max_seq_length=4096,
                dtype=torch.bfloat16,load_in_4bit=True,device_map={'':0},
                use_gradient_checkpointing='unsloth',local_files_only=True,
                use_exact_model_name=True,trust_remote_code=False,
                auto_model=Qwen3_5ForConditionalGeneration)
        torch.cuda.synchronize()
        result['model_load_seconds']=time.perf_counter()-tick
        quant=[m for m in model.modules() if isinstance(m,bnb.nn.Linear4bit)]
        if len(quant)!=352 or any(m.weight.quant_state is None for m in quant):
            raise RuntimeError('NF4 checkpoint did not load correctly')
        if any('float16' in str(m.compute_dtype) and 'bfloat16' not in str(m.compute_dtype)
               for m in quant):
            raise RuntimeError('NF4 compute reverted to FP16')
        result['load_peak_gib']=torch.cuda.max_memory_allocated()/2**30
        result['vocabulary_surgery']=compact_model_vocab(model,codec)
        gc.collect();torch.cuda.empty_cache()
        result['after_compaction_gib']=torch.cuda.memory_allocated()/2**30
        model=FastModel.get_peft_model(model,r=8,lora_alpha=16,lora_dropout=0,bias='none',
            finetune_vision_layers=False,finetune_language_layers=True,
            finetune_attention_modules=True,finetune_mlp_modules=True,
            modules_to_save=['embed_tokens','lm_head'],
            use_gradient_checkpointing='unsloth',random_state=protocol['seed'],
            temporary_location=str(a.output_dir/'unsloth_buffers'))
        for name,param in model.named_parameters():
            if param.requires_grad and '.modules_to_save.' in name:
                param.data=param.data.float()
        params=[p for p in model.parameters() if p.requires_grad]
        result['trainable_parameters']=sum(p.numel() for p in params)
        FastModel.for_training(model,use_gradient_checkpointing='unsloth')
        model.config.use_cache=False
        if hasattr(model.config,'text_config'): model.config.text_config.use_cache=False
        model.enable_input_require_grads()
        optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.0)
        torch.cuda.reset_peak_memory_stats()
        for step,row in enumerate(rows,1):
            tick=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            ids=torch.tensor([row['input_ids']],device='cuda:0')
            labels=torch.tensor([row['labels']],device='cuda:0')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=model(input_ids=ids,attention_mask=torch.ones_like(ids),
                             labels=labels,use_cache=False)
            loss=output.loss
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at step {step}')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            if not float(norm)>0: raise RuntimeError(f'Zero gradient at step {step}')
            optimizer.step();torch.cuda.synchronize()
            receipt={'step':step,'puzzle_root':row['puzzle_root'],
                'dataset_index':row['dataset_index'],'sequence_tokens':len(row['input_ids']),
                'supervised_tokens':sum(v!=-100 for v in row['labels']),
                'loss':float(loss.detach()),'grad_norm':float(norm),
                'seconds':time.perf_counter()-tick,
                'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30}
            result['steps'].append(receipt)
            result['status']='training'
            atomic_json(result_path,result)
            print(json.dumps({k:receipt[k] for k in ('step','sequence_tokens','loss',
                  'seconds','peak_memory_gib')}),flush=True)
            del output,loss,ids,labels
        optimizer.zero_grad(set_to_none=True)
        result['training_peak_gib']=max(x['peak_memory_gib'] for x in result['steps'])
        torch.save({'optimizer':optimizer.state_dict(),'step':500},a.output_dir/'optimizer.pt')
        result['optimizer_sha256']=sha256(a.output_dir/'optimizer.pt')
        del optimizer
        gc.collect();torch.cuda.empty_cache()
        model.save_pretrained(a.output_dir/'adapter',safe_serialization=True,
                              save_embedding_layers=True)
        result['adapter_files']={p.name:sha256(p) for p in (a.output_dir/'adapter').glob('*')
                                  if p.is_file()}
        result['status']='complete'
        result['total_seconds']=time.perf_counter()-started
        atomic_json(result_path,result)
        (a.output_dir/'COMPLETE').write_text(sha256(result_path)+'\n')
        print(json.dumps({'status':'complete','seconds':result['total_seconds'],
                          'train_peak_gib':result['training_peak_gib']}),flush=True)
    except BaseException as exc:
        result['status']='failed';result['error']=repr(exc)
        result['traceback']=traceback.format_exc()
        result['total_seconds']=time.perf_counter()-started
        atomic_json(result_path,result)
        raise


if __name__=='__main__': main()
