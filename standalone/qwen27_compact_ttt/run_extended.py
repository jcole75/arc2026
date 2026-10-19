#!/usr/bin/env python3
"""500-update pretraining followed by 128 TTT updates and AIRV32.

Only challenges are accepted. Run score.py AFTER this generator completes.
Every invocation creates a fresh receipt; there is deliberately no resume path.
"""
from __future__ import annotations
import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from standalone.qwen27_compact_ttt.protocol import (
    TASK_ID, atomic_json, sha256,
)

from standalone.qwen27_compact_ttt.extended_protocol import build_extended_rows, canonical_prediction


def configure_storage():
    volume = Path('/media/jcole75/8T')
    if not os.path.ismount(volume):
        raise RuntimeError('Required 8T volume is not mounted')
    cache = volume/'arc2026-cache/qwen27-compact-ttt'
    for name, suffix in {
        'HF_HOME':'hf', 'HF_HUB_CACHE':'hf/hub', 'HF_DATASETS_CACHE':'datasets',
        'TRANSFORMERS_CACHE':'transformers', 'TORCH_HOME':'torch', 'WANDB_DIR':'wandb',
        'KAGGLEHUB_CACHE':'kagglehub', 'TRITON_CACHE_DIR':'triton',
        'TORCHINDUCTOR_CACHE_DIR':'inductor', 'UNSLOTH_COMPILE_LOCATION':'unsloth_compiled_cache',
        'TMPDIR':'tmp',
    }.items():
        path = cache/suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['WANDB_DISABLED'] = 'true'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['UNSLOTH_COMPILE_DISABLE'] = '1'


def require_free_gpu():
    rows = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                    '--format=csv,noheader'], text=True).strip()
    if rows:
        raise RuntimeError(f'GPU is owned by other compute processes; refusing to load: {rows}')
    row = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free',
                                   '--format=csv,noheader,nounits'],text=True).strip()
    if '3090' not in row or float(row.rsplit(',',1)[1]) < 19500:
        raise RuntimeError(f'Expected free RTX3090 with at least19500MiB: {row}')
    return row


def parse_grid(text):
    from src.modules.qwen38_light_ttt_airv import normalize_grid
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == '[':
            try:
                value, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            grid = normalize_grid(value)
            if grid is not None:
                return grid
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-path', type=Path, required=True)
    ap.add_argument('--challenges', type=Path, default=ROOT/'data/arc-agi-2_training_challenges.json')
    ap.add_argument('--task-id', default=TASK_ID)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--backend', choices=['unsloth','transformers'], default='unsloth')
    ap.add_argument('--max-length', type=int, default=1024)
    ap.add_argument('--max-new-tokens', type=int, default=128)
    ap.add_argument('--learning-rate', type=float, default=1e-5)
    ap.add_argument('--seed', type=int, default=20260928)
    ap.add_argument('--expected-rows-sha256')
    args = ap.parse_args()
    configure_storage()
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.is_relative_to('/media/jcole75/8T/arc2026-runs'):
        raise ValueError('Outputs must use the mounted 8T run directory')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = {'status':'preparing', 'task_id':args.task_id, 'query_labels_visible':False,
              'optimizer_updates_requested':628, 'pretraining_updates_requested':500, 'ttt_updates_requested':128, 'backend':args.backend,
              'model_path':str(args.model_path.resolve()), 'arms':{}, 'training':[]}
    result_path = args.output_dir/'run.json'
    started = time.perf_counter()
    atomic_json(result_path,result)
    try:
        FastModel = None
        if not args.prepare_only:
            result['gpu_admission'] = require_free_gpu()
            if args.backend == 'unsloth':
                from unsloth import FastModel
        from transformers import AutoTokenizer
        from standalone.qwen27_compact_ttt.compact_vocab import build_compact_vocab, compact_model_vocab
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path),local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        challenge_all = json.loads(args.challenges.read_text())
        challenge = {args.task_id:challenge_all[args.task_id]}
        training, inference = build_extended_rows(tokenizer, challenge_all, args.task_id,
            args.max_length, args.max_new_tokens, args.seed)
        # Helper preserves all native token IDs used by fixed prompts and a
        # complete JSON-grid output alphabet. No query solutions are read.
        codec = build_compact_vocab(tokenizer, [r['input_ids'] for r in training+inference])
        codec.save(args.output_dir/'compact_vocab.json')
        for row in training+inference:
            row['input_ids'] = codec.encode_ids(row['input_ids'])
            if 'labels' in row:
                row['labels'] = codec.encode_ids(row['labels'], allow_ignore=True)
        atomic_json(args.output_dir/'challenges.json',challenge)
        atomic_json(args.output_dir/'encoded_rows.json',{'training':training,'inference':inference})
        rows_digest = sha256(args.output_dir/'encoded_rows.json')
        if args.expected_rows_sha256 and rows_digest != args.expected_rows_sha256:
            raise RuntimeError('Frozen encoded rows changed since preflight')
        protocol = {
            'schema':'qwen27-compact-pt500-ttt128-airv32-v1','task_id':args.task_id,
            'selection':'small public training task chosen for systems feasibility, not quality',
            'query_labels_visible':False,'solution_argument_supported':False,
            'settings':vars(args)|{'model_path':str(args.model_path),'challenges':str(args.challenges),'output_dir':str(args.output_dir)},
            'optimizer_updates':628, 'pretraining_updates':500, 'ttt_updates':128,
            'optimizer_boundary':'continuous AdamW moments; no reset between pretraining and TTT',
            'pretraining_max_length':384, 'encoded_rows_sha256':rows_digest,
            'pretraining_task_ids':sorted({r['task_id'] for r in training[:500]}),
            'pretraining_challenges_sha256':sha256(args.challenges),
            'augmentation':'8 dihedral transforms, background-preserving color permutations, training support order shuffle',
            'pretraining_unique_sequences':500, 'ttt_unique_sequences':128,'microbatch_size':1,'gradient_accumulation':1,
            'lora_r':8,'lora_alpha':16,'lora_dropout':0.0,
            'train_compact_embeddings_and_head':True,
            'views':list(dict.fromkeys(r['view'] for r in inference)),
            'challenge_sha256':sha256(args.output_dir/'challenges.json'),
            'source_hashes':{p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
            'package_versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','unsloth','unsloth_zoo','peft','bitsandbytes']},
            'train_lengths':[len(r['input_ids']) for r in training],
            'inference_lengths':[len(r['input_ids']) for r in inference],
            'compact_vocab_size':len(codec),
        }
        source_receipt=args.model_path/'source_receipt.json'
        if source_receipt.is_file():
            protocol['model_source']=json.loads(source_receipt.read_text())
        protocol['model_metadata_sha256']={p.name:sha256(p) for p in args.model_path.iterdir() if p.is_file() and p.suffix in {'.json','.jinja'}}
        source_dir=args.output_dir/'source'
        source_dir.mkdir()
        for source in Path(__file__).parent.glob('*.py'):
            shutil.copy2(source,source_dir/source.name)
        for dependency in ('qwen38_light_ttt_airv.py','arc_tools.py'):
            source=ROOT/'src/modules'/dependency
            name='dependency_'+dependency
            protocol['source_hashes'][name]=sha256(source)
            shutil.copy2(source,source_dir/name)
        atomic_json(args.output_dir/'protocol.json',protocol)
        result['compact_vocab_size']=len(codec)
        if args.prepare_only:
            result['status']='prepared_only'
            atomic_json(result_path,result)
            print(json.dumps(result,indent=2),flush=True)
            return
        import torch
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        print('Loading 4bit model',flush=True)
        from transformers import BitsAndBytesConfig
        source_config=json.loads((args.model_path/'config.json').read_text())
        source_config['quantization_config']['bnb_4bit_compute_dtype']='bfloat16'
        source_config['text_config']['dtype']='bfloat16'
        source_config['dtype']='bfloat16'
        load_view=args.output_dir/'model_load_view'
        load_view.mkdir()
        for asset in args.model_path.iterdir():
            if asset.is_file() and asset.name != 'config.json':
                (load_view/asset.name).symlink_to(asset.resolve())
        atomic_json(load_view/'config.json',source_config)
        result['model_load_view_config_sha256']=sha256(load_view/'config.json')
        quant_config=BitsAndBytesConfig.from_dict(source_config['quantization_config'])
        quant_config.bnb_4bit_compute_dtype=torch.bfloat16
        from standalone.qwen27_compact_ttt.wrapper_checkpoint import keep_multimodal_checkpoint_names
        with keep_multimodal_checkpoint_names():
            if FastModel is not None:
                from transformers import Qwen3_5ForConditionalGeneration
                model, _ = FastModel.from_pretrained(
                    model_name=str(load_view), max_seq_length=args.max_length,
                    dtype=torch.bfloat16, load_in_4bit=True, device_map={'':0},
                    use_gradient_checkpointing='unsloth', local_files_only=True,
                    use_exact_model_name=True, trust_remote_code=False,
                    auto_model=Qwen3_5ForConditionalGeneration,
                )
            else:
                from transformers import AutoModelForImageTextToText
                model = AutoModelForImageTextToText.from_pretrained(
                    str(load_view), dtype=torch.bfloat16, device_map={'':0},
                    quantization_config=quant_config,
                    local_files_only=True,
                )
        torch.cuda.synchronize()
        result['model_load_seconds']=time.perf_counter()-load_start
        import bitsandbytes as bnb
        quantized=[(n,m) for n,m in model.named_modules() if isinstance(m,bnb.nn.Linear4bit)]
        broken=[n for n,m in quantized if getattr(m.weight,'quant_state',None) is None]
        if not quantized or broken:
            raise RuntimeError(f'Invalid NF4 load: {len(quantized)} layers, missing quant_state: {broken[:8]}')
        result['verified_nf4_linear_layers']=len(quantized)
        result['quantized_compute_dtypes']=sorted({str(m.compute_dtype) for m in model.modules() if hasattr(m,'compute_dtype')})
        if any('float16' in value and 'bfloat16' not in value for value in result['quantized_compute_dtypes']):
            raise RuntimeError('Qwen gated-delta training must not use float16 compute')
        result['load_peak_memory_gib']=torch.cuda.max_memory_allocated()/2**30
        result['memory_before_compaction_gib']=torch.cuda.memory_allocated()/2**30
        result['vocabulary_surgery']=compact_model_vocab(model,codec)
        gc.collect()
        torch.cuda.empty_cache()
        result['memory_after_compaction_gib']=torch.cuda.memory_allocated()/2**30
        atomic_json(result_path,result)
        print(json.dumps(result['vocabulary_surgery']),flush=True)
        if FastModel is not None:
            model = FastModel.get_peft_model(
                model,r=8,lora_alpha=16,lora_dropout=0,bias='none',
                finetune_vision_layers=False,finetune_language_layers=True,
                finetune_attention_modules=True,finetune_mlp_modules=True,
                modules_to_save=['embed_tokens','lm_head'],
                use_gradient_checkpointing='unsloth', random_state=args.seed,
                temporary_location=str(args.output_dir/'unsloth_buffers'),
            )
        else:
            from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
            model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
            targets=sorted({n.rsplit('.',1)[-1] for n,m in model.named_modules()
                if isinstance(m,torch.nn.Linear) and not any(v in n for v in ['visual','vision','mtp'])
                and n.rsplit('.',1)[-1] not in ['lm_head']})
            model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,bias='none',
                target_modules=targets,modules_to_save=['embed_tokens','lm_head'],task_type='CAUSAL_LM'))
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and '.modules_to_save.' in name:
                parameter.data=parameter.data.float()
        trainable=[p for p in model.parameters() if p.requires_grad]
        result['trainable_parameters']=sum(p.numel() for p in trainable)
        result['trainable_names']=[n for n,p in model.named_parameters() if p.requires_grad]
        for module_name in ('embed_tokens','lm_head'):
            if not any(f'.{module_name}.modules_to_save.' in n for n in result['trainable_names']):
                raise RuntimeError(f'Compact {module_name} is not trainable')
        if len(training)!=628 or any(not any(v!=-100 for v in row['labels']) for row in training):
            raise RuntimeError('Expected exactly 628 supervised updates')
        if any('visual' in n or 'vision' in n for n in result['trainable_names']):
            raise RuntimeError('Vision parameters accidentally made trainable')
        device=torch.device('cuda:0')

        def run_inference(name):
            if FastModel is not None:
                FastModel.for_inference(model)
            else:
                model.gradient_checkpointing_disable()
                model.eval()
            torch.cuda.reset_peak_memory_stats()
            arm={'records':[], 'seconds':0}
            begin=time.perf_counter()
            for row in inference:
                ids=torch.tensor([row['input_ids']],device=device)
                tick=time.perf_counter()
                with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                    output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                        max_new_tokens=args.max_new_tokens,do_sample=False,use_cache=True,
                        pad_token_id=codec.pad_token_id,eos_token_id=codec.eos_token_id)
                torch.cuda.synchronize()
                tokens=output[0,ids.shape[1]:].tolist()
                raw='[['+codec.decode(tokens,tokenizer)
                arm['records'].append({k:row[k] for k in ['task_id','test_index','view']}|
                    {'prediction':parse_grid(raw),
                     'canonical_prediction':canonical_prediction(parse_grid(raw), row['geometry'], row['color_map']),
                     'geometry':row['geometry'], 'color_map':row['color_map'], 'raw':raw,'prompt_tokens':ids.shape[1],
                     'completion_tokens':len(tokens),'hit_token_cap':len(tokens)==args.max_new_tokens,
                     'seconds':time.perf_counter()-tick})
                arm['seconds']=time.perf_counter()-begin
                arm['peak_memory_gib']=torch.cuda.max_memory_allocated()/2**30
                arm['peak_reserved_gib']=torch.cuda.max_memory_reserved()/2**30
                result['arms'][name]=arm
                atomic_json(result_path,result)
                print(json.dumps({'arm':name,'view':row['view'],
                    'parsed':arm['records'][-1]['prediction'] is not None,
                    'seconds':arm['records'][-1]['seconds']}),flush=True)
                del ids,output
            return arm

        if FastModel is not None:
            FastModel.for_training(model,use_gradient_checkpointing='unsloth')
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
        model.config.use_cache=False
        if hasattr(model.config,'text_config'):
            model.config.text_config.use_cache=False
        model.enable_input_require_grads()
        torch.cuda.reset_peak_memory_stats()
        optimizer=torch.optim.AdamW(trainable,lr=args.learning_rate,weight_decay=0.0)
        for i,row in enumerate(training,1):
            tick=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            ids=torch.tensor([row['input_ids']],device=device)
            labels=torch.tensor([row['labels']],device=device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False)
                loss=output.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {i}')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True)
            if not float(norm)>0:
                raise RuntimeError('Zero gradient; adaptation did not run')
            optimizer.step()
            torch.cuda.synchronize()
            receipt={'step':i,'loss':float(loss.detach()),'grad_norm':float(norm),
                'seconds':time.perf_counter()-tick,'sequence_tokens':len(row['input_ids']),
                'supervised_tokens':sum(v != -100 for v in row['labels']),
                'heldout_train_index':row['heldout_train_index'],'view':row['view'],
                'phase':row['phase'],'phase_step':i if i <= 500 else i-500,'task_id':row['task_id'],
                'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30}
            result['training'].append(receipt)
            result['status']=row['phase']
            atomic_json(result_path,result)
            print(json.dumps(receipt),flush=True)
            del output,loss,ids,labels
            if i == 500:
                optimizer.zero_grad(set_to_none=True)
                checkpoint = args.output_dir/'pretrained_adapter'
                model.save_pretrained(checkpoint,safe_serialization=True,save_embedding_layers=True)
                torch.save({'optimizer':optimizer.state_dict(),'step':i},checkpoint/'optimizer.pt')
                result['pretrained_adapter_files']={p.name:sha256(p) for p in checkpoint.glob('*') if p.is_file()}
                result['status']='pretrained_control_inference'
                atomic_json(result_path,result)
                run_inference('pretrained500_airv32')
                if FastModel is not None:
                    FastModel.for_training(model,use_gradient_checkpointing='unsloth')
                else:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
                    model.train()
                model.config.use_cache=False
                if hasattr(model.config,'text_config'):
                    model.config.text_config.use_cache=False
                model.enable_input_require_grads()
                torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        result['training_peak_memory_gib']=max(r['peak_memory_gib'] for r in result['training'])
        result['training_peak_reserved_gib']=torch.cuda.max_memory_reserved()/2**30
        torch.save({'optimizer':optimizer.state_dict(),'step':628},args.output_dir/'final_optimizer.pt')
        result['final_optimizer_sha256']=sha256(args.output_dir/'final_optimizer.pt')
        del optimizer
        gc.collect()
        torch.cuda.empty_cache()
        model.save_pretrained(args.output_dir/'adapter',safe_serialization=True,save_embedding_layers=True)
        from safetensors import safe_open
        with safe_open(args.output_dir/'adapter/adapter_model.safetensors',framework='pt',device='cpu') as saved:
            keys=list(saved.keys())
        for module_name in ('embed_tokens','lm_head'):
            if not any(f'.{module_name}.' in key for key in keys):
                raise RuntimeError(f'Adapter omitted compact {module_name}')
        result['adapter_tensor_keys']=keys
        result['adapter_files']={p.name:sha256(p) for p in (args.output_dir/'adapter').glob('*') if p.is_file()}
        run_inference('pretrained500_ttt128_airv32')
        result['peak_memory_gib']=max(result['load_peak_memory_gib'],result['training_peak_memory_gib'],
            *(arm['peak_memory_gib'] for arm in result['arms'].values()))
        result['peak_reserved_gib']=torch.cuda.max_memory_reserved()/2**30
        result['status']='complete'
        result['total_seconds']=time.perf_counter()-started
        atomic_json(result_path,result)
        (args.output_dir/'COMPLETE').write_text(sha256(result_path)+'\n')
        print(json.dumps({'status':'complete','run':str(result_path),
                          'peak_memory_gib':result['peak_memory_gib']}),flush=True)
    except BaseException as exc:
        result['status']='failed'
        result['error']=str(exc)
        result['traceback']=traceback.format_exc()
        result['total_seconds']=time.perf_counter()-started
        atomic_json(result_path,result)
        raise

if __name__ == '__main__':
    main()
