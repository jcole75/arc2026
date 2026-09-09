"""Paired local full-FT probe: row TTT versus 50% corrected snake TTT.

Training/inference only read challenge inputs and support pairs. Test solutions
are intentionally not accepted by this runner; score saved predictions later.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.modules import giotto as g


TASK_IDS = ('task_11','task_20','task_21','task_24','task_34',
            'task_37','task_40','task_82','task_87','task_94')


def paired_items(task, settings, task_id, seed, tokenizer):
    row = g.build_giotto_ttt_items(task, settings, task_key=task_id, seed=seed)
    mixed = g.build_giotto_ttt_items(task, replace(settings,ttt_traversals=('row_by_row','snake')),
                                   task_key=task_id,seed=seed)
    assert len(mixed)==2*len(row) and row
    for index,item in enumerate(row):
        assert item==mixed[2*index]
        snake=mixed[2*index+1]
        assert item['prompt_task']==snake['prompt_task']
        assert item['target_grid']==snake['target_grid']
        ids=tokenizer(snake['target'])['input_ids']
        assert g.parse_candidate_token_ids(tokenizer,ids,'snake',settings.serialization_format)==snake['target_grid']
    return row,mixed[1::2]


def atomic_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--challenges',type=Path,default=Path('data/arc-agi-1-5_eval_set_100_hard_challenges.json'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'predictions.jsonl').exists():
        raise RuntimeError('Use a fresh output directory; never silently append a rerun')
    torch.set_num_threads(4)
    settings=g.GiottoSettings(enabled=True,max_input_length=4096,max_target_length=1000,
        max_generation_length=1000,ttt_use_all_d4=True,ttt_color_permutations=2,
        ttt_demo_reorders=2,ttt_max_support_pairs=1,ttt_traversals=('row_by_row',),
        generation_num_views=4,generation_beam_size=3,inference_max_support_pairs=1,
        scoring_use_d4=True,scoring_traversals=('row_by_row',),scoring_candidate_limit=4)
    source=json.loads(args.challenges.read_text())
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    panel=[]
    for task_id in TASK_IDS:
        raw=source[task_id]
        assert len(raw['test'])==1
        task={'train':raw['train'],'test':[{'input':raw['test'][0]['input']}]}
        row,snake=paired_items(task,settings,task_id,args.seed,tokenizer)
        assert len(row)%2==0
        panel.append({'task_id':task_id,'task':task,'row':row,'snake':snake,
                      'base_examples':len(row),'optimizer_steps_per_arm':len(row)})
    atomic_json(args.output/'panel.json',panel)
    protocol={'task_ids':list(TASK_IDS),'seed':args.seed,'arms':['row','row_snake'],
        'training':'full fine tuning','learning_rate':8e-4,'optimizer':'AdamW',
        'weight_decay':0.0,'betas':[0.9,0.999],'epsilon':1e-8,'clip_grad_norm':1.0,
        'scheduler':'linear, no warmup','epochs_over_base_augmentations':2,
        'microbatch':2,'gradient_accumulation':1,'model_weight_dtype':'float32 during training',
        'autocast_dtype':'bfloat16','inference_weight_dtype':'bfloat16',
        'gradient_checkpointing':True,'settings':asdict(settings),
        'paired_sampling':'Same base-example order in both arms; mixed traversal alternates by (base_index + epoch), giving each base example one row and one snake exposure.',
        'arm_order':'Row first on even task indices; mixed first on odd task indices.',
        'test_solutions_used':False,'checkpoints_written':False,
        'model_path':str(args.model.resolve()),'model_sha256':'48a55bb4f2f6b8451ba8742fd1c886cdc9b80b87ca78846cc8767c847985ba20',
        'challenges_sha256':hashlib.sha256(args.challenges.read_bytes()).hexdigest(),
        'giotto_source_sha256':hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest(),
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'torch':torch.__version__,'transformers':transformers.__version__,
        'task_steps':{p['task_id']:p['optimizer_steps_per_arm'] for p in panel}}
    atomic_json(args.output/'protocol.json',protocol)
    print('PROTOCOL',json.dumps(protocol),flush=True)
    if args.prepare_only:
        return
    os.environ['GIOTTO_SCORING_ENCODER_REUSE']='true'
    torch.manual_seed(args.seed)
    model=AutoModelForSeq2SeqLM.from_pretrained(args.model,dtype=torch.float32,local_files_only=True)
    model.encoder.embed_tokens=model.shared
    model.decoder.embed_tokens=model.shared
    assert model.lm_head.weight.data_ptr()!=model.shared.weight.data_ptr()
    base_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
    model.to('cuda')
    print('GPU',torch.cuda.get_device_name(),flush=True)
    worker_settings={'max_input_length':4096,'max_target_length':1000,'max_generation_length':1000,
        'eval_batch_size':2,'num_beams':3,'giotto':{'enabled':True,'return_top_k':2,
        'generation':{'num_views':4,'beam_size':3,'traversal':'row_by_row','max_support_pairs':1},
        'scoring':{'use_d4':True,'traversals':['row_by_row'],'candidate_limit':4,'batch_size':1},
        'diagnostics':{'enabled':True}}}
    completed=[]
    overall_start=time.perf_counter()
    for task_index,case in enumerate(panel):
        arms=['row','row_snake'] if task_index%2==0 else ['row_snake','row']
        for arm in arms:
            key=f"{case['task_id']}:{arm}"
            atomic_json(args.output/'status.json',{'stage':'training','active':key,'completed':completed})
            model.to(dtype=torch.float32)
            model.load_state_dict(base_state,strict=True)
            model.config.use_cache=False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
            optimizer=torch.optim.AdamW(model.parameters(),lr=8e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0.0)
            steps=case['optimizer_steps_per_arm']
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:max(0.,1.-step/steps))
            step=0;losses=[];snake_seen=0;train_start=time.perf_counter()
            for epoch in range(2):
                order=list(range(case['base_examples']))
                random.Random(args.seed+epoch).shuffle(order)
                for start in range(0,len(order),2):
                    samples=[]
                    for index in order[start:start+2]:
                        use_snake=arm=='row_snake' and (index+epoch)%2==0
                        snake_seen+=int(use_snake)
                        samples.append(case['snake' if use_snake else 'row'][index])
                    # TTT prompts already carry the explicit empty-target EOS
                    # suffix. Production training tokenizes them as single
                    # sequences; pair-tokenizing here would add another EOS.
                    encoded=tokenizer([s['prompt'] for s in samples],return_tensors='pt',
                                      padding=True,truncation=True,max_length=4096)
                    encoded.pop('token_type_ids',None)
                    encoded={key:value.to('cuda') for key,value in encoded.items()}
                    labels=g._encode_target_texts(tokenizer,[s['target'] for s in samples],1000,'cuda')
                    labels[labels==tokenizer.pad_token_id]=-100
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        out=model(**encoded,labels=labels)
                        loss=out.loss
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    if not torch.isfinite(loss) or not torch.isfinite(norm):
                        raise RuntimeError(f'Non-finite training state at {key} step {step}')
                    optimizer.step();scheduler.step();step+=1
                    losses.append(float(loss.detach()))
                    del out,loss,encoded,labels,norm
                    if step%16==0 or step==steps:
                        print('TRAIN',key,f'{step}/{steps}',f'loss={losses[-1]:.5f}',
                              f'elapsed={time.perf_counter()-train_start:.1f}s',flush=True)
                        atomic_json(args.output/'status.json',{'stage':'training','active':key,'step':step,'steps':steps,'completed':completed})
            assert step==steps
            assert snake_seen==(case['base_examples'] if arm=='row_snake' else 0)
            train_seconds=time.perf_counter()-train_start
            optimizer.zero_grad(set_to_none=True)
            del scheduler,optimizer
            model.gradient_checkpointing_disable();model.eval();model.config.use_cache=True
            model.to(dtype=torch.bfloat16);gc.collect();torch.cuda.empty_cache()
            atomic_json(args.output/'status.json',{'stage':'inference','active':key,'completed':completed})
            payload=g.build_giotto_inference_payload(case['task'],settings,seed=args.seed)
            infer_start=time.perf_counter()
            result=g._run_giotto_payloads_inference(model,tokenizer,'cuda',
                {case['task_id']+'_0':payload},dict(worker_settings,giotto_log_prefix=f'[{key}] '))
            torch.cuda.synchronize()
            record={'task_id':case['task_id'],'arm':arm,'optimizer_steps':step,
                    'snake_examples_seen':snake_seen,'train_seconds':train_seconds,
                    'inference_seconds':time.perf_counter()-infer_start,
                    'train_loss_mean':sum(losses)/len(losses),'last_train_loss':losses[-1],
                    'train_losses':losses,'result':result}
            atomic_json(args.output/f"{case['task_id']}_{arm}.json",record)
            with (args.output/'predictions.jsonl').open('a') as handle:
                handle.write(json.dumps(record,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())
            completed.append(key)
            print('DONE',key,f'train={train_seconds:.1f}s',f'inference={record["inference_seconds"]:.1f}s',flush=True)
    atomic_json(args.output/'status.json',{'stage':'complete','completed':completed,
        'elapsed_seconds':time.perf_counter()-overall_start})
    print('COMPLETE',len(completed),'task-arms',flush=True)


if __name__=='__main__':
    main()
