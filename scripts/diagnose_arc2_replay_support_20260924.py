#!/usr/bin/env python3
"""Read-only GPU replay diagnosis; never optimizes or substitutes probabilities."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def support_diagnostic(logits, targets, rollout):
    import torch
    values = logits.float()
    ordered, indices = values.sort(dim=-1)
    kth = ordered[:, -min(20, values.shape[1])]
    filtered = ordered.masked_fill(ordered < kth[:, None], -torch.inf)
    cumulative = filtered.softmax(-1).cumsum(-1)
    remove = cumulative <= (1 - torch.tensor(.95, dtype=torch.float32, device=values.device))
    remove[:, -1] = False
    filtered = filtered.masked_fill(remove, -torch.inf)
    restored = torch.empty_like(values).scatter(-1, indices, filtered)
    action = values.gather(-1, targets[:, None]).squeeze(-1)
    selected = restored.gather(-1, targets[:, None]).squeeze(-1)
    supported = torch.isfinite(selected)
    processed = selected - restored.logsumexp(-1)
    rank = (values > action[:, None]).sum(-1) + 1
    samples = []
    for i in (~supported).nonzero().flatten().tolist():
        top = values[i].topk(min(32, values.shape[1]))
        samples.append({'offset': i, 'target_id': int(targets[i]),
            'target_rank_strict': int(rank[i]), 'target_logit': float(action[i]),
            'kth_logit': float(kth[i]), 'kth_margin': float(action[i] - kth[i]),
            'rollout_logprob': float(rollout[i]),
            'top_ids': top.indices.cpu().tolist(), 'top_logits': top.values.cpu().tolist()})
    # Only finite positions enter drift statistics. Unsupported positions remain
    # explicit failures; no finite replacement is supplied to any training code.
    return supported, processed, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--group', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle/'rlvr'))
    from rlvr_core import MODEL, SETUP, digest, read_json, write_json
    from rlvr_harness_adaptation_update import gradient_preflight, training_runtime
    from rlvr_training_kernels import configure_kernel_environment, configure_training_kernels
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    def status(phase, **extra):
        write_json(args.output/'STATUS.json', {'phase':phase,'observed_unix':time.time(),
            'elapsed_seconds':time.monotonic()-started,'completed_updates':0,**extra})
    lock = None
    try:
        subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=args.bundle,check=True,
                       stdout=subprocess.DEVNULL)
        group = read_json(args.group)
        if digest(args.adapter/'adapter_model.safetensors') != group['identity']['policy_sha256']:
            raise ValueError('source group/adapter identity mismatch')
        episodes = group['episodes']
        if not group['valid'] or len(episodes)!=4 or any(not x['valid'] for x in episodes):
            raise ValueError('diagnosis requires the complete preserved sibling group')
        preflight = gradient_preflight(episodes, 65536)
        plan = {'mode':'replay_diagnostic','source_group':str(args.group.resolve()),
            'source_group_sha256':digest(args.group),'adapter_sha256':group['identity']['policy_sha256'],
            'bundle_sha256':digest(args.bundle/'SHA256SUMS'),'kernel_profile':'torch_segmented',
            'maximum_requests':len(preflight['requests']),'optimizer_updates_permitted':0,
            'hypothesis':'Quantify whether filtered-support rejection is numerical backend drift or a sampling mismatch.',
            'comparison_plan_unix':0,'scored_efficacy':False}
        write_json(args.output/'PLAN.json',plan)
        write_json(args.output/'PREFLIGHT.json',preflight)
        lock = (SETUP/'gpu.lock').open('a+')
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if owners:raise RuntimeError('GPU already owned: '+owners)
        write_json(args.output/'DISPATCH_RECEIPT.json',{'observed_unix':time.time(),
            'exclusive_lock':str(SETUP/'gpu.lock'),'gpu_free':True,'optimizer_updates_permitted':0})
        status('loading_replay_diagnostic')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        configure_kernel_environment('torch_segmented')
        runtime=training_runtime()
        torch.set_num_threads(4);torch.manual_seed(group['identity']['seed'])
        model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map='cuda:0',
            local_files_only=True,trust_remote_code=False)
        model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False)
        runtime['kernel_profile']=configure_training_kernels(model,'torch_segmented')
        model.eval();model.config.use_cache=False
        write_json(args.output/'RUNTIME.json',runtime)
        core=model.get_base_model();differences=[];reports=[];sampled=[]
        with torch.no_grad():
            for episode in episodes:
                for ri,req in enumerate(episode['requests']):
                    status('auditing_replay_support',episode=episode['episode_id'],request=ri,
                           completed_requests=len(reports),total_requests=len(preflight['requests']))
                    prompt=req['prompt_token_ids'];gen=req['gen_token_ids']
                    ids=torch.tensor([prompt+gen],dtype=torch.long,device='cuda')
                    hidden=core.model(input_ids=ids,use_cache=False).last_hidden_state[0]
                    states=hidden[len(prompt)-1:len(prompt)+len(gen)-1]
                    target=ids[0,len(prompt):];rollout=torch.tensor(req['gen_logprobs'],device='cuda')
                    rejected=0;local_diff=[];examples=[]
                    for offset in range(0,len(gen),128):
                        logits=core.lm_head(states[offset:offset+128]).float()
                        mask,processed,samples=support_diagnostic(logits,target[offset:offset+128],rollout[offset:offset+128])
                        local_diff.extend((processed[mask]-rollout[offset:offset+128][mask]).cpu().tolist())
                        rejected+=len(samples)
                        for row in samples:
                            row['offset']+=offset
                            if len(examples)<16:examples.append(row)
                        del logits,mask,processed
                    differences.extend(local_diff)
                    finite=torch.tensor(local_diff).abs()
                    report={'episode':episode['episode_id'],'request':ri,'sequence_tokens':len(prompt)+len(gen),
                        'generated_tokens':len(gen),'unsupported_tokens':rejected,'supported_tokens':len(local_diff),
                        'finite_mean_abs':float(finite.mean()) if len(finite) else None,
                        'finite_p99_abs':float(finite.quantile(.99)) if len(finite) else None,
                        'finite_max_abs':float(finite.max()) if len(finite) else None,'unsupported_examples':examples}
                    reports.append(report)
                    write_json(args.output/'REQUESTS.json',reports)
                    del hidden,states,ids,target,rollout
        delta=torch.tensor(differences);absolute=delta.abs()
        result={'status':'DIAGNOSED','optimizer_updates':0,'training_accepted':False,'plan':plan,
            'requests':len(reports),'tokens':sum(r['generated_tokens'] for r in reports),
            'unsupported_tokens':sum(r['unsupported_tokens'] for r in reports),
            'unsupported_requests':sum(r['unsupported_tokens']>0 for r in reports),
            'finite_mean_abs':float(absolute.mean()),'finite_p99_abs':float(absolute.quantile(.99)),
            'finite_max_abs':float(absolute.max()),'finite_max_positive':float(delta.max()),
            'finite_fraction_upper_capped':float((delta>.69314718056).float().mean()),
            'finite_fraction_abs_gt_one':float((absolute>1).float().mean()),
            'elapsed_seconds':time.monotonic()-started,'max_actual_sequence_tokens':max(r['sequence_tokens'] for r in reports)}
        write_json(args.output/'RESULT.json',result);status('completed',diagnostic_only=True)
    except BaseException as exc:
        status('failed',error=repr(exc));raise
    finally:
        write_json(args.output/'TERMINAL.json',{'finished_unix':time.time()})
        if lock:lock.close()


if __name__=='__main__':
    main()
