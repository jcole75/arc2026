"""CPU-only PEFT merge; preserve input checkpoints and record provenance."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,pathlib,time,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
root=pathlib.Path('/lambda/nfs/east-3/arc2026-drm')
base=root/'models/Qwen3.8-27B-1d4bf0f2-20260829'
adapter=root/'runs/arc2_rlvr_harness_dense_r22_20260921/work/campaign/update_048/policy_adapter'
out=root/'models/qwen38-rlvr48-merged-20260922'
assert not (out/'MERGE_COMPLETE.json').exists()
out.mkdir(exist_ok=True)
torch.set_num_threads(8)
print('Loading BF16 base on CPU',flush=True)
m=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,device_map='cpu',local_files_only=True)
print('Loading adapter',flush=True)
m=PeftModel.from_pretrained(m,adapter,is_trainable=False)
count=sum(1 for n,p in m.named_parameters() if 'lora_' in n)
assert count>0
print('Merging',count,'adapter tensors',flush=True)
m=m.merge_and_unload(safe_merge=True)
assert not any('lora_' in n for n,p in m.named_parameters())
print('Saving merged checkpoint',flush=True)
m.save_pretrained(out,safe_serialization=True,max_shard_size='4GB')
AutoTokenizer.from_pretrained(root/'runs/arc2_rlvr_setup_20260917_r1/reference-tokenizer',local_files_only=True).save_pretrained(out)
receipt=dict(base=str(base),adapter=str(adapter),adapter_sha256=hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest(),merged_adapter_tensors=count,completed_unix=time.time(),dtype='bfloat16',device='cpu',safe_merge=True)
(out/'MERGE_COMPLETE.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt),flush=True)
