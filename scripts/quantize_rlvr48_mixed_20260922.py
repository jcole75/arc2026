"""Calibrate merged RLVR48 with historical mixed precision layer allocation."""
import json,pathlib,time,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
root=pathlib.Path('/lambda/nfs/east-3/arc2026-drm')
source=root/'models/qwen38-rlvr48-merged-20260922'
out=root/'models/qwen38-rlvr48-mixed-nvfp4-20260922'
ref=root/'qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4'
assert (source/'MERGE_COMPLETE.json').is_file()
assert not out.exists(), 'Refuse to overwrite export'
config=json.loads((ref/'config.json').read_text())['quantization_config']
# Preserve precision allocation; this export uses min/max PTQ, not original GPTQ ordering.
for group in config['config_groups'].values():
 group.pop('format',None)
 group['weights']['actorder']=None
recipe=QuantizationModifier(config_groups=config['config_groups'],ignore=config['ignore'],kv_cache_scheme=config['kv_cache_scheme'])
print('Recipe validated',flush=True)
tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
train=json.loads((root/'runs/arc2_rlvr_setup_20260917_r1/dataset_official_v1/actor/train_challenges.json').read_text())
holdout=json.loads(pathlib.Path('/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json').read_text())
ids=sorted(set(train)-set(holdout))[:128]
assert len(ids)==128
texts=['Infer a general Python transform(grid) from these training examples.\n'+json.dumps(train[k]['train']) for k in ids]
dataset=Dataset.from_dict({'text':texts})
print('Loading merged checkpoint on GPU',flush=True)
m=AutoModelForCausalLM.from_pretrained(source,dtype=torch.bfloat16,device_map='cuda:0',local_files_only=True)
oneshot(model=m,tokenizer=tok,dataset=dataset,recipe=recipe,max_seq_length=1024,num_calibration_samples=128)
print('Saving compressed checkpoint',flush=True)
m.save_pretrained(out,save_compressed=True,max_shard_size='4GB');tok.save_pretrained(out)
(out/'QUANT_COMPLETE.json').write_text(json.dumps(dict(source=str(source),reference=str(ref),method='minmax PTQ with historical mixed FP8/NVFP4 layer allocation; not identical original quantization algorithm',calibration_task_ids=ids,calibration_max_seq_length=1024,holdout_ids_excluded=True,completed_unix=time.time()),indent=2))
