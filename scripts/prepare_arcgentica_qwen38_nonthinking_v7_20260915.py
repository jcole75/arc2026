#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=Path('/media/jcole75/8T/arc2026-runs/arcgentica_qwen38_nvfp4_80a900e0_terminal_capture_20260915_v6_prepared/bundle')
RUN='arcgentica_qwen38_nvfp4_80a900e0_nonthinking_20260915_v7'
DEST=Path('/media/jcole75/8T/arc2026-runs')/f'{RUN}_prepared'/'bundle'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=SRC,check=True)
 if DEST.exists(): raise FileExistsError(DEST)
 shutil.copytree(SRC,DEST,ignore=shutil.ignore_patterns('SHA256SUMS','PLAN.json','__pycache__'))
 endpoint=DEST/'agentica-server/src/inference/endpoint.py'; s=endpoint.read_text()
 marker="        return body, None\n\n    def insert_execution_result"
 replacement="        body['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}\n        return body, None\n\n    def insert_execution_result"
 if s.count(marker)!=1: raise ValueError(f'chat-completions body marker count {s.count(marker)}')
 endpoint.write_text(s.replace(marker,replacement))
 runner=(DEST/'run_remote.sh').read_text().replace('arcgentica-qwen38-model-v6','arcgentica-qwen38-model-v7').replace('arcgentica-qwen38-agent-v6','arcgentica-qwen38-agent-v7').replace('arcgentica-qwen38-v6','arcgentica-qwen38-v7').replace('arcgentica-qwen38:v6','arcgentica-qwen38:v7').replace('/lambda/nfs/east-3/arc2026-drm/runs/arcgentica_qwen38_nvfp4_80a900e0_terminal_capture_20260915_v6',f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN}')
 (DEST/'run_remote.sh').write_text(runner); (DEST/'run_remote.sh').chmod(0o755)
 old=json.loads((SRC/'PLAN.json').read_text())
 plan=old|{'schema':'arcgentica-nonthinking-interface-v1','run_id':RUN,'status':'prepared_not_dispatched_or_scored','purpose':'Same post-hoc protocol task and limits as v6; isolate explicit nonthinking generation after v6 spent the entire terminal round in reasoning with zero content.','predecessor':'arcgentica_qwen38_nvfp4_80a900e0_terminal_capture_20260915_v6','provider_change':{'chat_template_kwargs':{'enable_thinking':False}},'selection':'post-hoc protocol diagnostic only; excluded from efficacy inference'}
 (DEST/'PLAN.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 files=sorted(p for p in DEST.rglob('*') if p.is_file()); (DEST/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(DEST)}\n' for p in files))
 subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=DEST,check=True); subprocess.run(['bash','-n','run_remote.sh'],cwd=DEST,check=True)
 receipt=ROOT/'docs/experiments/arcgentica_qwen38_nonthinking_v7_preparation_20260915.json'; receipt.write_text(json.dumps(plan|{'bundle':str(DEST),'manifest_sha256':sha(DEST/'SHA256SUMS')},indent=2,sort_keys=True)+'\n'); print(receipt)
if __name__=='__main__': main()
