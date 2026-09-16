#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v4'
RUN='arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v5'
OUTJ=ROOT/'docs/experiments/arcgentica_qwen38_pilot_v5_result_20260915.json'
OUTM=ROOT/'docs/experiments/arcgentica_qwen38_pilot_v5_result_20260915.md'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(run_id):
 r=ROOT/'eval_out'/run_id; score=read(r/'HOST_SCORE.json'); life=read(r/'status.json')
 rows=[]
 for p in sorted(r.glob('results/*/attempt_0.json')):
  d=read(p); usage=d.get('agent_usage') or []
  rows.append({'task_id':p.parent.name,'error':(d.get('error') or '').splitlines()[0],
   'attempt_seconds':d.get('time_taken'),'iterations':d.get('iteration'),'num_agents':d.get('num_agents_used'),
   'input_tokens':sum(x.get('input_tokens',0) for x in usage),
   'output_tokens':sum(x.get('output_tokens',0) for x in usage),
   'training_results':len(d.get('train_results') or []),'test_results':len(d.get('test_results') or [])})
 return {'run_id':run_id,'charged_seconds':life['charged_seconds'],'task_count':score['task_count'],
  'query_count':score['query_count'],'valid_outputs':score.get('valid_output_count',0),'top2_hits':score['top2_hits'],
  'input_tokens':score['input_tokens'],'output_tokens':score['output_tokens'],'total_tokens':score['total_tokens'],
  'host_score_sha256':sha(r/'HOST_SCORE.json'),'lifecycle_sha256':sha(r/'status.json'),'rows':rows}
def main():
 b=summary(BASE); v=summary(RUN)
 result={'schema':'arcgentica-qwen38-v5-result-v1','status':'sealed_negative_cap_diagnostic',
  'baseline':b,'treatment':v,
  'only_intended_solver_change':'per-invocation cap 32768 to 65536 and per-round cap 16384 to 32768; rounds remain 8',
  'finding':('Doubling both token caps produced zero valid FinalSolution outputs again. Three roots hit the 32768 per-round cap, '
             'one hit the eight-round cap, and two exhausted their remaining invocation token budgets. The treatment used 3.98x '
             'the recorded tokens and 1.56x charged time without reaching fresh-source validation.'),
  'decision':'reject_further_blind_cap_increases_trace_terminal_provider_round_and_agent_loop',
  'query_labels_deployed':False}
 OUTJ.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 lines=['# Arcgentica Qwen3.8 v5 cap diagnostic','',
  '| Run | Caps (invocation/round) | Charged sec | Recorded tokens | Valid outputs | Correct outputs |',
  '|---|---:|---:|---:|---:|---:|',
  f"| v4 | 32,768 / 16,384 | {b['charged_seconds']} | {b['total_tokens']:,} | {b['valid_outputs']} | {b['top2_hits']}/7 |",
  f"| v5 | 65,536 / 32,768 | {v['charged_seconds']} | {v['total_tokens']:,} | {v['valid_outputs']} | {v['top2_hits']}/7 |",'',
  result['finding'],'',f"Decision: `{result['decision']}`.",'',
  'The next useful Arcgentica work is a captured single-task terminal-round diagnostic. This is not an efficacy panel and query labels remain host-only.']
 OUTM.write_text('\n'.join(lines)+'\n'); print(OUTJ); print(OUTM)
if __name__=='__main__': main()
