#!/usr/bin/env python3
"""Cheap pseudocode solver, optionally preceded by a label-free ranking pass."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
import run_arc_pseudocode as solver

SCREEN = '''Estimate whether you can solve this ARC task with no tools or verification, using two brief pseudocode hypotheses followed by directly generated answer grids. Budget: 240 seconds, 2048 pseudocode tokens and 4096 tokens per answer call. Do not solve it now. Return only {"solve_probability":NUMBER_0_TO_1,"expected_seconds":NUMBER_1_TO_240,"likely_rule":"brief description","uncertainty":"brief reason"}. Estimate the probability that at least one of the two answers is exactly correct on a query. Judge from the displayed examples only.'''


def valid_estimate(value):
    for key, low, high in [('solve_probability', 0, 1), ('expected_seconds', 1, 240)]:
        x = value.get(key)
        if type(x) not in (float, int) or not math.isfinite(x) or not low <= x <= high:
            raise ValueError('Invalid screening estimate')
    return value


def main():
    screened = '--screen' in sys.argv
    if screened:
        sys.argv.remove('--screen')
        root = Path(sys.argv[sys.argv.index('--root')+1])
        challenges = Path(sys.argv[sys.argv.index('--challenges')+1])
        replicate = int(sys.argv[sys.argv.index('--replicate')+1])
        tasks = json.loads(challenges.read_text())
        deadline = min(time.time()+300, float((root/'GLOBAL_STARTED_UNIX').read_text())+1800)
        def estimate(item):
            tid, task = item
            begin = time.time()
            body = {'model':'qwen38-nvfp4','messages':[{'role':'user','content':solver.visible_prompt(task)+'\n\n'+SCREEN}],
                    'stream':False,'temperature':0,'seed':20260905+replicate,'max_tokens':512,
                    'chat_template_kwargs':{'enable_thinking':False}}
            body['response_format'] = {'type':'json_schema','json_schema':{'name':'difficulty','strict':True,'schema':{
                'type':'object','properties':{'solve_probability':{'type':'number','minimum':0,'maximum':1},
                'expected_seconds':{'type':'number','minimum':1,'maximum':240},'likely_rule':{'type':'string','maxLength':240},
                'uncertainty':{'type':'string','maxLength':240}},'required':['solve_probability','expected_seconds','likely_rule','uncertainty'],'additionalProperties':False}}}
            body.pop('response_format')
            body['structured_outputs'] = {'grammar': json.loads(Path(__file__).with_name('arc_pseudocode_grammars.json').read_text())['screening']}
            directory = root/'screening'/tid
            solver.write(directory/'request.json',body)
            stage = {'stage':'00_screening','model_result':{'usage':{}},'seconds':0}
            result = None
            try:
                remaining = min(60, deadline-time.time())
                if remaining < 1:
                    raise TimeoutError('Screening budget exhausted')
                req=urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req, timeout=remaining) as response:
                    payload=json.load(response)
                solver.write(directory/'response.json',payload)
                usage=payload.get('usage',{})
                stage['api_usage']=usage
                if 'prompt_tokens' in usage and 'completion_tokens' in usage:
                    stage['model_result']['usage']={'steps':1,'input_tokens':usage['prompt_tokens'],'output_tokens':usage['completion_tokens']}
                stage['content']=payload['choices'][0]['message'].get('content') or ''
                result=valid_estimate(solver.parse_object(stage['content']))
            except Exception as exc:
                stage['error']=f'{type(exc).__name__}: {exc}'
            stage['seconds']=time.time()-begin
            solver.write(directory/'estimate.json',{'estimate':result,'stage':stage})
            return tid, result, stage
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            results=list(pool.map(estimate,tasks.items()))
        if sum(r[1] is None for r in results) >= 2:
            solver.write(root/'FAILED.json', {'reason':'Repeated screening output failures; refusing a mislabeled screened run'})
            raise RuntimeError('Screening delivery gate failed')
        def cells(tid):
            t=tasks[tid]
            return sum(len(row) for pair in t['train'] for g in (pair['input'],pair['output']) for row in g)+sum(len(row) for q in t['test'] for row in q['input'])
        # Missing/malformed ratings go last, in the ordinary visible-size order.
        ordered=sorted(results,key=lambda x:(-(x[1]['solve_probability']/x[1]['expected_seconds']) if x[1] else float('inf'),cells(x[0]),x[0]))
        path=root/'SCREENING_FROZEN.json'
        solver.write(path,{'task_order':[r[0] for r in ordered], 'estimates':{r[0]:r[1] for r in results},
                          'stages':{r[0]:[r[2]] for r in results},'frozen_unix':time.time(),'labels_read':False})
        sys.argv += ['--screen-file',str(path)]
    sys.argv += ['--task-budget','240','--global-budget','1800','--hypothesis-tokens','2048','--grid-tokens','4096','--no-diversity-retry','--hypothesis-thinking-tokens','4096','--grid-thinking-tokens','2048']
    solver.main()


if __name__=='__main__':
    main()
