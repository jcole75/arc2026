"""Offline context-size diagnostic; does not resend requests or read labels."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True,trust_remote_code=False)
    rows=[]
    for name in ('base-r0','adapter-u7-r0','adapter-u14-r0'):
        for error in sorted((args.root/name/'evaluation').glob('*/step-*/error.json')):
            if 'HTTP Error 400' not in json.loads(error.read_text())['error']:continue
            request=json.loads((error.parent/'request.body').read_text())
            tokens=tokenizer.apply_chat_template(request['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,**request['chat_template_kwargs'])
            if not isinstance(tokens,list) or not tokens or any(not isinstance(t,int) for t in tokens):
                raise ValueError('tokenizer did not return a flat token ID list')
            rows.append({'arm':name,'request':str(error.parent/'request.body'),'prompt_tokens':len(tokens),
                         'max_tokens':request['max_tokens'],'configured_context':16384,
                         'requested_total_exceeds_context':len(tokens)+request['max_tokens']>16384})
    report={'status':'OFFLINE_CONTEXT_DIAGNOSTIC','rows':rows,'gpu_used':False,'requests_resent':False,
            'query_labels_read':False,'limitation':'Original HTTP error bodies were not captured; reconstructed context pressure is not proof of each server rejection reason.'}
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
