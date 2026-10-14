#!/usr/bin/env python3
"""Plot only the completed C19c engine-counter windows; output stays outside Git."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads((args.root/'scores/c19c_summary.json').read_text())['runs']
    recipes=[('C19c_native_bf16ple_mtp0_off4_retry','No MTP; offload 4 GiB/GPU','#2468a2'),
             ('C19c_native_bf16ple_mtp3_off6_auto','MTP-3; offload 6 GiB/GPU','#d16a27')]
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharex=True,sharey=True)
    for ax,stream in zip(axes,(8,16)):
        for name,label,color in recipes:
            counter=data[name]['windows'][f'c{stream}']
            assert counter['status']=='measured' and not counter['counter_resets']
            assert counter['seconds']>=1790
            windows=counter['five_minute_windows']
            edges=[windows[0]['start_seconds']/60]+[w['end_seconds']/60 for w in windows]
            rates=[w['generated_tok_s'] for w in windows]
            ax.stairs(rates,edges,color=color,linewidth=2.1,baseline=None,
                      label=f"{label}\n30-min mean {counter['aggregate_tok_s']:.2f} tok/s")
        ax.set_title(f'{stream} requested streams',fontsize=12)
        ax.set_xlabel('Minutes into timing window')
        ax.set_xlim(0,30)
        ax.set_ylim(0,170)
        ax.set_xticks(range(0,31,5))
        ax.set_yticks(range(0,161,40))
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='upper right',fontsize=8.5,framealpha=.93)
    axes[0].set_ylabel('Aggregate generated tokens / second')
    fig.suptitle('Flash-Next on 4 x L4: throughput at depth',fontsize=14)
    fig.text(.06,.045,'vLLM 0.30; TP4 + EP; BF16 KV; context 139,264; xhigh; cap 65,536.\n'
             'Five-minute engine-counter rates. Feasible recipes use different CPU offload; generated output may later be aborted.',
             fontsize=8.5,color='#444444')
    fig.tight_layout(rect=(0,.13,1,.92))
    output=args.root/'figures';output.mkdir(exist_ok=True)
    for suffix in ('png','svg'):
        path=output/f'c19c_throughput_depth_20261014.{suffix}'
        fig.savefig(path,dpi=180,facecolor='white')
        print(path)


if __name__=='__main__':main()
