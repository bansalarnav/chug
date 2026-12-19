"""Account for baseline rank-local time using a CUPTI phase summary.

Each projection pass streams that stage's weights once. The values below are
useful rates, independent of additional traffic due to temporary buffers,
padding, cache misses or repeated loads. Only use original unpaired bursts
with whole prompts, equal stages, and an integral number of decode rounds.
"""
import argparse
import csv
import sys
from pathlib import Path
from model import HERE, Links, Model, Roof, Step, measured


def budget(row, model):
    t, p, c, n, out, rank, passes = (
        int(row[k]) for k in ('tp','pp','c','prompt','output','gpu','passes')
    )
    stage = rank // t
    calibrated = Roof(model,t,p,*measured(),Links.load())
    prefill = row['phase']=='prefill'
    if (row['mode'] not in ['dma','base'] or passes<1 or not 0<=rank<t*p
            or row['phase'] not in ('prefill','decode')):
        raise ValueError('expected a baseline phase with equal stages')
    if prefill:
        total_rows = c*n
        samples = c
        contexts = c*n*(n+1)//2
        kv = total_rows
    else:
        if passes!=min(p,c)*(out-1):
            raise ValueError('unexpected decode pass count')
        total_rows = samples = c*(out-1)
        contexts = kv = total_rows*(2*n+out)//2
    s = Step(total_rows,samples,contexts,kv)
    # FLOPs and KV already sum across all passes. Static weights must
    # be charged on each pass. The head runs only on the final stage.
    layer,attention,head = calibrated.components(s, stage==p-1,stage)
    def limit(op, reads=1):
        return 1e3*max(op[0]*reads/calibrated.bandwidth,op[1]/calibrated.dense)
    def ms(key):
        return float(row[key+'_ms'])
    gemm = ms('projection')
    collective = ms('collective')+ms('remote_norm')
    other = ms('span')-gemm-ms('head')-ms('attention')-collective
    # Remote fused norm on TP2 includes arithmetic. Synchronization inside
    # a kernel is included. Neither is a direct wire-time measurement.
    comm = 1e3*calibrated.communication(s,stage)
    values = {
        'tp':t,'pp':p,'c':c,'prompt':n,'output':out,'phase':row['phase'],'gpu':rank,
        'rows':total_rows,'passes':passes,
        'phase_ms':ms('span'),
        'projection_ms':gemm,
        'projection_floor_ms':limit(layer,passes),
        'projection_TFs':layer[1]/gemm/1e9,
        'weight_GBs':layer[0]*passes/gemm/1e6,
        'head_ms':ms('head'),'head_floor_ms':limit(head,passes),
        'attn_ms':ms('attention'),'attn_floor_ms':limit(attention),
        'collective_and_remote_norm_ms':collective,'wire_floor_ms':comm,
        'other_ms':other,'uncovered_ms':ms('uncovered'),
        'dma_ms':ms('dma'),
    }
    return {k:round(v,5) if isinstance(v,float) else v for k,v in values.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=HERE/'config.json')
    parser.add_argument('--input',type=Path,default=HERE/'profile.csv')
    args=parser.parse_args()
    model=Model.load(args.config)
    with args.input.open() as f:
        rows=[budget(row,model) for row in csv.DictReader(f)]
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__=='__main__':
    main()
