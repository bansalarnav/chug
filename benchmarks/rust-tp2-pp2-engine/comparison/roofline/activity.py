"""Summarize CUPTI activity into rank-local elapsed time by phase.

Usage: python3 activity.py /path/to/base-*.csv > profile.csv
Pass driver summaries with corresponding .csv.gz activity files beside them.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import sys
from model import HERE, Model

KINDS = ['projection','head','attention','qk','mlp','collective','remote_norm',
         'residual','sampling','other','handoff','host_copies','uncovered']


def group(name):
    if 'gemm' in name or 'gemv' in name or 'cublas' in name or 'cutlass' in name:
        return 'projection'
    if 'flash' in name or 'gqa' in name or 'decode' in name:
        return 'attention'
    if 'qk_norm' in name:
        return 'qk'
    if 'swiglu' in name:
        return 'mlp'
    if 'barrier' in name or 'nccl' in name or 'pair_sum' in name or 'tp4_' in name:
        return 'collective'
    if 'p2p' in name:
        return 'remote_norm'
    if 'norm' in name or 'add_inplace' in name:
        return 'residual'
    if 'gather' in name or 'argmax' in name:
        return 'sampling'
    if name == 'peer':
        return 'handoff'
    if name.startswith('copy'):
        return 'host_copies'
    return 'other'


def summarize(summary, model=None):
    model = model or Model.load()
    with open(summary) as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    starts = [int(r['start_ns']) for r in rows]
    with gzip.open(summary + '.gz', 'rt') as f:
        for line in f:
            a = line.strip().split(',',9)
            t0,t1 = int(a[3]),int(a[4])
            run = bisect_right(starts,t0)-1
            if run < 0 or t0 >= int(rows[run]['end_ns']):
                continue
            name = a[9].lower() if a[0]=='kernel' else a[0]
            groups[run,int(a[1])].append((t0,t1,name))

    for run,r in enumerate(rows):
        tp, pp, c, out = (int(r[x]) for x in ('tp','pp','c','output'))
        slots = min(pp,c)
        decode_passes = (out-1)*slots
        for gpu in range(tp*pp):
            events = sorted(groups[run,gpu])
            # Locate each rank's first decode GEMM via its QK scatter marker.
            marks = [i for i,e in enumerate(events) if 'qk_norm' in e[2]]
            if model.num_hidden_layers % pp:
                raise ValueError("expected equal numbers of layers per stage")
            layers = model.num_hidden_layers // pp
            assert len(marks)%layers == 0 and len(marks)//layers > decode_passes
            first = len(events)
            if decode_passes:
                q = marks[-decode_passes*layers]
                first = max(i for i in range(q) if events[i][2].startswith(
                    'embed_lookup' if gpu < tp else 'rmsnorm_n'))
            for phase,part,passes in [
                ('prefill',events[:first],len(marks)//layers-decode_passes),
                ('decode',events[first:],decode_passes)]:
                if not passes: continue
                # Only count the union. Attribute time covered by a concurrent
                # memcpy to its first activity; report full DMA separately.
                cost = Counter()
                end = part[0][0]
                dma = 0
                names = [group(e[2]) for e in part]
                for i,n in enumerate(names):
                    if n != 'sampling' or 'argmax' not in part[i][2]: continue
                    # The final one or more consecutive GEMM kernels compute logits.
                    j = i-1
                    while j >= 0 and names[j] in ('host_copies','projection'):
                        if names[j] == 'projection': names[j] = 'head'
                        j -= 1
                for (t0,t1,name),kind in zip(part,names):
                    if kind == 'handoff': dma += t1-t0
                    cost['uncovered'] += max(0,t0-end)
                    cost[kind] += max(0,t1-max(end,t0))
                    end = max(end,t1)
                assert end-part[0][0] == sum(cost.values())
                yield [tp,pp,c,r['prompt'],out,r['mode'],phase,gpu,passes,
                       *[round(v/1e6,5) for v in [sum(cost.values()),dma,*[cost[k] for k in KINDS]]]]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+")
    parser.add_argument("--config", default=HERE/'config.json')
    args = parser.parse_args()
    model = Model.load(args.config)
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['tp','pp','c','prompt','output','mode','phase','gpu','passes','span_ms',
                     'dma_ms',*[k+'_ms' for k in KINDS]])
    for f in args.summaries:
        writer.writerows(summarize(f,model))
