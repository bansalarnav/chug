"""Intersect TP4 reductions or TP2 activation pulls with compute on each GPU.

Use unions, including both peer-copy activity (on the issuing GPU) and
collective kernels. The latter include device-side waits for slower peers.
TP2 pulls are issued by the destination. Ignore copies between PP stages.
A fused remote read and norm is compute with embedded communication. Count
its duration separately, since it cannot be split into wire and arithmetic.
This is temporal concurrency, not necessarily saved critical-path time.
"""
import csv
import gzip
import sys
from bisect import bisect_right
from collections import defaultdict
from activity import group


def union(events):
    merged = []
    for start, end in sorted(events):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start,end])
    return merged


def common(a,b):
    left = right = duration = 0
    while left < len(a) and right < len(b):
        start, end = a[left]
        other, finish = b[right]
        duration += max(0,min(end,finish)-max(start,other))
        if end < finish:
            left += 1
        else:
            right += 1
    return duration


def summarize(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    start = [int(row['start_ns']) for row in rows]
    spans = defaultdict(list)
    with gzip.open(path + '.gz','rt') as f:
        for line in f:
            parts = line.strip().split(',',9)
            if parts[0] not in ('kernel','peer'):
                continue
            dev = int(parts[1])
            t, end = int(parts[3]),int(parts[4])
            index = bisect_right(start,t)-1
            if index < 0 or end > int(rows[index]['end_ns']):
                continue
            tp = int(rows[index]['tp'])
            if tp not in (2, 4):
                raise ValueError('expected TP4 or TP2 with contiguous TP groups')
            name = parts[-1].lower() if parts[0]=='kernel' else 'peer'
            if name == 'peer':
                dest = int(parts[6])
                if dev // tp != dest // tp:
                    continue
                if tp == 2:
                    dev = dest
                spans[index,dev,'copy'].append((t,end))
                category = 'reduce'
            elif group(name) == 'collective':
                category = 'reduce'
            else:
                category = 'compute'
            spans[index,dev,category].append((t,end))
            if group(name) == 'remote_norm':
                spans[index,dev,'fused'].append((t,end))
            if group(name) == 'projection':
                spans[index,dev,'gemm'].append((t,end))
    for i,r in enumerate(rows):
        for dev in range(int(r['tp'])*int(r['pp'])):
            comm,comp,gemm = (union(spans[i,dev,k]) for k in ['reduce','compute','gemm'])
            copies = union(spans[i,dev,'copy'])
            fused = union(spans[i,dev,'fused'])
            overlap = common(comp,comm)
            work = sum(t-s for s,t in comp)
            net = sum(t-s for s,t in comm)
            elapsed = int(r['end_ns'])-start[i]
            assert overlap <= net and work + net - overlap <= elapsed
            yield [r['mode'],r['chunk'],r['c'],r['prompt'],r['output'],dev,
                   *[round(n/1e6,5) for n in [elapsed,work,net,overlap,common(gemm,comm),net-overlap]],
                   round(100*overlap/net,3) if net else 0,
                   round(sum(t-s for s,t in copies)/1e6,5),round(common(copies,comp)/1e6,5),
                   round(sum(t-s for s,t in gemm)/1e6,5), r['tp'], r['pp'],
                   round(sum(t-s for s,t in fused)/1e6,5)]


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('mode,chunk,c,prompt,output,gpu,elapsed_ms,compute_ms,comm_ms,overlap_ms,gemm_overlap_ms,comm_alone_ms,pct_covered,dma_ms,dma_overlap_ms,gemm_ms,tp,pp,fused_norm_ms'.split(','))
    for path in sys.argv[1:]:
        out.writerows(summarize(path))
