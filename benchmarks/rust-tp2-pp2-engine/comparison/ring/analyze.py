"""Summarize synchronized CUPTI activity timestamps in nanoseconds."""
import csv
import gzip
import statistics
from collections import defaultdict
from pathlib import Path

def union(rows):
    spans = []
    for a, b in sorted(rows):
        if a >= b:
            continue
        if spans and a <= spans[-1][1]:
            spans[-1] = spans[-1][0], max(b, spans[-1][1])
        else:
            spans.append((a, b))
    return spans


def intersect(a, b):
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        left, right = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if left < right:
            result.append((left, right))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return result


def duration(spans):
    return sum(b - a for a, b in spans)


def percent(part, whole):
    return round(100 * duration(part) / duration(whole), 3) if duration(whole) else None


def read(mode,prefix="trace"):
    activities = defaultdict(list)
    transfers = defaultdict(list)
    with gzip.open(f'{prefix}{mode}.csv.gz', 'rt') as f:
        for kind, gpu, stream, start, end, size, dst in csv.reader(f):
            gpu, start, end, size, dst = map(int, (gpu, start, end, size, dst))
            assert end >= start > 0
            activities[gpu, kind].append((start, end))
            if kind == 'peer':
                transfers[gpu, dst].append((start, end, size))
    return {k:union(v) for k,v in activities.items()}, transfers


def profile(mode,phase="decode",prefix="trace"):
    activities, transfers = read(mode,prefix)
    assert len(transfers) == 2, (transfers.keys(), activities.keys())
    for (src,dst), spans in sorted(transfers.items()):
        spans.sort()
        decode = [(a,b) for a,b,size in spans if size == 5120 * 2 * (96 // (mode or 2))]
        assert len(decode) == 23 * (mode or 2), len(decode)
        # Trim the fill/drain and two decode iterations at each edge.
        trim = 2 * (mode or 2)
        window = [(decode[trim][0], decode[-trim][0])]
        if phase=="prefill":
            prefill=[(a,b) for a,b,size in spans if size==1024*10240]
            assert len(prefill)==12
            window=[(prefill[1][0],prefill[-1][0])]
        def get(gpu, kind):
            return intersect(window, activities.get((gpu, kind), []))
        sender = get(src, 'kernel')
        receiver = get(dst, 'kernel')
        peer = get(src, 'peer')
        ingress = get(src, 'copy1')
        egress = get(dst, 'copy2')
        both = intersect(sender, receiver)
        triple = intersect(peer, both)
        quad = intersect(triple, ingress)
        assert sender and receiver and peer and ingress and egress
        yield [mode,phase,src,dst,round(duration(window)/1e6,3),
               percent(sender,window),percent(receiver,window),percent(both,window),
               percent(intersect(ingress,sender),ingress),
               percent(intersect(egress,receiver),egress),
               percent(intersect(peer,sender),peer),percent(intersect(peer,receiver),peer),
               percent(triple,peer),percent(peer,window),round(duration(quad)/1e3,3),
               len(intersecting_transfers(peer,quad)),
               round(duration(peer)/len(peer)/1e3,3),
               round(duration(ingress)/len(peer)/1e3,3),
               round(duration(egress)/len(peer)/1e3,3)]


def intersecting_transfers(peer, quad):
    return [(a,b) for a,b in peer if any(a<y and x<b for x,y in quad)]


def summarize(source="paired.csv"):
    data = defaultdict(list)
    with open(source) as f:
        for row in csv.DictReader(f):
            data[int(row['concurrency']),int(row['slots']),row['ring'],row['merge']].append(row)
    for (c,slots,ring,merge), trials in sorted(data.items()):
        def median(field, rows=trials):
            return statistics.median(float(r[field]) for r in rows)
        speed = median('output_tok_s')
        ref = median('output_tok_s',data[c,2,'false','false'])
        control = median('output_tok_s',data[c,slots,'false','false'])
        yield [c,slots,ring,merge,speed,round(100*(speed/ref-1),2),
               round(100*(speed/control-1),2),median('ttft_ms'),median('tpot_ms'),
               max(int(r['different_from_depth']) for r in trials)]


if __name__ == '__main__':
    if Path('trace4.csv.gz').exists():
        with open('activity-summary.csv','w') as f:
            out=csv.writer(f,lineterminator='\n')
            out.writerow('mode,phase,src,dst,ms,src_kernel_pct,dst_kernel_pct,both_pct,input_hidden_pct,output_hidden_pct,peer_src_pct,peer_dst_pct,peer_both_pct,peer_share_pct,four_way_us,four_way_copies,peer_us_per_step,input_us_per_step,output_us_per_step'.split(','))
            for mode in [0,2,4]:
                for phase in ["prefill","decode"]:
                    out.writerows(profile(mode,phase))
            if Path("shift4.csv.gz").exists():
                for mode in [2,4]:
                    for phase in ["prefill","decode"]:
                        for row in profile(mode,phase,"shift"):
                            row[0]=f"shift{mode}"
                            out.writerow(row)
    for source,target in [("paired","summary"),("shift","shift-summary"),("prefill","prefill-summary")]:
        if not Path(source+".csv").exists():
            continue
        with open(target+".csv","w") as f:
            out=csv.writer(f,lineterminator='\n')
            out.writerow('concurrency,slots,ring,merge,tok_s,vs_original_pct,vs_same_slots_pct,ttft_ms,tpot_ms,different_from_depth'.split(','))
            out.writerows(summarize(source+".csv"))
