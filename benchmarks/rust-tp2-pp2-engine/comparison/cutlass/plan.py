import csv
from statistics import median
from collections import defaultdict

samples = defaultdict(list)
for i in range(1,4):
    with open(f'sweep{i}.csv') as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[c]) for c in ('m','n','k','id'))
            samples[key].append((float(r['local_us']),float(r['peer_us'] or 0)))
assert len(samples)==18*201 and all(len(times)==3 for times in samples.values())
times = {key:tuple(map(median,zip(*runs))) for key,runs in samples.items()}
with open('plan.txt','w') as plan, open('shapes.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['m','n','k','id','lt_us','local_us','peer_us','best_local_us','best_peer_us'])
    for m,n,k,i in times:
        if i!=-1: continue
        lt=times[m,n,k,-1][0]
        variants=[times[m,n,k,j] for j in range(200)]
        # Keep the same kernel for both arms and minimize total time.
        winner=min(range(200),key=lambda j:sum(variants[j]))
        print(m,n,k,winner,file=plan)
        w.writerow([m,n,k,winner,lt,*variants[winner],*map(min,zip(*variants))])
