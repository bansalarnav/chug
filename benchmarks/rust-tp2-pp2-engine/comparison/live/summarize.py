from pathlib import Path
from statistics import median
from collections import defaultdict
import csv


def aggregate(file, keys, fields, control, difference):
    groups=defaultdict(list)
    with open(file+'.csv') as f:
        for row in csv.DictReader(f):
            groups[tuple(row[key] for key in keys)].append(row)
    out=[]
    for key,rows in groups.items():
        assert len(rows)==3, (file,key,rows)
        result=dict(zip(keys,key))
        result.update({f:round(median(float(r[f]) for r in rows),3) for f in fields})
        baseline=groups[(*key[:-1],control)]
        result['delta_pct']=round(100*(result['tok_s']/median(float(r['tok_s']) for r in baseline)-1),2)
        result['max_diff']=max(int(r[difference]) for r in rows)
        if file=='tp':
            result['max_vs_local']=max(int(r['diff_local']) for r in rows)
        result['min_tok_s']=min(float(r['tok_s']) for r in rows)
        result['max_tok_s']=max(float(r['tok_s']) for r in rows)
        out.append(result)
    with open(file+'-summary.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)

if __name__=='__main__':
    for file,args in {
        'arrivals':(['load','refill'],['tok_s','ttft50_ms','ttft95_ms','latency50_ms','latency95_ms','replacements','mean_rows','max_rows'],'false','diff_cohort'),
        'tp':(['requests','mode'],['tok_s','seconds'],'dma','diff_base'),
        'tcp':(['mbps','delay_us','rows'],['tok_s','ttft50_ms','seconds'],'0','diff'),
    }.items():
        if Path(file+'.csv').exists():
            aggregate(file,*args)
