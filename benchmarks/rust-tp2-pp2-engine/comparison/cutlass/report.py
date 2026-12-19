import csv
import json
from pathlib import Path
from statistics import median

modes = ['dma','cut-local','cut-peer','cut-local-decode','cut-decode','cut-auto']
with open('engine.csv') as f:
    raw=list(csv.DictReader(f))
rows=[]
for c in ('16','96','256'):
    for mode in modes:
        runs=[r for r in raw if r['requests']==c and r['mode']==mode]
        assert sorted(int(r['rep']) for r in runs)==[0,1,2]
        rate=[float(r['tok_s']) for r in runs]
        if mode=='dma':
            baseline=median(rate)
        row=dict(requests=c,mode=mode,tok_s=median(rate),low=min(rate),high=max(rate),
                 delta_pct=round(100*(median(rate)/baseline-1),2))
        for key in ['ttft50_ms','tpot50_ms']:
            row[key]=median(float(r[key]) for r in runs)
        for key in ['diff_base','diff_local']:
            row[key]=max(int(r[key]) for r in runs)
        rows.append(row)
with open('summary.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
with open('shapes.csv') as f:
    shapes=list(csv.DictReader(f))
html=Path('chart.html.in').read_text().replace('ENGINE_DATA',json.dumps(rows)).replace('SHAPE_DATA',json.dumps(shapes))
Path('results.html').write_text(html)
