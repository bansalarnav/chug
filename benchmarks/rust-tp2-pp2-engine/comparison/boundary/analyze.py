"""Rebuild summaries from paired fixed-burst trials. Uses the Python standard library."""
import csv
import statistics as st
import sys
from pathlib import Path
from collections import defaultdict


def read(names):
    groups = defaultdict(list)
    for name in names:
        with open(name) as f:
            for r in csv.DictReader(f):
                if r['diff_control'] not in ('','0'):
                    raise ValueError(f"control mismatch in {name}")
                groups[Path(name).stem,int(r['pp']),int(r['requests']),r['mode']].append(r)
    return groups


def summarize(groups):
    for (run,pp,c,mode), rows in groups.items():
        def median(field,sample=rows):
            return st.median(float(r[field]) for r in sample)
        base=groups[run,pp,c,'original']
        ref=groups.get((run,pp,c,dict(stream='local',push='async',deep='deep_control').get(mode,'')))
        speed=median('tok_s')
        yield dict(run=run,pp=pp,requests=c,mode=mode,slots=rows[0]['slots'],rows=rows[0]['rows'],
                   trials=len(rows),tok_s=speed,vs_original=round(100*(speed/median('tok_s',base)-1),3),
                   vs_control=round(100*(speed/median('tok_s',ref)-1),3) if ref else '',
                   ttft_ms=median('median_ttft_ms'),tpot_ms=median('median_tpot_ms'),
                   latency_ms=median('median_e2e_ms'),different_tokens=max(int(r['diff_original']) for r in rows))


def write(name,rows):
    if rows:
        with open(name,'w') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def fixed_rows(summary):
    index={(x['run'],x['requests'],x['mode']):x for x in summary}
    for r in summary:
        if r['mode']!='deep':
            continue
        run=r['run']
        c=r['requests']
        same=index[run,c,'original']
        half=index.get((run,c//2,'original'))
        if not half:
            continue
        def tokens(x):
            return Path(f"{run}-tokens/{x['requests']}-{x['mode']}.bin").read_bytes()
        diff=''
        if Path(f'{run}-tokens').is_dir():
            left,right=tokens(half),tokens(r)
            assert len(left)==c//2*32*4 and len(right)==2*len(left)
            diff=sum(left[i:i+4]!=right[i:i+4] for i in range(0,len(left),4))
        yield dict(run=run,pp=r['pp'],rows=r['rows'],requests=c,original_half=half['tok_s'],deep=r['tok_s'],
                   original_full=same['tok_s'],vs_fixed_rows_pct=round(100*(r['tok_s']/half['tok_s']-1),2),
                   vs_fixed_requests_pct=r['vs_original'],half_ms=half['latency_ms'],
                   deep_ms=r['latency_ms'],full_ms=same['latency_ms'],first_half_token_diff=diff)


if __name__=='__main__':
    names=sys.argv[1:] or [p for p in sorted(Path('.').glob('*.csv')) if p.read_text().startswith('tp,pp,requests,rep,')]
    summary=list(summarize(read(names)))
    write('summary.csv',summary)
    write('fixed-rows.csv',list(fixed_rows(summary)))
