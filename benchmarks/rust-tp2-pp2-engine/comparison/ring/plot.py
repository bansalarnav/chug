import csv
import json
from pathlib import Path
from analyze import read, intersect, duration

def example(mode,phase):
    shifted=str(mode).startswith("shift")
    mode=int(str(mode)[-1])
    activities, transfers = read(mode,"shift" if shifted else "trace")
    src, dst = sorted(transfers)[0]
    rows=96//(mode or 2)
    copies=sorted((a,b) for a,b,n in transfers[src,dst] if n==rows*10240)
    trim=2*(mode or 2)
    copies=copies[trim:-trim]
    if phase=="prefill":
        copies=sorted((a,b) for a,b,n in transfers[src,dst] if n==1024*10240)[1:-1]
    tracks=[activities[src,'copy1'],activities[src,'kernel'],copies,activities[dst,'kernel'],activities[dst,'copy2']]
    simultaneous=intersect(intersect(tracks[1],tracks[3]),intersect(tracks[0],tracks[2]))
    # Illustrate the most overlap we saw, never a fabricated ideal schedule.
    a,b=max(copies,key=lambda span:duration(intersect([span],simultaneous)))
    lo,hi=a-15000,b+15000
    return dict(src=src,dst=dst,us=round((hi-lo)/1000,1),tracks=[
        [[round((a-lo)*100/(hi-lo),4),round((b-a)*100/(hi-lo),4)] for a,b in intersect([(lo,hi)],t)]
        for t in tracks])

data=dict(examples={str(mode)+phase:example(mode,phase) for mode in (0,2,4,"shift2","shift4") for phase in ("prefill","decode")},
          results=list(csv.DictReader(open('summary.csv'))),
          prefill=list(csv.DictReader(open('prefill-summary.csv'))) if Path('prefill-summary.csv').exists() else [],
          stats=list(csv.DictReader(open('activity-summary.csv'))))
html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;color:var(--foreground,#162839);font:14px system-ui}
main{max-width:850px;margin:auto}header,.row{display:flex;align-items:center;gap:10px;justify-content:space-between}
header{flex-wrap:wrap;margin:9px 0}select{background:var(--card,#fff);font:inherit;border-radius:6px;padding:4px;color:inherit;border:1px solid var(--border,#ccc)}
small,.muted{font-size:12px;color:var(--muted-foreground,#687787);line-height:1.45}
.row{font-size:12px;margin:5px 0;font-variant-numeric:tabular-nums}
.row span{width:124px}.row b{width:50px;text-align:right}
.track{flex:1;position:relative;background:var(--muted,#edf1f6);border-radius:3px;height:17px;overflow:hidden}
.track i{position:absolute;height:100%}section{border-top:1px solid var(--border,#ccd6de);margin-top:14px;padding-top:4px}
#caption{margin:9px 0}#timing{font-size:12px;margin:8px 0}#bars .track{height:12px}
</style><main>
<header><strong>What ran at the same time?</strong><div><select id="phase" aria-label="Phase"><option value="prefill">Prefill</option><option value="decode">Decode</option></select> <select id="mode" aria-label="Schedule"><option value="4">4 slots · 32/32</option><option value="shift4">4 slots · 33/31</option><option value="2">2 slots · 32/32</option><option value="shift2">2 slots · 33/31</option><option value="0">Original · 32/32</option></select></div></header>
<div id="timeline"></div><div id="timing"></div>
<small id="caption"></small>
<section><header><strong id="metric">Output tokens per second</strong><select id="load" aria-label="Workload"><option value="96">96 requests</option><option value="192">192 requests</option><option value="prompt">96 · prefill only</option></select></header>
<div id="bars"></div></section>
<small>Rates use 32/32 layers · Qwen3-32B BF16 · 4 × RTX A4500 · TP2 + PP2 · 128 in / 32 out (1 for prefill) · medians of 3 unprofiled bursts. The separate CUDA trace uses 96 requests and 24 output tokens.</small>
</main><script>
const data=DATA, $=id=>document.getElementById(id);
const row=(label,spans,color,value='')=>'<div class="row"><span>'+label+'</span><div class="track">'+spans.map(([x,w])=>'<i style="background:'+color+';left:'+x+'%;width:'+w+'%"></i>').join('')+'</div>'+(value?'<b>'+value+'</b>':'')+'</div>';
function update(){
 const mode=$('mode').value,phase=$('phase').value,t=data.examples[mode+phase],stats=data.stats.find(s=>s.phase===phase && s.mode===mode && Number(s.src)===t.src);
 const labels=['Host → GPU '+t.src,'Stage 1 kernels','GPU '+t.src+' → GPU '+t.dst,'Stage 2 kernels','GPU '+t.dst+' → host'];
 $('timeline').innerHTML=t.tracks.map((tr,i)=>row(labels[i],tr,['#d69539','#4d88cd','#17a489','#4d88cd','#d69539'][i])).join('');
 $('timing').textContent=t.us+' µs window around a peer copy · '+(Number(stats.four_way_copies)?'best four-way overlap':'no four-way overlap recorded');
 $('caption').textContent='During '+phase+', kernels ran on both GPUs during '+Number(stats.peer_both_pct).toFixed(1)+'% of peer transfer time. Peer transfers occupied '+Number(stats.peer_share_pct).toFixed(2)+'% of elapsed time. Both GPUs ran kernels together for '+Number(stats.both_pct).toFixed(2)+'% of the interval.';
 const prompt=$('load').value==='prompt';
 $('metric').textContent=prompt?'Prompt tokens per second':'Output tokens per second';
 const rows=prompt?data.prefill:data.results.filter(r=>r.concurrency===$('load').value);
 const max=Math.max(...rows.map(r=>Number(r.tok_s)));
 $('bars').innerHTML=rows.map(r=>row(r.merge==='true'?'4 → 2 slots · async':r.slots+' slots · '+(r.ring==='true'?'async':'original'),[[0,100*r.tok_s/max]],r.merge==='true'?'#17a489':r.ring==='true'?'#4d88cd':'#8997a7',prompt?Math.round(Number(r.tok_s)*128):Number(r.tok_s).toFixed(1))).join('');
}
$('phase').onchange=$('load').onchange=$('mode').onchange=update;update()
</script>'''
Path('timeline.html').write_text(html.replace('DATA',json.dumps(data)))
