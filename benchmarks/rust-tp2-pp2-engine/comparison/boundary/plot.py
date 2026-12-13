"""Generate a standalone interactive comparison using measured CSVs."""
import csv
import json
from pathlib import Path

def read(name):
    return list(csv.DictReader(open(name))) if Path(name).exists() else []

html="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;color:var(--foreground,#1f3144);font:14px system-ui,sans-serif}main{max-width:900px;margin:auto;padding:5px 2px}
header,nav,.legend,.line{display:flex;align-items:center;gap:8px;flex-wrap:wrap}header{justify-content:space-between;margin:5px 0 10px}
select,button{background:var(--card,#fff);color:inherit;border:1px solid var(--border,#cdd7df);font:inherit;border-radius:6px;padding:4px 7px}
small,.legend,#caption,#detail{font-size:12px;color:var(--muted-foreground,#667589);line-height:1.45}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px}
.line{display:grid;grid-template-columns:126px 1fr 48px 55px;font-size:12px;font-variant-numeric:tabular-nums;gap:7px;margin:7px 0}
.line b,.line span{text-align:right}.bar{background:var(--muted,#edf2f7);height:13px;border-radius:3px;overflow:hidden}.bar div{height:100%;border-radius:3px}
section{border-top:1px solid var(--border,#cdd7df);margin:14px 0 9px;padding-top:7px}
svg{width:100%;display:block;max-height:245px;overflow:visible}svg text{font-size:12px;fill:currentColor}circle{cursor:pointer}
#detail{min-height:34px}#caption{margin-top:10px}
</style>
<main>
<header><strong>Can earlier transfers speed up a burst?</strong><select id="point" aria-label="Topology and concurrency"></select></header>
<small>Output tokens/s · change versus original at equal concurrency</small><div id="bars"></div>
<section><header><strong>Do more slots raise the peak?</strong><nav><select id="layout" aria-label="Topology"></select><select id="axis" aria-label="Comparison"><option value="requests">Fixed requests</option><option value="rows">Fixed GEMM rows</option></select></nav></header>
<div class="legend" id="legend"></div>
<svg id="chart" viewBox="0 0 630 230" role="img" aria-label="Aggregate tokens per second by request count or compute batch size"></svg>
<div id="detail"></div>
</section>
<small>Qwen3-32B BF16 · 4 × RTX A4500 · 128 prompt + 32 output tokens · 3 trials per point. Top panel uses 1,024-token chunks. Lower panel uses 512. PP4 above 288 uses 15/17/17/15 layers. Select a point for latency and token differences.</small>
</main><script>
const data=DATA;
const $=s=>document.getElementById(s), fmt=x=>Number(x).toFixed(1);
const labels={original:'Original',async:'Async I/O',push:'Fused send',local:'Custom · local',stream:'Custom · peer',deep_control:'2× slots',deep:'2× slots · async'};
const colors={original:'#8595a7',async:'#357ac4',push:'#8564c5',local:'#be8a47',stream:'#109b82',deep_control:'#c39171',deep:'#d97740'};
const title=pp=>pp==4?'PP4':'TP2 + PP2';
const kernel=data.filter(d=>['pp4','tp2'].includes(d.run)),cap=data.filter(d=>['small2','cap4','balanced320','balanced352','only384','only288','compact384'].includes(d.run) && !(d.run==='only384' && d.requests==='192'));
for(const value of new Set(kernel.map(d=>d.pp+'-'+d.requests))){const [pp,c]=value.split('-');$('point').add(new Option(title(pp)+' · C='+c,value))}
for(const pp of new Set(cap.map(d=>d.pp).sort().reverse()))$('layout').add(new Option(title(pp),pp));
function bars(){
 const rows=kernel.filter(d=>d.pp+'-'+d.requests===$('point').value).sort((a,b)=>Object.keys(labels).indexOf(a.mode)-Object.keys(labels).indexOf(b.mode));
 const max=Math.max(...rows.map(d=>+d.tok_s));
 $('bars').innerHTML=rows.map(d=>'<div class="line" title="'+d.slots+' slots · '+d.rows+' rows · '+d.different_tokens+' positions differ from original"><div>'+labels[d.mode]+'</div><div class="bar"><div style="width:'+100*d.tok_s/max+'%;background:'+colors[d.mode]+'"></div></div><b>'+fmt(d.tok_s)+'</b><span>'+(d.mode==='original'?'—':(+d.vs_original>0?'+':'')+fmt(d.vs_original)+'%')+'</span></div>').join('');
}
function chart(){
 const key=$('axis').value,rows=cap.filter(d=>d.pp===$('layout').value),modes=['original','async','deep'];
 if(!rows.length)return;
 const xs=rows.map(r=>+r[key]),xmin=Math.min(...xs),xmax=Math.max(...xs),ymax=Math.ceil(Math.max(...rows.map(r=>+r.tok_s))/100)*100;
 const X=v=>49+554*(v-xmin)/Math.max(1,xmax-xmin),Y=v=>192-171*v/ymax;
 let svg='';
 for(let i=0;i<=4;i++){const v=ymax*i/4,y=Y(v);svg+='<path d="M49 '+y+'H606" stroke="currentColor" opacity=".14"/><text x="41" y="'+(y+4)+'" text-anchor="end">'+Math.round(v)+'</text>'}
 let last=-99;for(let x of [...new Set(xs)].sort((a,b)=>a-b)){if((X(x)-last<32 || X(xmax)-X(x)<32) && x!==xmax)continue;last=X(x);svg+='<text x="'+X(x)+'" y="210" text-anchor="middle">'+x+'</text>'}
 $('legend').innerHTML=modes.map(m=>'<span><i style="background:'+colors[m]+'"></i>'+labels[m]+' · '+rows.find(r=>r.mode===m).slots+' slots</span>').join('');
 for(let mode of modes){let points=rows.filter(r=>r.mode===mode).sort((a,b)=>a[key]-b[key]);
 svg+='<polyline fill="none" stroke="'+colors[mode]+'" stroke-width="'+(mode==='original'?4:2)+'" points="'+points.map(r=>X(r[key])+','+Y(r.tok_s)).join(' ')+'"/>';
 for(const r of points)svg+='<circle tabindex="0" data-index="'+rows.indexOf(r)+'" cx="'+X(r[key])+'" cy="'+Y(r.tok_s)+'" r="'+(mode==='original'?5:3.4)+'" fill="'+colors[mode]+'"><title>'+labels[mode]+' · '+fmt(r.tok_s)+' tok/s</title></circle>';
 }
 $('chart').innerHTML=svg;
 const show=r=>$('detail').textContent=labels[r.mode]+' · '+r.slots+' × '+r.rows+' rows · C='+r.requests+' · '+fmt(r.tok_s)+' tok/s · median request '+(r.latency_ms/1000).toFixed(2)+' s · '+r.different_tokens+' token positions differ at C='+r.requests+'.'+(r.run.startsWith('balanced')?' Layers 15/17/17/15.':'');
 for(let e of $('chart').querySelectorAll('circle'))e.onfocus=e.onpointerenter=e.onclick=()=>show(rows[e.dataset.index]);
 show(rows.reduce((a,b)=>+a.tok_s>+b.tok_s?a:b));
}
$('point').onchange=bars;$('layout').onchange=$('axis').onchange=chart;bars();chart()
</script>"""
Path('results.html').write_text(html.replace('DATA',json.dumps(read('summary.csv'))))
