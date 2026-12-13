"""Write an interactive, self-contained HTML plot from the summary CSV."""
import csv
import json
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
print("""<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;font:14px var(--font-sans,system-ui);color:var(--foreground,#172335)}
main{max-width:920px;margin:auto}
header,.legend,.read{display:flex;align-items:center;flex-wrap:wrap;gap:6px 16px}
header{justify-content:space-between;font-weight:650}
small,.note{font-size:12px;color:var(--muted-foreground,#778397);line-height:1.5}
.legend{margin:10px 0 18px;font-size:12px}
i{display:inline-block;width:17px;height:0;border-top:3px solid var(--c);vertical-align:middle;margin-right:6px}
svg{display:block;width:100%;height:218px;overflow:visible}
text{fill:var(--muted-foreground,#778397);font-size:11px}
.read{font:12px var(--font-mono,monospace);margin:5px 0 18px;min-height:32px}
section{border-top:1px solid var(--border,#d8dfe6);padding-top:12px}
</style></head><body><main>
<small>Qwen3-32B BF16 · 4 × RTX A4500 · TP2+PP2 · Median of three trials</small>
<div class="legend"></div>
<section><header>Output throughput <small>Concurrent requests · 128 in / 128 out · output tok/s</small></header><svg></svg><div class="read"></div></section>
<section><header>Single-request prefill <small>Prompt length · time through first token · input tok/s</small></header><svg></svg><div class="read"></div></section>
<div class="note">Select a point for values. The dashed split-stream line mostly covers the original. Rust runs in process. vLLM 0.33.0 uses local HTTP, with separate short- and long-context settings. C=240 used a fresh Rust process.</div>
</main><script>
const rows = """+json.dumps(rows)+""";
const names=['vLLM','Original','Split stream'],keys=['vllm','original','split'];
const colors=['var(--chart-3,#da882b)','var(--chart-1,#4974de)','var(--chart-2,#009f89)'];
document.querySelector('.legend').innerHTML=names.map((s,i)=>`<span><i style="--c:${colors[i]};border-top-style:${i===2?'dashed':'solid'}"></i>${s}</span>`).join('');
document.querySelectorAll('section').forEach((el,k)=>{
 const d=rows.filter(r=>r.phase===(k?'prefill':'decode')), svg=el.querySelector('svg'), read=el.querySelector('.read');
 let selected=d.length-1;
 function draw(){
 const w=svg.clientWidth, end=w-20, x=i=>46+(end-46)*(k?i/(d.length-1):(+d[i].concurrency-1)/(+d.at(-1).concurrency-1));
 const step=Math.ceil(Math.max(...d.flatMap(r=>keys.map(n=>+r[n])))/400)*100, y=v=>183-164*v/(4*step);
 let s='';
 for(let i=0;i<=4;i++)s+=`<path d="M46 ${y(step*i)}H${end}" stroke="var(--border,#d8dfe6)"/><text x="38" y="${y(step*i)+4}" text-anchor="end">${i*step}</text>`;
 d.forEach((r,i)=>{if(k||i===0||i===d.length-1||i%(w<520?4:2)===0)s+=`<text x="${x(i)}" y="201" text-anchor="middle">${k?r.input_tokens:r.concurrency}</text>`});
 s+=`<path d="M${x(selected)} 10V183" stroke="currentColor" opacity=".3"/>`;
 keys.forEach((key,j)=>{
 s+=`<polyline points="${d.map((r,i)=>x(i)+','+y(r[key])).join(' ')}" stroke="${colors[j]}" stroke-width="${j===1?4:2.3}" fill="none" stroke-dasharray="${j===2?'6 4':'none'}"/>`;
 d.forEach((r,i)=>s+=`<circle cx="${x(i)}" cy="${y(r[key])}" r="${(i===selected?5:3)+(j===1?1:0)}" fill="${colors[j]}"/>`);
 });
 svg.innerHTML=s;
 const r=d[selected], delta=+r.split_vs_original_pct;
 read.innerHTML=`<b>${k?r.input_tokens+' tokens':'C='+r.concurrency}</b>`+keys.map((n,j)=>`<span>${names[j]} ${(+r[n]).toFixed(2)}</span>`).join('')+`<b>${delta>0?'+':''}${delta.toFixed(2)}% vs original</b>`;
 svg.onpointermove=svg.onpointerdown=e=>{let p=e.clientX-svg.getBoundingClientRect().left;let i=d.reduce((a,_,b)=>Math.abs(p-x(a))<Math.abs(p-x(b))?a:b,0);if(i!==selected){selected=i;draw()}};
 }
 new ResizeObserver(draw).observe(svg);draw();
});
</script></body></html>""")
