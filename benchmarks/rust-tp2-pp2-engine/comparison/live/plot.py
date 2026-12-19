from pathlib import Path
import csv,json
data={k:list(csv.DictReader(open(k+'-summary.csv'))) for k in ('arrivals','tp','tcp')}
html="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;color:var(--foreground,#1b3041);font:14px system-ui,sans-serif}main{max-width:860px;margin:auto;padding:4px}
header{display:flex;align-items:center;gap:7px;flex-wrap:wrap;justify-content:space-between;margin:7px 0}
select{background:var(--card,#fff);color:inherit;font:inherit;border-radius:5px;padding:4px 6px;border:1px solid var(--border,#cbd3dc)}
small,.legend{font-size:12px;color:var(--muted-foreground,#637184);line-height:1.45}
.legend span{display:inline-block;margin-right:14px}.legend i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:3px}
.line{display:grid;grid-template-columns:98px 1fr 59px 58px;align-items:center;gap:6px;margin:5px 0;font:12px system-ui;font-variant-numeric:tabular-nums}
.line b,.line span{text-align:right}.track{border-radius:3px;height:12px;background:var(--muted,#e9eef3);overflow:hidden}.track i{display:block;height:100%;border-radius:3px}
section{border-top:1px solid var(--border,#cbd3dc);padding-top:5px;margin:12px 0}#note{margin-top:9px}
</style><main>
<header><strong>Continuous batching · 48 requests, 16 KV rows</strong><select id="metric" aria-label="Metric">
<option value="tok_s">Output tokens/s</option><option value="ttft50_ms">Median first token · ms</option><option value="ttft95_ms">p95 first token · ms</option>
<option value="latency50_ms">Median completion · ms</option><option value="latency95_ms">p95 completion · ms</option></select></header>
<div class="legend"><span><i style="background:#8d9cac"></i>Wait for cohort</span><span><i style="background:#119686"></i>Refill as rows free up</span></div>
<div id="arrivals"></div><small>Greedy token differences vs cohort · uniform 0, mixed 26/528, staggered 50/528. Fresh and reused KV rows agreed.</small>
<section><header><strong>TP2 reduction at every layer · tokens/s</strong><select id="requests" aria-label="Concurrency"><option>96</option><option>16</option></select></header>
<div id="tp"></div><small>128 input / 32 output · local and fused agree exactly. Both differ from cuBLASLt.</small></section>
<section><header><strong>TCP pipeline · tokens/s</strong><select id="speed" aria-label="Pacing"><option value="0">Loopback</option><option value="10000">Simulated 10 Gbit/s</option><option value="1000">Simulated 1 Gbit/s</option></select></header>
<div id="tcp"></div><small>32 requests · 128 input / 16 output · two processes on one host.</small></section>
<small>Qwen3-32B BF16 · TP2+PP2 · 4 × RTX A4500 · medians of three trials. Percentages compare each variant with the gray bar in its group.</small>
</main>
<script>
const d=DATA,$=id=>document.getElementById(id);
function bars(id,groups,key='tok_s'){
 let top=Math.max(...groups.flat().map(([label,r])=>Number(r[key]))),out='';
 for(const group of groups){
  let base=Number(group[0][1][key]);
  for(let i=0;i<group.length;i++){
   const [name,r]=group[i],val=Number(r[key]),pct=100*(val/base-1);
   out+='<div class="line"><div>'+name+'</div><div class="track"><i style="width:'+100*val/top+'%;background:'+['#8d9cac','#119686','#4c83ce'][i]+'"></i></div><b>'+val.toFixed(1)+'</b><span>'+(i?(pct>0?'+':'')+pct.toFixed(1)+'%':'—')+'</span></div>';
  }
 }
 $(id).innerHTML=out;
}
function draw(){
 bars('arrivals',['uniform','mixed','staggered'].map(load=>['false','true'].map(refill=>[refill==='false'?load[0].toUpperCase()+load.slice(1):'',d.arrivals.find(r=>r.load===load&&r.refill===refill)])),$('metric').value);
 bars('tp',[[['cuBLAS','dma'],['Local','layer-local'],['Fused','layer-stream']].map(([label,mode])=>[label,d.tp.find(r=>r.mode===mode&&r.requests===$('requests').value)])]);
 bars('tcp',[[['Whole buffer','0'],['64 rows','64'],['16 rows','16']].map(([label,rows])=>[label,d.tcp.find(r=>r.rows===rows&&r.mbps===$('speed').value)])]);
}
$('speed').onchange=$('metric').onchange=$('requests').onchange=draw;draw();
</script>"""
Path('results.html').write_text(html.replace('DATA',json.dumps(data)))
