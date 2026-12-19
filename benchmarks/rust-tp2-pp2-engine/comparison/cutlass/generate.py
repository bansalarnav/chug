"""Generate small parallel translation units for SM86. IDs index configs.csv."""
from pathlib import Path
import csv

shapes = [
    (32, 64, 32, 32), (32, 128, 32, 32), (32, 128, 32, 64),
    (32, 256, 32, 64), (64, 32, 32, 32), (64, 64, 32, 32),
    (64, 64, 32, 64), (64, 64, 64, 32), (64, 128, 32, 64),
    (64, 128, 64, 32), (64, 128, 32, 32), (64, 256, 32, 64),
    (128, 32, 32, 32), (128, 64, 64, 32), (128, 64, 32, 64),
    (128, 64, 32, 32), (128, 128, 64, 64), (128, 128, 32, 64),
    (128, 128, 64, 32), (128, 256, 64, 64),
]
configs = [(m,n,32,wm,wn,s) for m,n,wm,wn in shapes for s in (3,4)]
out = Path('.dist/tp')
out.mkdir(exist_ok=True)
with open('comparison/cutlass/configs.csv','w') as f:
    w = csv.writer(f,lineterminator='\n')
    w.writerow(['id','M','N','K','warpM','warpN','stages','swizzle'])
    for i,c in enumerate(configs):
        for j in range(5):
            w.writerow([5*i+j,*c,1<<j])
head = '#include "cuda/tp_cutlass.cuh"\n'
main = head
for i in range(10):
    sig = f'int group{i}(tp::Args a,int id)'
    main += sig+';\n'
    code = head+sig+'{switch(id){\n'
    for j in range(i*4,i*4+4):
        code += f'case {j}: return tp::launch<{",".join(map(str,configs[j]))}>(a);\n'
    (out/f'group{i}.cu').write_text(code+'default:return -1;}}\n')
main += '''extern "C" int tp_project(cudaStream_t stream,void*x,void*w,void*out,void*peer,int m,int n,int k,int id){
    if(id<0 || id>=200 || n%8 || k%8 || m<=0 || n<=0 || k<=0) return -1;
    tp::Args a{stream,(tp::B*)x,(tp::B*)w,(tp::B*)out,(tp::B*)peer,m,n,k,id%5};
    switch(id/20){
'''
for i in range(10):
    main += f'case {i}: return group{i}(a,id/5);\n'
(out/'main.cu').write_text(main+'default:return -1;}}\n')
