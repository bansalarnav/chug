"""Compare a single full-batch GEMM + residual using DMA or peer stores."""
import ctypes as c
from statistics import median

# Reuse the tested C ABI and primary contexts, including peer enablement.
from check import Args, call, contexts, driver, lib, ptr

def allocate(d, size):
    call(driver.cuCtxSetCurrent, contexts[d])
    p=ptr()
    call(driver.cuMemAlloc_v2,c.byref(p),size)
    call(driver.cuMemsetD16_v2,p,0x3d00,size//2)
    return p

def event():
    e=ptr()
    call(driver.cuEventCreate,c.byref(e),0)
    return e

print("src,dst,rows,mode,median_us")
for src,dst in [(0,1),(1,2),(2,3)]:
    k,n,max_m=25600,5120,1024
    remote=allocate(dst,max_m*n*2)
    x,w,r,partial,local=[allocate(src,z*2) for z in (max_m*k,n*k,max_m*n,max_m*n,max_m*n)]
    stream=ptr()
    call(driver.cuStreamCreate, c.byref(stream),1)
    begin,end=event(),event()
    for m in (24,48,64,96,512,1024):
        a=Args(x,w,r,partial,local,None,None,None,None,m,n,k)
        times={mode:[] for mode in ("local","dma","remote","copy")}
        for rep in range(6):
            for mode in (list(times)[::(-1 if rep%2 else 1)]):
                a.out=remote if mode=="remote" else local
                call(driver.cuEventRecord,begin,stream)
                for _ in range(8):
                    if mode!="copy":
                        call(lib.chug_boundary,stream,a,1)
                    if mode in ("dma","copy"):
                        call(driver.cuMemcpyPeerAsync,remote,contexts[dst],local,contexts[src],m*n*2,stream)
                call(driver.cuEventRecord,end,stream)
                call(driver.cuEventSynchronize,end)
                ms=c.c_float()
                call(driver.cuEventElapsedTime,c.byref(ms),begin,end)
                if rep: times[mode].append(ms.value*1000/8)
        for mode,measures in times.items():
            print(f"{src},{dst},{m},{mode},{median(measures):.3f}",flush=True)
