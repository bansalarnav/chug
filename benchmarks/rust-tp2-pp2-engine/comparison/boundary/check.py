"""Exact integer-valued BF16 smoke test including partial row tiles and atomic reuse."""
import ctypes as c
import random
import struct

driver = c.CDLL("libcuda.so.1")
lib = c.CDLL("./libchug_cuda.so")
ptr = c.c_void_p


class Args(c.Structure):
    _fields_ = [(n, ptr) for n in "x w residual partial out peer_partial peer_residual peer_out arrivals".split()] + [(n, c.c_int) for n in "mnk"]


lib.chug_boundary.argtypes = [ptr, Args, c.c_int]


def call(f, *args):
    status = f(*args)
    if status:
        raise RuntimeError(f.__name__, status)


def pack(values):
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def upload(values):
    data = pack(values)
    p = ptr()
    call(driver.cuMemAlloc_v2, c.byref(p), len(data))
    call(driver.cuMemcpyHtoD_v2, p, data, len(data))
    return p


def check(address, expected):
    raw = pack(expected)
    actual = c.create_string_buffer(len(raw))
    call(driver.cuMemcpyDtoH_v2, actual, ptr(address), len(raw))
    if actual.raw != raw:
        i = next(i for i, (x,y) in enumerate(zip(actual.raw,raw)) if x!=y)//2
        raise AssertionError((i,expected[i],struct.unpack("<f",b"\0\0"+actual.raw[2*i:2*i+2])[0]))


call(driver.cuInit, 0)
contexts = [ptr() for _ in range(4)]
for d, ctx in enumerate(contexts):
    call(driver.cuDevicePrimaryCtxRetain, c.byref(ctx), d)
for d, ctx in enumerate(contexts):
    call(driver.cuCtxSetCurrent, ctx)
    for target in contexts:
        if target is not ctx:
            call(driver.cuCtxEnablePeerAccess, target, 0)
assert lib.chug_native_atomics(1,0)
if __name__ == "__main__":
    rng = random.Random(48)
    for m, n, k in [(1,64,32), (24,128,96), (65,128,128), (128,192,256)]:
        def data(size):
            return [rng.randint(-1,1) for _ in range(size)]
        cases, dots, residuals = [], [], []
        for d in range(2):
            x,w,r = data(m*k),data(n*k),data(m*n)
            dots.append([sum(a*b for a,b in zip(x[i:i+k],w[j:j+k])) for i in range(0,m*k,k) for j in range(0,n*k,k)])
            residuals.append(r)
            call(driver.cuCtxSetCurrent, contexts[d+2])
            out = upload([0]*(m*n))
            call(driver.cuCtxSetCurrent, contexts[d])
            if d==0:
                flags = upload([0]*(2*((m+63)//64)*(n//64)))
            a = Args(upload(x),upload(w),upload(r),upload([0]*(m*n)),out,None,None,None,flags,m,n,k)
            cases.append(a)
            for mode in (0,1,3):
                call(lib.chug_boundary, None, a, mode)
                call(driver.cuCtxSynchronize)
                if mode==0:
                    check(a.partial, dots[d])
                else:
                    call(driver.cuCtxSetCurrent, contexts[d+2])
                    check(a.out,[u+v for u,v in zip(dots[d],r)])
                    call(driver.cuCtxSetCurrent, contexts[d])
        for t in range(8):
            for d in (t%2,1-t%2):
                a,b = cases[d],cases[1-d]
                a.peer_partial,a.peer_residual,a.peer_out = b.partial,b.residual,b.out
                call(driver.cuCtxSetCurrent, contexts[d])
                call(lib.chug_boundary, None, a, 2)
            for d in range(2):
                call(driver.cuCtxSetCurrent, contexts[d])
                call(driver.cuCtxSynchronize)
            for d in range(2):
                call(driver.cuCtxSetCurrent, contexts[d+2])
                check(cases[d].out,[u+v+r for u,v,r in zip(*dots,residuals[d])])
            call(driver.cuCtxSetCurrent, contexts[0])
            check(flags.value,[0]*(2*((m+63)//64)*(n//64)))
        print(m,n,k,"passed")
