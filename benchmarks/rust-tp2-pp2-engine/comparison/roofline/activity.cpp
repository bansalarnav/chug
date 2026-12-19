// Optional CUPTI 13.2 activity collector. Preload for profiling only.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <initializer_list>

static FILE *out;
static std::mutex lock;
static void check(CUptiResult r) {
    if (r == CUPTI_SUCCESS) return;
    const char *msg = "unknown";
    cuptiGetResultString(r, &msg);
    fprintf(stderr, "CUPTI failed: %s\n", msg);
    exit(2);
}
static void CUPTIAPI request(uint8_t **p, size_t *n, size_t *limit) {
    *n = 8 << 20;
    *p = static_cast<uint8_t *>(malloc(*n));
    if (!*p) abort();
    *limit = 0;
}
static void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *p, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *rec = nullptr;
    while (valid) {
        auto status = cuptiActivityGetNextRecord(p, valid, &rec);
        if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(status);
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto k = reinterpret_cast<CUpti_ActivityKernel11 *>(rec);
            fprintf(out, "kernel,%u,%u,%lu,%lu,%u,%u,%u,%u,%s\n",
                k->deviceId,k->streamId,k->start,k->end,k->gridX,k->gridY,k->gridZ,k->blockX,k->name);
        } else if (rec->kind == CUPTI_ACTIVITY_KIND_MEMCPY2) {
            auto c = reinterpret_cast<CUpti_ActivityMemcpyPtoP4 *>(rec);
            fprintf(out, "peer,%u,%u,%lu,%lu,%lu,%u\n", c->srcDeviceId,c->streamId,c->start,c->end,c->bytes,c->dstDeviceId);
        } else if (rec->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto c = reinterpret_cast<CUpti_ActivityMemcpy6 *>(rec);
            fprintf(out, "copy%u,%u,%u,%lu,%lu,%lu,%u\n", c->copyKind,c->deviceId,c->streamId,c->start,c->end,c->bytes,c->deviceId);
        }
    }
    size_t dropped=0;
    check(cuptiActivityGetNumDroppedRecords(ctx,stream,&dropped));
    if (dropped) { fprintf(stderr, "%zu dropped activity records\n", dropped); abort(); }
    free(p);
}
static constexpr auto kinds = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMCPY2};
extern "C" void ring_activity(int start) {
    if (start) {
        out=fopen("activity.csv","w");
        if (!out) abort();
        check(cuptiActivityRegisterCallbacks(request,complete));
        for (auto kind:kinds) check(cuptiActivityEnable(kind));
    } else {
        for (auto kind:kinds) check(cuptiActivityDisable(kind));
        check(cuptiActivityFlushAll(0));
        fflush(out);
    }
}
// Same time base as activity records, for delimiting warmed bursts.
extern "C" uint64_t roof_time() {
    uint64_t ns;
    check(cuptiGetTimestamp(&ns));
    return ns;
}
