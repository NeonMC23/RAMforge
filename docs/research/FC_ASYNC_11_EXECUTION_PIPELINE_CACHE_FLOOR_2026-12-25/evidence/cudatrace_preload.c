#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static FILE *out = NULL;
static struct timespec t0;
static int inited = 0;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)(ts.tv_sec - t0.tv_sec) * 1000000000ull + (uint64_t)(ts.tv_nsec - t0.tv_nsec);
}

static void init_trace(void) {
    if (inited) return;
    inited = 1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const char *path = getenv("CUDA_TRACE_OUT");
    if (path && *path) {
        out = fopen(path, "w");
        if (out) {
            setvbuf(out, NULL, _IOLBF, 0);
            fprintf(out, "{\"op\":\"start\",\"t\":0}\n");
        }
    }
}

static void log_call(const char *op, uint64_t t0_call, uint64_t dur, const void *p1, const void *p2, size_t n) {
    if (!out) return;
    pthread_mutex_lock(&lock);
    fprintf(out, "{\"op\":\"%s\",\"t\":%llu,\"dur\":%llu,\"p1\":\"%p\",\"p2\":\"%p\",\"n\":%zu}\n",
            op, (unsigned long long)t0_call, (unsigned long long)dur, p1, p2, n);
    pthread_mutex_unlock(&lock);
}

__attribute__((constructor)) static void ctor(void) { init_trace(); }
__attribute__((destructor)) static void dtor(void) {
    if (out) {
        pthread_mutex_lock(&lock);
        fprintf(out, "{\"op\":\"end\",\"t\":%llu}\n", (unsigned long long)now_ns());
        fclose(out); out = NULL;
        pthread_mutex_unlock(&lock);
    }
}

#define REAL(name, type) \
    static type real_##name = NULL; \
    if (!real_##name) real_##name = (type)dlsym(RTLD_NEXT, #name);

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    typedef cudaError_t (*fn_t)(cudaStream_t);
    REAL(cudaStreamSynchronize, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaStreamSynchronize(stream);
    log_call("cudaStreamSynchronize", a, now_ns() - a, stream, NULL, 0);
    return r;
}
cudaError_t cudaStreamSynchronize_ptsz(cudaStream_t stream) {
    typedef cudaError_t (*fn_t)(cudaStream_t);
    REAL(cudaStreamSynchronize_ptsz, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaStreamSynchronize_ptsz(stream);
    log_call("cudaStreamSynchronize_ptsz", a, now_ns() - a, stream, NULL, 0);
    return r;
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    typedef cudaError_t (*fn_t)(cudaEvent_t);
    REAL(cudaEventSynchronize, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaEventSynchronize(event);
    log_call("cudaEventSynchronize", a, now_ns() - a, event, NULL, 0);
    return r;
}
cudaError_t cudaDeviceSynchronize(void) {
    typedef cudaError_t (*fn_t)(void);
    REAL(cudaDeviceSynchronize, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaDeviceSynchronize();
    log_call("cudaDeviceSynchronize", a, now_ns() - a, NULL, NULL, 0);
    return r;
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
    typedef cudaError_t (*fn_t)(cudaGraphExec_t, cudaStream_t);
    REAL(cudaGraphLaunch, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaGraphLaunch(exec, stream);
    log_call("cudaGraphLaunch", a, now_ns() - a, exec, stream, 0);
    return r;
}
cudaError_t cudaGraphLaunch_ptsz(cudaGraphExec_t exec, cudaStream_t stream) {
    typedef cudaError_t (*fn_t)(cudaGraphExec_t, cudaStream_t);
    REAL(cudaGraphLaunch_ptsz, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaGraphLaunch_ptsz(exec, stream);
    log_call("cudaGraphLaunch_ptsz", a, now_ns() - a, exec, stream, 0);
    return r;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags) {
    typedef cudaError_t (*fn_t)(cudaGraphExec_t *, cudaGraph_t, unsigned long long);
    REAL(cudaGraphInstantiate, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaGraphInstantiate(exec, graph, flags);
    log_call("cudaGraphInstantiate", a, now_ns() - a, graph, NULL, 0);
    return r;
}
cudaError_t cudaGraphCreate(cudaGraph_t *graph, unsigned int flags) {
    typedef cudaError_t (*fn_t)(cudaGraph_t *, unsigned int);
    REAL(cudaGraphCreate, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaGraphCreate(graph, flags);
    log_call("cudaGraphCreate", a, now_ns() - a, NULL, NULL, 0);
    return r;
}
cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
    typedef cudaError_t (*fn_t)(void *, const void *, size_t, enum cudaMemcpyKind, cudaStream_t);
    REAL(cudaMemcpyAsync, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaMemcpyAsync(dst, src, count, kind, stream);
    log_call("cudaMemcpyAsync", a, now_ns() - a, dst, src, count);
    return r;
}
cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, enum cudaMemcpyKind kind) {
    typedef cudaError_t (*fn_t)(void *, const void *, size_t, enum cudaMemcpyKind);
    REAL(cudaMemcpy, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaMemcpy(dst, src, count, kind);
    log_call("cudaMemcpy", a, now_ns() - a, dst, src, count);
    return r;
}
cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void *userData) {
    typedef cudaError_t (*fn_t)(cudaStream_t, cudaHostFn_t, void *);
    REAL(cudaLaunchHostFunc, fn_t);
    uint64_t a = now_ns();
    cudaError_t r = real_cudaLaunchHostFunc(stream, fn, userData);
    log_call("cudaLaunchHostFunc", a, now_ns() - a, stream, (const void*)fn, 0);
    return r;
}
