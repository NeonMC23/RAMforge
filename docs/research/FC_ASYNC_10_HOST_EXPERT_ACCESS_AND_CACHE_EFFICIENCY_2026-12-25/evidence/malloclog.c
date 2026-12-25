#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

static __thread int in_hook;
static void *(*real_malloc)(size_t);
static void *(*real_realloc)(void *, size_t);
static void *(*real_calloc)(size_t, size_t);

static void note(const char *kind, size_t size) {
    if (size < 16ull * 1024 * 1024 || in_hook) return;
    in_hook = 1;
    char buf[128];
    int n = snprintf(buf, sizeof buf, "[mallog] %s %zu\n", kind, size);
    write(2, buf, n);
    void *bt[24];
    int k = backtrace(bt, 24);
    backtrace_symbols_fd(bt, k, 2);
    in_hook = 0;
}

void *malloc(size_t size) {
    if (!real_malloc) real_malloc = dlsym(RTLD_NEXT, "malloc");
    void *p = real_malloc(size);
    note("malloc", size);
    return p;
}

void *realloc(void *ptr, size_t size) {
    if (!real_realloc) real_realloc = dlsym(RTLD_NEXT, "realloc");
    void *p = real_realloc(ptr, size);
    note("realloc", size);
    return p;
}

void *calloc(size_t n, size_t size) {
    if (!real_calloc) real_calloc = dlsym(RTLD_NEXT, "calloc");
    void *p = real_calloc(n, size);
    if (n && size > (16ull * 1024 * 1024) / n) note("calloc", n * size);
    return p;
}
