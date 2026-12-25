#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

static ssize_t (*real_pread)(int, void *, size_t, off_t);
static int (*real_posix_fadvise)(int, off_t, off_t, int);

static int env_on(const char *name) {
    const char *v = getenv(name);
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

int posix_fadvise(int fd, off_t offset, off_t len, int advice) {
    if (!real_posix_fadvise) real_posix_fadvise = dlsym(RTLD_NEXT, "posix_fadvise");
    if (advice == POSIX_FADV_SEQUENTIAL) {
        if (env_on("FC10_FADV_RANDOM")) advice = POSIX_FADV_RANDOM;
        else if (env_on("FC10_FADV_NORMAL")) advice = POSIX_FADV_NORMAL;
        else if (env_on("FC10_FADV_NONE")) return 0;
    }
    return real_posix_fadvise(fd, offset, len, advice);
}

static void *do_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
    if (!real_mmap) real_mmap = dlsym(RTLD_NEXT, "mmap");
    void *p = real_mmap(addr, length, prot, flags, fd, offset);
    if (p != MAP_FAILED && fd >= 0 && env_on("FC10_MADV_RANDOM")) {
        madvise(p, length, MADV_RANDOM);
    }
    if (p != MAP_FAILED && fd >= 0 && env_on("FC10_MADV_SEQUENTIAL")) {
        madvise(p, length, MADV_SEQUENTIAL);
    }
    return p;
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    return do_mmap(addr, length, prot, flags, fd, offset);
}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    return do_mmap(addr, length, prot, flags, fd, offset);
}
