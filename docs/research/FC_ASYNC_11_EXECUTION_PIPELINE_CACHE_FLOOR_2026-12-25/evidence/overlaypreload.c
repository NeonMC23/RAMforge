#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdint.h>

struct range { uint64_t off, len; };
static struct range * ranges = NULL; static size_t n_ranges = 0; static int loaded = 0;
static long page = 4096;
static uint64_t data_start = 19264416ull;
static const char * shard_marker = "00001-of-00002.gguf";

static void load_ranges(void) {
    if (loaded) return; loaded = 1; page = sysconf(_SC_PAGESIZE);
    const char * env = getenv("FC11_PIN_RANGES");
    const char * ds = getenv("FC11_DATA_START");
    if (ds) data_start = strtoull(ds, NULL, 10);
    const char * sm = getenv("FC11_SHARD_MARKER");
    if (sm) shard_marker = sm;
    if (!env || !*env) return;
    FILE * f = fopen(env, "r");
    if (!f) { perror("pin ranges open"); return; }
    size_t cap = 1024; ranges = malloc(cap * sizeof(*ranges));
    uint64_t off, len;
    while (fscanf(f, "%llu %llu", (unsigned long long*)&off, (unsigned long long*)&len) == 2) {
        if (n_ranges == cap) { cap *= 2; ranges = realloc(ranges, cap * sizeof(*ranges)); }
        ranges[n_ranges].off = off; ranges[n_ranges].len = len; n_ranges++;
    }
    fclose(f);
    fprintf(stderr, "[overlay] loaded %zu ranges data_start=%llu marker=%s\n", n_ranges, (unsigned long long)data_start, shard_marker);
}

static int cmp_range(const void * a, const void * b) {
    const struct range * x = a, * y = b;
    return x->off < y->off ? -1 : x->off > y->off ? 1 : 0;
}

void * mmap(void * addr, size_t length, int prot, int flags, int fd, off_t offset) {
    typedef void * (*fn_t)(void *, size_t, int, int, int, off_t);
    static fn_t real_mmap = NULL;
    if (!real_mmap) real_mmap = (fn_t)dlsym(RTLD_NEXT, "mmap");
    load_ranges();
    void * ret = real_mmap(addr, length, prot, flags, fd, offset);
    if (ret == MAP_FAILED || addr != NULL || fd < 0 || offset != 0 || n_ranges == 0) return ret;
    char fdpath[256]; char linkp[64]; snprintf(linkp, sizeof(linkp), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(linkp, fdpath, sizeof(fdpath)-1);
    if (n <= 0) return ret; fdpath[n] = 0;
    if (!strstr(fdpath, shard_marker)) return ret;
    struct range * rs = malloc(n_ranges * sizeof(*rs));
    size_t nr = 0; uint64_t total = 0;
    for (size_t i=0;i<n_ranges;i++) {
        uint64_t start = (data_start + ranges[i].off) & ~((uint64_t)page - 1);
        uint64_t end = (data_start + ranges[i].off + ranges[i].len + page - 1) & ~((uint64_t)page - 1);
        if (start < (uint64_t)offset || end > (uint64_t)offset + length) continue;
        rs[nr].off = start; rs[nr].len = end - start; nr++;
    }
    qsort(rs, nr, sizeof(*rs), cmp_range);
    size_t m = 0;
    for (size_t i=0;i<nr;i++) {
        if (m > 0 && rs[i].off <= rs[m-1].off + rs[m-1].len) {
            uint64_t e = rs[i].off + rs[i].len;
            if (e > rs[m-1].off + rs[m-1].len) rs[m-1].len = e - rs[m-1].off;
        } else rs[m++] = rs[i];
    }
    char tmp[65536];
    for (size_t i=0;i<m;i++) {
        uint64_t phys = rs[i].off - (uint64_t)offset;
        void * p2 = real_mmap((char*)ret + phys, rs[i].len, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED, -1, 0);
        if (p2 == MAP_FAILED) { perror("overlay mmap"); continue; }
        uint64_t done = 0;
        while (done < rs[i].len) {
            size_t want = rs[i].len - done; if (want > sizeof(tmp)) want = sizeof(tmp);
            ssize_t got = pread(fd, tmp, want, (off_t)(rs[i].off + done));
            if (got <= 0) { perror("overlay pread"); break; }
            memcpy((char*)ret + phys + done, tmp, got); done += got;
        }
        total += rs[i].len;
    }
    fprintf(stderr, "[overlay] %s: overlaid %zu ranges %.2f MiB at %p\n", fdpath, m, total/1048576.0, ret);
    free(rs);
    return ret;
}
