#!/usr/bin/env python3
"""Report or evict Linux page-cache residency for model files using mincore/fadvise."""
import ctypes, mmap, os, sys

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype = ctypes.c_int
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int
PAGE = os.sysconf("SC_PAGE_SIZE")


def residency(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        length = (size + PAGE - 1) // PAGE * PAGE
        addr = libc.mmap(None, length, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if addr == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap")
        try:
            vec = (ctypes.c_ubyte * (length // PAGE))()
            if libc.mincore(addr, length, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            resident = sum(1 for v in vec if v & 1)
            return resident * PAGE, length, len(vec)
        finally:
            libc.munmap(addr, length)
    finally:
        os.close(fd)


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main():
    args = sys.argv[1:]
    do_evict = False
    if args and args[0] == "--evict":
        do_evict = True
        args = args[1:]
    total_res = total_size = 0
    for path in args:
        if do_evict:
            evict(path)
        res, size, pages = residency(path)
        total_res += res
        total_size += size
        print(f"{path}: resident={res/1024**3:.3f} GiB / {size/1024**3:.3f} GiB ({100.0*res/size:.1f}%, {pages} pages)")
    print(f"TOTAL resident={total_res/1024**3:.3f} GiB / {total_size/1024**3:.3f} GiB ({100.0*total_res/total_size:.1f}%)")


if __name__ == "__main__":
    main()
