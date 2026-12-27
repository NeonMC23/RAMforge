#!/usr/bin/env python3
import ctypes, json, os, sys, time

PAGE = os.sysconf("SC_PAGE_SIZE")
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype = ctypes.c_int
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]

def main():
    inspect_path = sys.argv[1]
    cpu_layers = set(int(x) for x in sys.argv[2].split(','))
    duration = float(sys.argv[3])
    out_path = sys.argv[4]
    interval = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
    d = json.load(open(inspect_path))
    shards = d['shards']
    spans = []; virt = 0
    for s in shards:
        n = s['file_size'] - s['data_start_offset']
        spans.append((virt, virt + n, s)); virt += n
    maps = []
    for s in shards:
        fd = os.open(s['path'], os.O_RDONLY)
        addr = libc.mmap(None, s['file_size'], 1, 1, fd, 0)
        os.close(fd)
        maps.append(addr)
    def locate(g, l):
        for lo, hi, s in spans:
            if lo <= g < hi:
                return s['split_no'], s['data_start_offset'] + (g - lo)
        raise ValueError(g)
    def resident(g, l):
        sn, off = locate(g, l)
        start = off & ~(PAGE - 1)
        end = (off + l + PAGE - 1) & ~(PAGE - 1)
        n = end - start
        vec = (ctypes.c_ubyte * (n // PAGE))()
        if libc.mincore(ctypes.c_void_p(maps[sn] + start), n, vec) != 0:
            raise OSError(ctypes.get_errno(), 'mincore')
        pages = sum(1 for b in vec if b & 1)
        return int(pages * PAGE * l / n)
    cpu_tensors = []
    for t in d['tensors']:
        name = t['name']
        if name.startswith('blk.'):
            layer = int(name.split('.')[1])
            if layer in cpu_layers:
                cpu_tensors.append((t['file_offset'], t['byte_length'], '_exps.' in name))
    t0 = time.monotonic()
    with open(out_path, 'w') as f:
        f.write('t,exp_gib,non_gib\n')
        while time.monotonic() - t0 < duration:
            exp = non = 0
            for off, length, isexp in cpu_tensors:
                r = resident(off, length)
                if isexp: exp += r
                else: non += r
            f.write(f'{time.monotonic()-t0:.3f},{exp/2**30:.3f},{non/2**30:.3f}\n')
            f.flush()
            time.sleep(interval)

if __name__ == '__main__':
    main()
