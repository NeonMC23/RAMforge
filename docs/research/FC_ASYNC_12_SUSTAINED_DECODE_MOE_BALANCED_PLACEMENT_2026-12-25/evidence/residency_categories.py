#!/usr/bin/env python3
"""Report resident page-cache bytes by NemoChonk tensor category using mincore."""
import ctypes
import json
import mmap
import os
import sys

PAGE = os.sysconf("SC_PAGE_SIZE")
libc = ctypes.CDLL("libc.so.6", use_errno=True)
mincore = libc.mincore
mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
mincore.restype = ctypes.c_int
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
PROT_READ = 1
MAP_SHARED = 1


def main():
    inspect_path = sys.argv[1] if len(sys.argv) > 1 else "/var/tmp/fc-async10-evidence/inspect_nemochonk_tensors.json"
    cpu_layers = set(int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else [str(i) for i in range(16)]))
    d = json.load(open(inspect_path))
    shards = d["shards"]
    data_spans = []
    virt = 0
    for s in shards:
        n = s["file_size"] - s["data_start_offset"]
        data_spans.append((virt, virt + n, s))
        virt += n
    maps = []
    for s in shards:
        fd = os.open(s["path"], os.O_RDONLY)
        addr = libc.mmap(None, s["file_size"], PROT_READ, MAP_SHARED, fd, 0)
        os.close(fd)
        if addr == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap")
        maps.append(addr)

    def locate(g_off, length):
        for lo, hi, s in data_spans:
            if lo <= g_off < hi:
                off = s["data_start_offset"] + (g_off - lo)
                assert off + length <= s["file_size"]
                return s["split_no"], off
        raise ValueError(hex(g_off))

    def resident_bytes(g_off, length):
        sn, off = locate(g_off, length)
        base_addr = maps[sn]
        start = off - (off % PAGE)
        end = (off + length + PAGE - 1) - ((off + length + PAGE - 1) % PAGE)
        n = end - start
        if n <= 0:
            return 0
        vec = (ctypes.c_ubyte * (n // PAGE))()
        base = base_addr + start
        if mincore(ctypes.c_void_p(base), ctypes.c_size_t(n), vec) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        res_pages = sum(1 for b in vec if b & 1)
        # scale resident pages to byte portion overlapping tensor
        return int(res_pages * PAGE * length / n)

    cats = {}
    per_layer = {}
    for t in d["tensors"]:
        name = t["name"]
        length = t["byte_length"]
        if name.startswith("blk."):
            layer = int(name.split(".")[1])
            is_expert = "_exps." in name
            where = "cpu" if layer in cpu_layers else "gpu"
            cat = f"{where}_{'expert' if is_expert else 'nonexpert'}"
            per_layer.setdefault(layer, [0, 0, 0])
            r = resident_bytes(t["file_offset"], length)
            per_layer[layer][0] += r
            per_layer[layer][1] += length
            if is_expert:
                per_layer[layer][2] += r
        elif name in ("token_embd.weight", "output.weight", "output_norm.weight"):
            cat = "embeddings_output"
            r = resident_bytes(t["file_offset"], length)
        else:
            cat = "other"
            r = resident_bytes(t["file_offset"], length)
        c = cats.setdefault(cat, [0, 0])
        c[0] += r
        c[1] += length
    print(f"load={open('/proc/loadavg').read().split()[0]} page={PAGE}")
    for cat, (r, total) in sorted(cats.items()):
        print(f"{cat:28s} resident={r/2**30:7.3f} GiB total={total/2**30:8.3f} GiB ({100*r/total:5.1f}%)")
    print("CPU layers nonzero resident (layer: resident/total GiB, expert resident):")
    for layer in sorted(per_layer):
        r, total, rexp = per_layer[layer]
        if layer in cpu_layers:
            print(f"  {layer:2d}: {r/2**30:.3f}/{total/2**30:.3f} exp={rexp/2**30:.3f} nonexp={(r-rexp)/2**30:.3f}")

if __name__ == "__main__":
    main()
