#!/usr/bin/env python3
"""Extract compact CUDA execution proof lines from target scheduler-debug stderr."""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
wanted_prefixes = (
    "load_tensors: layer ",
    "load_tensors: offloaded ",
    "load_tensors:        CUDA0 model buffer size",
    "llama_memory_recurrent, layer ",
    "impl:      CUDA0 MoE cache",
    "impl: ",
    "moe_cache_reader:",
    "llama_moe_cache:",
    "node #",
)
seen = set()
out = []
for raw in src.read_text(errors="replace").splitlines():
    line = raw.strip()
    if not line:
        continue
    keep = False
    if line.startswith("load_tensors: layer "):
        parts = line.split()
        # keep layer assignments for the offloaded suffix and the first CPU boundary
        if "CUDA0" in line or any(f"layer  {n} assigned" in line for n in (27, 28)):
            keep = True
    elif line.startswith("load_tensors: offloaded ") or line.startswith(
        "load_tensors:        CUDA0 model buffer size"
    ):
        keep = True
    elif line.startswith("llama_memory_recurrent, layer "):
        if "dev = CUDA0" in line:
            keep = True
    elif "MoE cache size" in line or line.startswith("moe_cache_reader:"):
        keep = True
    elif line.startswith("llama_moe_cache:"):
        keep = True
    elif line.startswith("impl:") and "direct I/O" in line:
        keep = True
    elif line.startswith("node #"):
        # keep first node line per layer for key CUDA MoE operations
        for op in (
            "ffn_moe_argsort-",
            "ffn_moe_topk-",
            "ffn_moe_slots-",
            "ffn_moe_up-",
            "ffn_moe_down-",
            "ffn_moe_out-",
        ):
            if op in line and "[CUDA0" in line:
                # dedupe on node name/op/layer
                key = line.split(" use=")[0]
                if key not in seen:
                    seen.add(key)
                    out.append(line)
                keep = False
                break
    if keep and line not in seen:
        seen.add(line)
        out.append(line)
dst.write_text("\n".join(out) + "\n")
print(f"wrote {len(out)} lines to {dst}")
