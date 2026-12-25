#!/bin/bash
set -u
EV=/var/tmp/fc-async12-evidence
export PATH="/home/neon/.cache/ramforge-toolchain/root/usr/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH="/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/Documents/CODE LOCAL/forge/native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib:${LD_LIBRARY_PATH:-}"
MODEL=/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
SHARD2=/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf
run_nemo() { # tag bin req
  local tag=$1 bin=$2 req=$3
  for i in $(seq 1 60); do free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '); [ "${free:-0}" -ge 3500 ] && break; sleep 2; done
  python3 "$EV/page_residency.py" --evict "$MODEL" "$SHARD2" > "$EV/${tag}_cache_pre.txt"
  echo "=== $tag $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
  SERVE_GUARD_TIMEOUT_SECONDS=${GUARD:-300} python3 "$EV/drive_profile.py" "$EV/${tag}_summary.json" "$EV/${tag}_stdout.log" "$EV/${tag}_stderr.log" "$EV/$req" -- "$EV/$bin" serve "$MODEL" --device gpu --gpu-auto-layers --gpu-expert-residency --context 8192 --threads 2 --batch 8 --ubatch 8 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off >/dev/null
  echo "rc=$?"
}
