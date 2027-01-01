#!/bin/bash
# usage: run_case_default.sh TAG BIN REQUEST_JSON [context] [extra args...]
set -u
EV=/var/tmp/ramforge-moe-residency-evidence
TAG=$1; BIN=$2; REQ=$3; CTX=${4:-8192}; shift 4
EXTRA=("$@")
export LD_LIBRARY_PATH="/var/tmp/ramforge-nemochonk-native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/opt/cuda/targets/x86_64-linux/lib:/home/neon/.cache/ramforge-toolchain/root/usr/lib:${LD_LIBRARY_PATH:-}"
MODEL=/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
SHARD2=/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf
python3 "$EV/page_residency.py" --evict "$MODEL" "$SHARD2" > "$EV/${TAG}_cache_pre.txt"
echo "=== $TAG $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg) free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader) extra=${EXTRA[*]}"
SERVE_GUARD_TIMEOUT_SECONDS=${GUARD:-600} python3 "$EV/drive_profile.py" "$EV/${TAG}_summary.json" "$EV/${TAG}_stdout.log" "$EV/${TAG}_stderr.log" "$EV/requests/$REQ" -- "$EV/$BIN" serve "$MODEL" --device gpu --gpu-auto-layers --gpu-expert-residency --context "$CTX" --threads ${THREADS:-2} --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off "${EXTRA[@]}" >/dev/null
rc=$?
echo "rc=$rc"
exit $rc
