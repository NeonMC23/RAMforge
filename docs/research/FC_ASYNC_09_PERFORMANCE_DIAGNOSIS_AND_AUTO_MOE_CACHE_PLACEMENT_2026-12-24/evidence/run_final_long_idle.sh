#!/usr/bin/env bash
set -u
export PATH="/home/neon/.cache/ramforge-toolchain/root/usr/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH="/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/Documents/CODE LOCAL/forge/native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib:${LD_LIBRARY_PATH:-}"
EV=/var/tmp/fc-async09-evidence
BIN=/var/tmp/ramforge-fc-async-05-target-cuda/debug/ramforge
MODEL=/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
COMMON="--device gpu --gpu-auto-layers --gpu-expert-residency --context 8192 --threads 2 --batch 8 --ubatch 8 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off"
LOG="$EV/final_idle_runs.log"
: > "$LOG"
# Wait until no n3-6 campaign process is active and the GPU is idle for 10s.
idle=0
while [ "$idle" -lt 10 ]; do
  if pgrep -f "n3-6-evidence" >/dev/null 2>&1; then
    idle=0
  else
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${used:-9999}" -le 200 ]; then idle=$((idle+1)); else idle=0; fi
  fi
  sleep 1
done
echo "=== idle wait satisfied $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
run_one() {
  local tag="$1" timeout_s="$2" req="$3"; shift 3
  local free_before load_before
  free_before=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  load_before=$(cut -d' ' -f1-3 /proc/loadavg)
  echo "=== $tag start $(date -Iseconds) free_mib=$free_before load=$load_before" >> "$LOG"
  SERVE_GUARD_TIMEOUT_SECONDS="$timeout_s" python3 "$EV/serve_profile_gpu.py" \
    "$EV/${tag}_summary.json" "$EV/${tag}_stdout.log" "$EV/${tag}_stderr.log" "$req" \
    -- "$@" > "$EV/${tag}_guard.out" 2>&1
  local rc=$?
  echo "=== $tag rc=$rc $(date -Iseconds) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$LOG"
}
run_one final_auto_long532 900 "$EV/requests_long532_ctx8192.jsonl" "$BIN" serve "$MODEL" $COMMON
run_one final_auto_long132 600 "$EV/requests_long132.jsonl" "$BIN" serve "$MODEL" $COMMON
echo "IDLE_RUNS_DONE" >> "$LOG"
