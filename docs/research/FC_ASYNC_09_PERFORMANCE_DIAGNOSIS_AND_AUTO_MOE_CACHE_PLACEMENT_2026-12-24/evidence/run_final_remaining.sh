#!/usr/bin/env bash
set -u
export PATH="/home/neon/.cache/ramforge-toolchain/root/usr/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH="/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/Documents/CODE LOCAL/forge/native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib:${LD_LIBRARY_PATH:-}"
EV=/var/tmp/fc-async09-evidence
BIN=/var/tmp/ramforge-fc-async-05-target-cuda/debug/ramforge
MODEL=/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
MODEL_DS=/mnt/ssd-2tb/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf
COMMON_NEMO="--device gpu --gpu-auto-layers --gpu-expert-residency --context 8192 --threads 2 --batch 8 --ubatch 8 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off"

# Wait for the unrelated n3-6 job driver to finish so GPU and host are idle.
while kill -0 669106 2>/dev/null; do sleep 5; done
sleep 3
LOG="$EV/final_remaining_runs.log"
: > "$LOG"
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

run_one final_auto_long532 900 "$EV/requests_long532_ctx8192.jsonl" \
  "$BIN" serve "$MODEL" $COMMON_NEMO
run_one final_auto_long132 300 "$EV/requests_long132.jsonl" \
  "$BIN" serve "$MODEL" $COMMON_NEMO
run_one final_explicit_auto_prompt61 300 "$EV/requests_prompt61.jsonl" \
  "$BIN" serve "$MODEL" $COMMON_NEMO --gpu-moe-cache-auto
run_one final_auto_deepseek 240 "$EV/requests_deepseek.jsonl" \
  "$BIN" serve "$MODEL_DS" --device gpu --gpu-auto-layers --gpu-expert-residency --context 256 --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
run_one final_external 360 "$EV/requests_external.jsonl" \
  "$BIN" serve "$MODEL" --device gpu --gpu-auto-layers --gpu-expert-residency --gpu-expert-strategy device-model-external-residency --context 64 --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
echo "ALL_DONE" >> "$LOG"
