#!/usr/bin/env bash
set -u
EV=/var/tmp/fc-async07-evidence
BIN=${BIN:-/var/tmp/ramforge-fc-async-05-target-cuda/debug/ramforge}
MODEL=${MODEL:-/mnt/ssd-2tb/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
DS=${DS:-/mnt/ssd-2tb/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf}
export PATH="/home/neon/.cache/ramforge-toolchain/root/usr/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH="/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64:/home/neon/Documents/CODE LOCAL/forge/native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/usr/lib:${LD_LIBRARY_PATH:-}"
run_target() {
  local name=$1 req=$2; shift 2
  SERVE_GUARD_TIMEOUT_SECONDS=${GUARD_TIMEOUT:-420} python3 "$EV/serve_guard_gpu.py" \
    "$EV/final_${name}_summary.json" "$EV/final_${name}_stdout.log" "$EV/final_${name}_stderr.log" \
    "$EV/$req" -- "$BIN" serve "$MODEL" --device gpu "$@" > "$EV/final_${name}_guard.out" 2>&1
  echo "$name exit=$?"
}
run_target ctx300_status requests_ctx300_final.jsonl --gpu-auto-layers --gpu-expert-residency --context 300 --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
for c in 32768 65536 131072 196608 262144; do
  run_target "ctxload_${c}" requests_load_only.jsonl --gpu-auto-layers --gpu-expert-residency --context "$c" --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
done
run_target q8_ctx131072 requests_load_only.jsonl --gpu-auto-layers --gpu-expert-residency --context 131072 --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k q8_0 --kv-type-v q8_0 --flash-attn on
export GUARD_TIMEOUT=60
export SERVE_GUARD_ANON_LIMIT_OVERRIDE_BYTES=4294967296
run_target batch8_layers13_reject requests_load_only.jsonl --gpu-layers 13 --gpu-expert-residency --context 2048 --threads 2 --batch 8 --ubatch 8 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
unset GUARD_TIMEOUT SERVE_GUARD_ANON_LIMIT_OVERRIDE_BYTES
run_target sustained_b1 requests_sustained_repeat.jsonl --gpu-auto-layers --gpu-expert-residency --context 2048 --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
run_target sustained_b7 requests_sustained_repeat.jsonl --gpu-auto-layers --gpu-expert-residency --context 2048 --threads 2 --batch 7 --ubatch 7 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
run_target ctx256_long64 requests_longgen64_ctx256.jsonl --gpu-auto-layers --gpu-expert-residency --context 256 --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off
SERVE_GUARD_TIMEOUT_SECONDS=240 python3 "$EV/serve_guard_gpu.py" "$EV/final_deepseek_summary.json" "$EV/final_deepseek_stdout.log" "$EV/final_deepseek_stderr.log" "$EV/requests_deepseek.jsonl" -- "$BIN" serve "$DS" --device gpu --gpu-auto-layers --gpu-expert-residency --context 256 --threads 2 --batch 1 --ubatch 1 --ram 8G --no-repack --no-prefetch --kv-type-k f16 --kv-type-v f16 --flash-attn off > "$EV/final_deepseek_guard.out" 2>&1
echo "deepseek exit=$?"
