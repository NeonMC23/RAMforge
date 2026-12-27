#!/usr/bin/env bash
set -euo pipefail
OUT="${1:?output file}"
REPO="/home/neon/Documents/CODE LOCAL/forge/RAMforge"
EV="/home/neon/Documents/CODE LOCAL/forge/n3-9-evidence"
{
  echo "timestamp: $(date -Iseconds)"
  echo "repo_head: $(git -C "$REPO" rev-parse HEAD)"
  echo "origin_head: $(git -C "$REPO" rev-parse refs/remotes/origin/main 2>/dev/null || true)"
  echo "public_head: $(git -C "$REPO" ls-remote https://github.com/NeonMC23/RAMforge.git refs/heads/main 2>/dev/null | awk '{print $1}')"
  echo "git_status:"
  git -C "$REPO" status --short || true
  echo "provider_pin:"
  grep -n "forge-core = { git" "$REPO/Cargo.toml" || true
  echo "native_verifier:"
  (cd "$REPO" && FORGE_LLAMA_DIR="/home/neon/Documents/CODE LOCAL/forge/native" bash scripts/verify-native-r124.sh --skip-cuda 2>&1) || true
  echo "artifact_stat:"
  stat -c '%s %y %n' \
    "/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" \
    "/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf" \
    "/mnt/ssd-2tb/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"
  echo "artifact_sha256:"
  sha256sum \
    "/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" \
    "/home/neon/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf" \
    "/mnt/ssd-2tb/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"
  echo "ramforge_processes:"
  (pgrep -ax ramforge || true) | wc -l
  echo "host_meminfo:"
  grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
  echo "loadavg: $(cat /proc/loadavg)"
  echo "gpu:"
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader 2>/dev/null || true
  echo "official_binary_sha256:"
  sha256sum "$REPO/target/debug/ramforge" "$EV/bin/ramforge-n3.9" "$EV/bin/ramforge-fc-async-12-baseline" "/home/neon/Documents/CODE LOCAL/forge/n3-8-evidence/bin/ramforge-n3.8" 2>/dev/null || true
} > "$OUT"
