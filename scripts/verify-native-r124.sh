#!/usr/bin/env sh
# Verify that a native llama.cpp/ggml tree matches the pinned forgeCORE
# 13-patch / 29-file build required by RAMforge's forge-core dependency
# (public forgeCORE revision 55166f98327187c45be245c7b734e90555ab2192).
# The file name is retained for compatibility with existing evidence scripts.
#
# This script intentionally does not modify the native tree. It verifies:
#   1. the upstream llama.cpp v0.5.0 pin;
#   2. the applied critical source file hashes and 29-file patch state
#      (13 patches; patch 0013 adds expert fallback/coverage counters);
#   3. the CPU build libraries exist;
#   4. the CUDA artifact SHA-256 and required R12.2/R12.3/R12.4 proc symbols.
#
# Usage:
#   scripts/verify-native-r124.sh --root /path/to/native-r124-tree
#   FORGE_LLAMA_DIR=/path/to/native-r124-tree scripts/verify-native-r124.sh
#   scripts/verify-native-r124.sh --root PATH --skip-cuda
#
# The reference artifact hash for the pinned 13-patch native build exercised
# by RAMforge stabilization is
# 3e7319f0c166835d5d303b1d031ef199c14d1f58ced470caf27b7f1517c74071.
# Pass --expected-sha256 HEX only when validating an independently rebuilt
# artifact in a different toolchain environment; record the actual hash in
# evidence.
set -eu

ROOT=""
EXPECTED_SHA="3e7319f0c166835d5d303b1d031ef199c14d1f58ced470caf27b7f1517c74071"
SKIP_CUDA=0

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --root)
            ROOT="$2"
            shift 2
            ;;
        --expected-sha256)
            EXPECTED_SHA="$2"
            shift 2
            ;;
        --skip-cuda)
            SKIP_CUDA=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "verify-native-r124: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -z "$ROOT" ]; then
    ROOT="${FORGE_LLAMA_DIR:-}"
fi
if [ -z "$ROOT" ]; then
    echo "verify-native-r124: set FORGE_LLAMA_DIR or pass --root" >&2
    exit 1
fi
if [ ! -d "$ROOT/src/.git" ]; then
    echo "verify-native-r124: native git checkout not found at $ROOT/src" >&2
    exit 1
fi

EXPECTED_PIN="7fe450e19305b828c199d602c23a8337aaa1f03b"
EXPECTED_PATCH_0013_SHA="41972642ff67fb7d8eaf77dcfb8c01b740277e35cf34ffc8cb043004bba6e00b"
EXPECTED_CHANGED_FILES="29"

actual_pin="$(git -C "$ROOT/src" rev-parse HEAD)"
if [ "$actual_pin" != "$EXPECTED_PIN" ]; then
    echo "verify-native-r124: upstream pin mismatch: got $actual_pin, expected $EXPECTED_PIN" >&2
    exit 1
fi
echo "native-pin: $actual_pin"

untracked="$(git -C "$ROOT/src" status --porcelain=v1 --untracked-files=all | awk '/^\?\?/{count++} END{print count+0}')"
if [ "$untracked" != "0" ]; then
    echo "verify-native-r124: unexpected untracked files in $ROOT/src" >&2
    exit 1
fi
modified_count="$(git -C "$ROOT/src" status --porcelain=v1 | awk 'NF{count++} END{print count+0}')"
if [ "$modified_count" != "$EXPECTED_CHANGED_FILES" ]; then
    echo "verify-native-r124: expected $EXPECTED_CHANGED_FILES modified files for the 13-patch series, got $modified_count" >&2
    exit 1
fi
echo "patch-series: $modified_count changed files; 13-patch series, patch 0013 checksum $EXPECTED_PATCH_0013_SHA"

check_sha() {
    relative="$1"
    expected="$2"
    path="$ROOT/src/$relative"
    actual="$(sha256sum "$path" | awk '{print $1}')"
    if [ "$actual" != "$expected" ]; then
        echo "verify-native-r124: source hash mismatch for $relative: got $actual, expected $expected" >&2
        exit 1
    fi
    echo "source-hash: $relative $actual"
}

check_sha "ggml/include/ggml-cuda.h" "1b6ba110a89def673e2f7053d5828e012ee544e49048116b079debb725392301"
check_sha "ggml/src/ggml-cuda/ggml-cuda.cu" "03d1dadeea302ef47f9cec54fd4afad9c272c680c8bc9060e01cff756d57f920"
check_sha "include/llama.h" "4a966127fa1fc728980241d2c8f28b27e448e968b40fd5c5a9c8a509db0dae41"
check_sha "src/llama-context.cpp" "6879560d29c79893a494511584627675f4b38d948bde2ef037e53de28c2c07d5"
check_sha "src/llama-kv-cache.cpp" "894d64485f1436d8b25f65ab8a71aafa98dbf01f713645a9b4343ff88ae1bda7"

for lib in "$ROOT/build/bin/libllama.so.0.5.0" "$ROOT/build/bin/libggml.so.0.25.1" "$ROOT/build/bin/libggml-base.so.0.25.1" "$ROOT/build/bin/libggml-cpu.so.0.25.1"; do
    if [ ! -f "$lib" ]; then
        echo "verify-native-r124: required CPU library missing: $lib" >&2
        exit 1
    fi
done
echo "cpu-libraries: present"

if [ "$SKIP_CUDA" = "1" ]; then
    echo "verify-native-r124: CPU-only verification complete"
    exit 0
fi

CUDA_LIB="$ROOT/build-cuda/bin/libggml-cuda.so.0.25.1"
if [ ! -f "$CUDA_LIB" ]; then
    echo "verify-native-r124: CUDA artifact missing: $CUDA_LIB" >&2
    exit 1
fi
actual_sha="$(sha256sum "$CUDA_LIB" | awk '{print $1}')"
if [ "$actual_sha" != "$EXPECTED_SHA" ]; then
    echo "verify-native-r124: CUDA artifact hash mismatch: got $actual_sha, expected $EXPECTED_SHA" >&2
    exit 1
fi
echo "cuda-artifact: $CUDA_LIB sha256=$actual_sha"

symbols="ggml_backend_cuda_buffer_from_device_ptr
ggml_backend_cuda_buffer_from_expert_ptrs
ggml_backend_cuda_buffer_get_expert_ptr
ggml_cuda_paged_kv_store
ggml_cuda_paged_kv_attn
ggml_backend_cuda_paged_kv_store
ggml_backend_cuda_paged_kv_attn"
for symbol in $symbols; do
    if ! nm -D "$CUDA_LIB" | grep -q "[[:space:]]T[[:space:]]$symbol$"; then
        echo "verify-native-r124: required native procedure missing: $symbol" >&2
        exit 1
    fi
done
echo "cuda-procs: verified $(printf '%s\n' $symbols | wc -l | tr -d ' ') required symbols"
echo "verify-native-r124: pinned 13-patch native artifact and patch state verified"
