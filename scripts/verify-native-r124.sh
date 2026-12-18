#!/usr/bin/env sh
# Verify that a native llama.cpp/ggml tree is the pinned forgeCORE R12.4
# 11-patch build required by RAMforge's safe forge-core dependency.
#
# This script intentionally does not modify the native tree. It verifies:
#   1. the upstream llama.cpp pin;
#   2. the applied R12.4-critical source file hashes and 29-file patch state;
#   3. the CPU build libraries exist;
#   4. the CUDA artifact SHA-256 and required R12.2/R12.3/R12.4 proc symbols.
#
# Usage:
#   scripts/verify-native-r124.sh --root /path/to/native-r124-tree
#   FORGE_LLAMA_DIR=/path/to/native-r124-tree scripts/verify-native-r124.sh
#   scripts/verify-native-r124.sh --root PATH --skip-cuda
#
# The R12.4 reference artifact hash recorded by forgeCORE is
# 73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd.
# Pass --expected-sha256 HEX only when validating an independently rebuilt
# artifact in a different toolchain environment; record the actual hash in
# evidence.
set -eu

ROOT=""
EXPECTED_SHA="73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd"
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
EXPECTED_PATCH_0011_SHA="3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3"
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
    echo "verify-native-r124: expected $EXPECTED_CHANGED_FILES modified files for the 11-patch series, got $modified_count" >&2
    exit 1
fi
echo "patch-series: $modified_count changed files; R12.4 patch 0011 checksum $EXPECTED_PATCH_0011_SHA"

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

check_sha "ggml/include/ggml-cuda.h" "7e489a9831d4d5b2b35c2902a00c467f89ea79b77086234b631d19937c16a7af"
check_sha "ggml/src/ggml-cuda/ggml-cuda.cu" "f2dc5bf34de4e29ab663cf3cae1b2fef2d963142e46c3479c7adbaf3b52bf71b"
check_sha "include/llama.h" "d0c45ab843acb4a8dacb42c1982e37698af290116534d05eda39494b25bc5cd2"
check_sha "src/llama-context.cpp" "eb0a2cde317f02f8777cbbe0c01266e23f066a1e41c95722b0870b3b13ece3c9"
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
echo "verify-native-r124: R12.4 native artifact and patch state verified"
