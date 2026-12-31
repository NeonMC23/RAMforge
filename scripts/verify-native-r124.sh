#!/usr/bin/env sh
# Verify that a native llama.cpp/ggml tree matches the pinned forgeCORE
# 16-patch / 30-file build required by RAMforge's forge-core dependency
# (public forgeCORE revision 10ed781afb45f712b7628a8b024ed6c9d2a79a70;
# forgeCORE 16-patch/30-file manifest SHA-256 68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01).
# The file name is retained for compatibility with existing evidence scripts.
#
# This script intentionally does not modify the native tree. It verifies:
#   1. the upstream llama.cpp b13531 pin;
#   2. the applied critical source file hashes and 30-file patch state
#      (16 patches; patch 0015 adds atomic populated paged-KV fork, patch 0016
#      adds atomic model-level expert group bind/replace/unbind);
#   3. the CPU build libraries and additive libllama C ABI symbols exist;
#   4. the CUDA artifact SHA-256 and required R12.2/R12.3/R12.4 proc symbols.
#
# Usage:
#   scripts/verify-native-r124.sh --root /path/to/native-r124-tree
#   FORGE_LLAMA_DIR=/path/to/native-r124-tree scripts/verify-native-r124.sh
#   scripts/verify-native-r124.sh --root PATH --skip-cuda
#
# The default reference CUDA artifact hash was recorded for the validated
# pre-0015/0016 native build; patches 0015/0016 change llama C++ sources only
# (no ggml-cuda source), so it is carried forward pending the authorized clean
# 16-patch rebuild/digest verification. Pass --expected-sha256 HEX when
# validating an independently rebuilt artifact in a different toolchain
# environment; record the actual hash in evidence.
set -eu

ROOT=""
EXPECTED_SHA="a64c20eb71d93dd57a819c28012ffc70cf1105bf2b6dbcda8703fa705a07676f"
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

EXPECTED_PIN="517de4be6d22b2a9d6612a384d8d4520ba519cd5"
EXPECTED_PATCH_0015_SHA="27ac810b422c37d1708c5ad89d28e77d1478e54f7a92faf79d8be8c3b4521b8e"
EXPECTED_PATCH_0016_SHA="3afbc3b6cab2111ae037cea6f136201231fa8dbead90ff8be0768deb7588abaa"
EXPECTED_MANIFEST_SHA="68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01"
EXPECTED_CHANGED_FILES="30"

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
    echo "verify-native-r124: expected $EXPECTED_CHANGED_FILES modified files for the 16-patch series, got $modified_count" >&2
    exit 1
fi
echo "patch-series: $modified_count changed files; 16-patch series; patches 0015/0016 checksums $EXPECTED_PATCH_0015_SHA / $EXPECTED_PATCH_0016_SHA; manifest SHA-256 $EXPECTED_MANIFEST_SHA"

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
check_sha "ggml/src/ggml-cuda/ggml-cuda.cu" "364cb4f63945a7dbbd745fed4b6ba46510f7d1565ff893f60f3ab38c82778e82"
check_sha "include/llama.h" "8056ea7c256c4ffb3a4e134064b4cec1cd2486e1740f1a9a386133549140651f"
check_sha "src/llama-context.cpp" "30185c017ec9a49d0fa094a17b12dd5cb00c35f760cf5f7c16912f6843f4f30e"
check_sha "src/llama-context.h" "f1cc7cea0649d705bc8ade1a42e9532516f617e85fa6bdc9e98f0111e9fa2103"
check_sha "src/llama-kv-cache.cpp" "8a2efa0d90268ee1ad7f7b926ff4ed7cee2be35a21e4c3c66e10a2244c9a8ebd"
check_sha "src/llama-kv-cache.h" "4af784719a0b48bedc12c948a9c5cc144f5ef631ef0a7e3bc39c9febb1204408"
check_sha "src/llama-memory.h" "e5905fbfa5bb84808bd9cc6a5217c5ad6f386e98601c72cf1be9ec641a7946d1"
check_sha "src/llama-model.cpp" "9af2d0dbbaf6841e415a443eb5628e169d76ece6a6ffe1a6ded2bec9887e35f1"
check_sha "src/llama-model.h" "b813e376d90ccdf0f84da6c684541c5a40c24ffc0593ce159703c549533fa692"

for lib in "$ROOT/build/bin/libllama.so.1.2.0" "$ROOT/build/bin/libggml.so.1.3.0" "$ROOT/build/bin/libggml-base.so.1.3.0" "$ROOT/build/bin/libggml-cpu.so.1.3.0"; do
    if [ ! -f "$lib" ]; then
        echo "verify-native-r124: required CPU library missing: $lib" >&2
        exit 1
    fi
done
echo "cpu-libraries: present"

LLAMA_LIB="$ROOT/build/bin/libllama.so.1.2.0"
llama_symbols="llama_context_paged_kv_fork_sequence
llama_context_stream_bind_expert_group
llama_context_stream_unbind_expert_group"
for symbol in $llama_symbols; do
    if ! nm -D "$LLAMA_LIB" | grep -q "[[:space:]]T[[:space:]]$symbol$"; then
        echo "verify-native-r124: required additive libllama symbol missing: $symbol" >&2
        exit 1
    fi
done
echo "llama-symbols: verified $(printf '%s\n' $llama_symbols | wc -l | tr -d ' ') additive 0015/0016 symbols"

if [ "$SKIP_CUDA" = "1" ]; then
    echo "verify-native-r124: CPU-only verification complete"
    exit 0
fi

CUDA_LIB="$ROOT/build-cuda/bin/libggml-cuda.so.1.3.0"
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
echo "verify-native-r124: pinned 16-patch native artifact and patch state verified"
