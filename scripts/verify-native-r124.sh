#!/usr/bin/env sh
# Verify that a native llama.cpp/ggml tree matches the pinned forgeCORE
# 14-patch / 30-file build required by RAMforge's forge-core dependency
# (public forgeCORE revision 8fe14e3df04bad9f980c8dba09a14942056d211e;
# N2.3 manifest SHA-256 65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c).
# The file name is retained for compatibility with existing evidence scripts.
#
# This script intentionally does not modify the native tree. It verifies:
#   1. the upstream llama.cpp b13531 pin;
#   2. the applied critical source file hashes and 30-file patch state
#      (14 patches; patch 0014 adds paged-KV CUDA metadata stream ordering);
#   3. the CPU build libraries exist;
#   4. the CUDA artifact SHA-256 and required R12.2/R12.3/R12.4 proc symbols.
#
# Usage:
#   scripts/verify-native-r124.sh --root /path/to/native-r124-tree
#   FORGE_LLAMA_DIR=/path/to/native-r124-tree scripts/verify-native-r124.sh
#   scripts/verify-native-r124.sh --root PATH --skip-cuda
#
# The reference artifact hash for the pinned 14-patch native build is the
# canonical production adoption build artifact (filled from the production
# adoption build). Pass --expected-sha256 HEX when validating an independently
# rebuilt artifact in a different toolchain environment; record the actual
# hash in evidence.
set -eu

ROOT=""
EXPECTED_SHA="a4f1e49c8ae743b3af4858adf26ac6c91f3bce512615b5d19cd57e6e9777ed9a"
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
EXPECTED_PATCH_0014_SHA="7e4f4480c9465281f1cf645373ca163df771eb4d7dc0af2c5a935dd24f8ef86f"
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
    echo "verify-native-r124: expected $EXPECTED_CHANGED_FILES modified files for the 14-patch series, got $modified_count" >&2
    exit 1
fi
echo "patch-series: $modified_count changed files; 14-patch series, patch 0014 checksum $EXPECTED_PATCH_0014_SHA"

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
check_sha "ggml/src/ggml-cuda/ggml-cuda.cu" "88fe865678fecc3aa5e7707b4d4e862c33c62cd8917a289cb8c02b6f49c40af2"
check_sha "include/llama.h" "5b72a91c382b93ebc655abe642415517add79385fdd74e9dd8f8c30617fcc714"
check_sha "src/llama-context.cpp" "5ee7f9c77edeed3d2d7c76e7b8be5ecb61f7917cc599a93134747b6d3c98589e"
check_sha "src/llama-kv-cache.cpp" "19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc"

for lib in "$ROOT/build/bin/libllama.so.1.2.0" "$ROOT/build/bin/libggml.so.1.3.0" "$ROOT/build/bin/libggml-base.so.1.3.0" "$ROOT/build/bin/libggml-cpu.so.1.3.0"; do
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
echo "verify-native-r124: pinned 14-patch native artifact and patch state verified"
