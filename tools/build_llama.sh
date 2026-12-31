#!/usr/bin/env bash
# Linux build of the patched llama.cpp in ./llama.cpp (same CMake options as tools/build_llama.bat).
# Run tools/setup_llama.sh first: it clones llama.cpp, applies the patch and calls this script.
#
#   bash tools/build_llama.sh                 # build llama-server, llama-bench, llama-cli
#   CMAKE_CUDA_ARCHITECTURES=86 bash tools/build_llama.sh
#   JOBS=4 bash tools/build_llama.sh          # fewer parallel jobs (less RAM while compiling)
#   bash tools/build_llama.sh --clean         # delete the build dir first (needed after changing the arch)
#
# Needs: CUDA toolkit 12.x or newer (nvcc), CMake 3.24+ (for "native"), a C++17 compiler (g++ or clang++).
# Ninja is used if installed, otherwise Make.
# Output: llama.cpp/build/bin/llama-server
#
# CMAKE_CUDA_ARCHITECTURES defaults to "native" (the GPU in this machine). Set it yourself when
# building on a machine without a GPU or for another card, e.g. 75 (RTX 20xx), 86 (RTX 30xx),
# 89 (RTX 40xx), 120 (RTX 50xx). Several at once: "86;89".
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
SRC="$ROOT/llama.cpp"
BUILD="$SRC/build"
ARCH="${CMAKE_CUDA_ARCHITECTURES:-native}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if [ "${1:-}" = "--clean" ]; then
    echo "Removing $BUILD"
    rm -rf "$BUILD"
    shift
fi

if [ ! -f "$SRC/CMakeLists.txt" ]; then
    echo "error: llama.cpp source not found at $SRC (run tools/setup_llama.sh)" >&2
    exit 1
fi

# Find nvcc: PATH first, then CUDA_PATH / CUDA_HOME, then the usual install dir.
if ! command -v nvcc >/dev/null 2>&1; then
    for d in "${CUDA_PATH:-}" "${CUDA_HOME:-}" /usr/local/cuda; do
        if [ -n "$d" ] && [ -x "$d/bin/nvcc" ]; then
            export PATH="$d/bin:$PATH"
            break
        fi
    done
fi
if ! command -v nvcc >/dev/null 2>&1; then
    echo "error: nvcc not found. Install the CUDA toolkit (12.x or newer) and put its bin dir on PATH," >&2
    echo "       or set CUDA_HOME=/usr/local/cuda-12.x" >&2
    exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
    echo "error: cmake not found (e.g. sudo apt install cmake)" >&2
    exit 1
fi

echo "nvcc:  $(command -v nvcc) ($(nvcc --version | grep -o 'release [0-9.]*' || true))"
echo "arch:  $ARCH"
echo "jobs:  $JOBS"

GEN=()
if command -v ninja >/dev/null 2>&1; then
    GEN=(-G Ninja)
fi

# A build dir copied from another machine (e.g. the Windows one) cannot be reused.
if [ -f "$BUILD/CMakeCache.txt" ]; then
    CACHED_SRC="$(grep -E '^CMAKE_HOME_DIRECTORY:' "$BUILD/CMakeCache.txt" | cut -d= -f2- || true)"
    if [ -n "$CACHED_SRC" ] && [ "$(cd "$CACHED_SRC" 2>/dev/null && pwd || echo x)" != "$SRC" ]; then
        echo "error: $BUILD was configured for another source dir ($CACHED_SRC)." >&2
        echo "       Run again with --clean." >&2
        exit 1
    fi
fi

# Configure once. If you change the arch, run with --clean (CMake caches it).
if [ ! -f "$BUILD/CMakeCache.txt" ]; then
    cmake -S "$SRC" -B "$BUILD" ${GEN[@]+"${GEN[@]}"} \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
        -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DGGML_NATIVE="${GGML_NATIVE:-ON}"
fi

cmake --build "$BUILD" --config Release -j "$JOBS" --target llama-server llama-bench llama-cli "$@"

echo
echo "Built: $BUILD/bin/llama-server"
