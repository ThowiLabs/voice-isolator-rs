#!/bin/sh
# Regenerates crates/voice-isolator-core/cuda/kernels.ptx from
# kernels.cu. The PTX is embedded in the binary and JIT-compiled by
# the display driver at runtime, so target machines need no CUDA
# toolkit, only the driver. compute_75 covers Turing (T4) and the
# driver JITs forward to Ampere/Ada/Hopper and later.
#
# Toolchain routes, in order:
#   1. $NVCC or an nvcc on PATH (a local CUDA toolkit).
#   2. Pinned NVIDIA redistributable nvcc components downloaded into
#      target/cuda-toolkit-cache, run inside a glibc container
#      ($VI_CUDA_DOCKER_IMAGE, default a glibc container; the nvcc
#      binaries are glibc-linked and do not run on Alpine/musl).
set -eu
cd "$(dirname "$0")/.."
SRC=crates/voice-isolator-core/cuda/kernels.cu
OUT=crates/voice-isolator-core/cuda/kernels.ptx
FLAGS="-O3 -arch=compute_75 -code=compute_75 -ptx"

if [ -n "${NVCC:-}" ] || command -v nvcc >/dev/null 2>&1; then
    ${NVCC:-nvcc} $FLAGS "$SRC" -o "$OUT"
    echo "wrote $OUT ($(wc -c < "$OUT") bytes)"
    exit 0
fi

CACHE=target/cuda-toolkit-cache
mkdir -p "$CACHE/toolkit"
BASE=https://developer.download.nvidia.com/compute/cuda/redist
fetch() {
    file=$(basename "$1")
    if [ ! -f "$CACHE/$file" ]; then
        curl -fsSL -o "$CACHE/$file" "$BASE/$1"
    fi
    echo "$2  $CACHE/$file" | sha256sum -c - >/dev/null
    tar -xJf "$CACHE/$file" -C "$CACHE/toolkit" --strip-components=1
}
fetch cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.4.131-archive.tar.xz \
    7ffba1ada0e4b8c17e451ac7a60d386aa2642ecd08d71202a0b100c98bd74681
fetch cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.4.127-archive.tar.xz \
    0483bff9a36e7a44465db3cd42874f6f70f019297dcf803fbefcbf58d7448c8f
fetch cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.4.127-archive.tar.xz \
    e1636f27a142d24e73dfd831c54bbf5575b498fd5900648d7372fae46f824fdf

IMAGE=${VI_CUDA_DOCKER_IMAGE:-rust:1-bookworm}
docker run --rm -v "$PWD:/repo" -v "$PWD/$CACHE/toolkit:/tk" "$IMAGE" \
    sh -c "/tk/bin/nvcc $FLAGS /repo/$SRC -o /repo/$OUT"
echo "wrote $OUT ($(wc -c < "$OUT") bytes)"
