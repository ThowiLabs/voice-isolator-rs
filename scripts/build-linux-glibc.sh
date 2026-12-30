#!/bin/sh
# Builds the glibc Linux binary (target-glibc/release/) inside a
# glibc container. Required for the CUDA path on Linux: the NVIDIA
# driver library is glibc-linked and a static musl binary cannot
# dlopen it (it falls back to CPU with a warning instead).
set -eu
cd "$(dirname "$0")/.."
IMAGE=${VI_GLIBC_DOCKER_IMAGE:-rust:1-bookworm}
docker run --rm -v "$PWD:/repo" -w /repo "$IMAGE" \
    sh -c 'CARGO_TARGET_DIR=/repo/target-glibc cargo build --release'
echo "built: target-glibc/release/voice-isolator-rs"
