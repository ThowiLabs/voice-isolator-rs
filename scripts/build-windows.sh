#!/bin/sh
# Builds the Windows x86-64 exe with LLVM-MinGW UCRT inside a glibc
# container. Never use Debian MinGW GCC: it links the legacy
# msvcrt CRT and the exe dies before main on modern Windows.
set -eu
cd "$(dirname "$0")/.."
IMAGE=${VI_GLIBC_DOCKER_IMAGE:-rust:1-bookworm}
LLVM_MINGW_VERSION=20261215
LLVM_MINGW_SHA256=7f4e94c4c3a22644d55d161c15c3c0cb4aae2373a83af87e460bb8c0af7058be
docker run --rm -v "$PWD:/repo" -w /repo \
  -e LLVM_MINGW_VERSION="$LLVM_MINGW_VERSION" \
  -e LLVM_MINGW_SHA256="$LLVM_MINGW_SHA256" "$IMAGE" sh -c '
set -eu
cache=/repo/target/cuda-toolkit-cache
mkdir -p "$cache"
archive="llvm-mingw-${LLVM_MINGW_VERSION}-ucrt-ubuntu-22.04-x86_64.tar.xz"
if [ ! -d "$cache/llvm-mingw-${LLVM_MINGW_VERSION}-ucrt-ubuntu-22.04-x86_64" ]; then
  curl -fsSL -o "$cache/$archive" "https://github.com/mstorsjo/llvm-mingw/releases/download/${LLVM_MINGW_VERSION}/${archive}"
  echo "${LLVM_MINGW_SHA256}  $cache/$archive" | sha256sum -c -
  tar -xJf "$cache/$archive" -C "$cache"
fi
export PATH="$cache/llvm-mingw-${LLVM_MINGW_VERSION}-ucrt-ubuntu-22.04-x86_64/bin:$PATH"
rustup target add x86_64-pc-windows-gnullvm
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang
export CC_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-clang
export AR_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-ar
export RUSTFLAGS="-C target-feature=+crt-static -C link-arg=-mconsole"
CARGO_TARGET_DIR=/repo/target-gnu cargo build --release --target x86_64-pc-windows-gnullvm
'
echo "built: target-gnu/x86_64-pc-windows-gnullvm/release/voice-isolator-rs.exe"
