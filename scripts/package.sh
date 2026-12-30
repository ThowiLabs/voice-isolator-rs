#!/bin/sh
# Builds the self-contained package: binary + quantized model.
set -eu
cd "$(dirname "$0")/.."
RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --offline
mkdir -p dist/voice-isolator-rs/models
cp target/release/voice-isolator-rs dist/voice-isolator-rs/
if [ ! -f models/denoiser-q4.viq ]; then
    ./target/release/voice-isolator-rs convert models/denoiser.safetensors models/denoiser-q4.viq --recipe mixed
fi
cp models/denoiser-q4.viq dist/voice-isolator-rs/models/
cp README.md LICENSE NOTICE dist/voice-isolator-rs/
echo "package ready: dist/voice-isolator-rs/"
du -sh dist/voice-isolator-rs
