# AGENTS.md

- Rust workspace: `crates/voice-isolator-core` (inference, audio,
  CUDA) and `crates/voice-isolator-cli` (CLI, pipeline, executor,
  serve). Code, docs and commits in English.
- Only third-party dependency: symphonia (audio decoding). HTTP,
  JSON, GEMM, scan, attention, FFT/STFT and WAV I/O are in-repo.
- CUDA kernels: `crates/voice-isolator-core/cuda/kernels.cu`,
  compiled to the committed `kernels.ptx` (compute_75) by
  `scripts/build-cuda-ptx.sh`, embedded and JIT-compiled by the
  driver at runtime. Regenerate and commit the PTX when kernels
  change.
- Windows builds use LLVM-MinGW UCRT
  (`scripts/build-windows.sh`), never MinGW GCC: it links the
  legacy msvcrt CRT and the exe dies before main.
- Linux CUDA needs a glibc build (`scripts/build-linux-glibc.sh`);
  the static musl package is CPU-only by construction.
- Model file is not in git. Release workflows download the
  official Inworld checkpoint, convert it with the built-in
  `convert` subcommand and verify the `.viq` SHA256 before
  packaging it into every zip.
- Releases: bump `version` in the workspace `Cargo.toml`, then tag
  `vX.Y.Z` (or dispatch the Release workflow with the same
  version). No prereleases.
- Verify before claiming done: `cargo test --release`, run the
  exact binary, and for `serve` exercise upload, SSE progress to
  100% and stem download against a CLI reference.
