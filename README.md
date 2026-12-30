# voice-isolator-rs

Isolate the voice from a recording with a single Rust binary and a
compact quantized model, on CPU or on NVIDIA CUDA GPUs. No Python,
no PyTorch, no native ML runtime, no network, no CUDA toolkit.

This is an independent Rust implementation of the Inworld Voice
Isolator v1.5 offline model (Apache-2.0) for its `foreground` and
`both` voice policies: a band-split dual-path network (transformer
and bidirectional Mamba blocks) over the 48 kHz STFT, with per-band
decoder heads predicting a bounded complex mask and residual.

## Usage

```sh
voice-isolator-rs song.mp3
voice-isolator-rs interview.m4a --policy both --json
voice-isolator-rs clip.flac -o voice.wav --background rest.wav --threads 4
voice-isolator-rs a.mp3 b.ogg c.wav --out-dir stems/ --jobs 2
voice-isolator-rs three-hour-talk.wav --resume   # after an interruption
voice-isolator-rs song.mp3 --device cuda        # every GPU, auto slots
```

Input formats are detected by content, not extension: WAV, MP3,
M4A/AAC/MP4, FLAC, OGG/Vorbis, AIFF and ALAC/CAF, at any sample
rate, mono or multichannel (channels are averaged). Unsupported or
damaged files fail with a clear error; a batch keeps going past a
failed file and reports it in the summary.

Recordings of any length stream window by window: decoding,
resampling, inference and WAV writing all move in bounded chunks,
so memory stays roughly constant whether the input is a minute or
ten hours. The voice and background stems are mono WAV at the
input sample rate and length and sum back to the input. Defaults:
`<input>.voice.wav` and `<input>.background.wav` beside the input,
or inside `--out-dir`.

Output format (`--output-format auto|float32|pcm16`): auto keeps
float32 for recordings up to 30 minutes (exact stem sum, no
clipping) and switches to 16-bit PCM beyond that, or when the
duration is unknown. Very long outputs use RF64 WAV headers past
the classic 4 GiB limit. Clipped samples in 16-bit output are
counted and reported, never silent.

Long runs checkpoint after every window (default on from
10 minutes, `--checkpoint` / `--no-checkpoint` to force): stems
grow in `.partial` files beside a `.checkpoint` state file, and
`--resume` continues an interrupted run exactly where it stopped
instead of starting over. A checkpoint that does not match the
input, model or options is rejected with the differing field
named. Checkpoints and partials are removed on success.

## Options

- `-o, --output <path>` voice output WAV (single input only)
- `--background <path>` background output WAV (single input only)
- `--no-background` skip the background stem
- `--out-dir <dir>` write stems into this directory (created if
  missing)
- `--jobs <n>` files processed in parallel (default 1; each job
  needs roughly 0.7 GB of RAM on top of the shared model)
- `--policy foreground|both` keep the main foreground voice only,
  or all voices
- `--model <path>` model file (`.viq` or the official
  `denoiser.safetensors`); default `models/denoiser-q4.viq` beside
  the executable, then `./models/denoiser-q4.viq`
- `--threads <n>` worker threads per file (default: all cores
  divided by `--jobs`)
- `--device auto|cpu|cuda|cuda:N[,M...]` compute device (default
  auto; see Devices below)
- `--batch <n>` windows computed in parallel across all devices
  (default: auto, one per compute slot)
- `--overlap <seconds>` window overlap (default 0.5)
- `--output-format auto|float32|pcm16` stem encoding (see above)
- `--checkpoint`, `--no-checkpoint`, `--resume` resume state (see
  above)
- `--json` print JSON-lines events on stdout: `file_start`,
  `progress` after every window (percent, elapsed, ETA, batch
  percent and ETA), `file_done` with run metrics, `file_error`,
  and a final `batch_done` summary
- `-h, --help`, `-V, --version`

## Devices

`--device auto` (the default) uses every supported NVIDIA GPU
(compute capability 7.5+, Turing and later) when the display driver
is present, and falls back to CPU with a clear warning otherwise;
`--device cuda` does the same, `cuda:N` or `cuda:N,M` picks GPUs,
and `--device cpu` forces CPU. The CUDA kernels are embedded PTX
JIT-compiled by the driver at runtime, so target machines need only
the NVIDIA driver, never a CUDA toolkit. Weights upload once per
GPU (fp16 tensor-core GEMMs with fp32 accumulation;
`VI_CUDA_PRECISION=fp32` selects plain fp32). Windows queue across
GPUs and parallel window slots per GPU scale with VRAM (one slot
per 4 GiB, capped at 4; a slot measured about 1.6 GiB peak on a
Tesla T4). `--batch` caps total windows in flight. A GPU that fails
setup is skipped with a warning; CPU takes over only when no GPU
works. The devices actually used are printed and reported in
`--json` events. Measured on the 22.4 s test song: Tesla T4
3.96 s process time (5.7x real time), NVIDIA L4 2.74 s (8.2x),
versus about 72 s on a 4-core Haswell CPU; voice output matched
the CPU reference at 102.5 dB SNR. On Linux the CUDA path needs a
glibc build (`scripts/build-linux-glibc.sh`); the static musl
package runs everywhere but cannot load the glibc driver library
and uses CPU. On Windows the same executable loads `nvcuda.dll`.

Progress with percent and ETA (from the measured rate) goes to
stderr, per file and for the batch, with a heartbeat between
windows. Exit codes: 0 every file succeeded, 1 any file failed
(the rest still complete), 2 usage error.

## Model

The shipped package carries `models/denoiser-q4.viq`, our own
mixed-precision quantization of the official checkpoint, derived
with the built-in converter (no Python):

```sh
voice-isolator-rs convert denoiser.safetensors models/denoiser-q4.viq --recipe mixed
```

Recipes: `mixed` (backbone q4, encoders and decoder heads q8),
`q4` (every matrix q4), `q8` (every matrix q8), `f32` (no
quantization). Quantization is symmetric block codes: blocks of 32
along the input dimension, one f32 scale per block. The vocals
branch of the checkpoint is not carried into `.viq` files; this
build covers the foreground and both policies. Passing the
official `denoiser.safetensors` with `--model` runs the fp32
reference path.

## Performance

Own AVX2/FMA kernels (packed GEMM, selective scan vectorized over
channels, fused activations and residual epilogues) with a scalar
fallback, parallelized with std threads. Measured numbers for the
reference machine are summarized in the project documentation.

## Building

```sh
cargo build --release
cargo test
scripts/package.sh   # dist/voice-isolator-rs/ with binary + model
```

The only third-party dependency is symphonia (pure Rust, MPL-2.0)
for audio decoding. Everything else — GEMM, scan, attention,
FFT/STFT, resampling, WAV I/O, quantization, JSON — is implemented
in this repository.

## License

Apache-2.0. Model weights are the official Inworld checkpoint under
the Apache License 2.0; see `NOTICE`.
