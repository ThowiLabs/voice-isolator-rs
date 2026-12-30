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
voice-isolator-rs serve                         # web UI + API on :8765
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

## Web UI and API (`serve`)

```sh
voice-isolator-rs serve            # http://127.0.0.1:8765/
voice-isolator-rs serve --port 9000 --device cuda
voice-isolator-rs serve --host 0.0.0.0   # expose to your LAN (warns)
```

`serve` starts a local web UI and JSON API from the same binary;
the page is embedded, there are no extra files or dependencies.
Drop a recording in the browser (or click to choose), pick the
voice policy and device, and watch a live waveform animation with
real percent, elapsed and ETA while it processes. When it finishes
you can play the voice and background stems in the page and
download each WAV. You can also record straight from the browser
microphone: the page captures PCM, encodes a WAV in the browser
and sends it through the same job flow, with a live level meter,
preview and discard before processing. Microphone access needs a
secure context: browsers allow it on `http://127.0.0.1` and
`https`, but usually block it on plain HTTP over the LAN, so
record on the machine running `serve` or upload a file instead.

The API underneath, for scripts and agents:

- `POST /api/jobs?filename=<name>&policy=foreground|both&device=auto|cpu|cuda`
  with the raw audio file as the request body; returns the job as
  JSON (`201`).
- `GET /api/jobs/<id>` job state as JSON: `status`
  (`queued`/`running`/`done`/`error`), `percent`, `eta_seconds`,
  `elapsed_seconds`, windows, device actually used, warnings and
  errors, and stem URLs when done.
- `GET /api/jobs/<id>/events` the same job JSON as server-sent
  progress events, updated twice a second until a terminal state.
- `GET /api/jobs/<id>/voice` and `GET /api/jobs/<id>/background`
  download the stems (`409` until the job is done). HTTP Range
  requests are supported (`206` with `Content-Range`), so the
  in-page players can seek forward and back.
- `DELETE /api/jobs/<id>` removes a queued, done or failed job and
  its files (`409` while running).
- `GET /api/health` and `GET /api/devices` version, model, CPU
  cores and detected CUDA GPUs.

Limits, by design: uploads are capped at 2 GiB (duration itself
streams, so hours of audio are fine), one file processes at a time
while further uploads queue (windows still run in parallel across
device slots), and job files live in a temp directory that is
deleted one hour after completion. The server binds `127.0.0.1` by
default; `--host 0.0.0.0` exposes the UI and API to your network,
so anyone who can reach it can upload files and use this machine's
CPU/GPU. There is no authentication.

## Downloads

Release zips are self-contained (binary plus
`models/denoiser-q4.viq`):

- `windows-amd64`: Windows x86-64, CPU and CUDA.
- `linux-amd64-glibc-cuda`: Linux x86-64 glibc, CPU and CUDA.
- `linux-amd64-musl-cpu`: static Linux x86-64, CPU only.
- `denoiser-q4.viq`: the quantized model on its own.

`SHA256SUMS` in each release covers every asset.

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
is present, and uses CPU otherwise: no GPU is a normal state, not
an error, reported as `cpu (no GPU found)`. `--device cuda`
requires a supported GPU and fails with a clear error without one;
`cuda:N` or `cuda:N,M` picks GPUs, and `--device cpu` forces CPU. The CUDA kernels are embedded PTX
JIT-compiled by the driver at runtime, so target machines need only
the NVIDIA driver, never a CUDA toolkit. Weights upload once per
GPU (fp16 tensor-core GEMMs with fp32 accumulation;
`VI_CUDA_PRECISION=fp32` selects plain fp32). Windows queue across
GPUs and parallel window slots per GPU scale with VRAM (one slot
per 4 GiB, capped at 4; a slot measured about 1.6 GiB peak on a
Tesla T4). `--batch` caps total windows in flight. A GPU that fails
setup is skipped with a warning; in auto mode CPU takes over when
no GPU works. The devices actually used are printed and reported in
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
