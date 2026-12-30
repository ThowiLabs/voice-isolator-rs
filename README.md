# voice-isolator-rs

Isolate the voice from a recording, entirely on CPU, with a single
Rust binary and a compact quantized model. No Python, no PyTorch, no
native ML runtime, no network.

This is an independent Rust implementation of the Inworld Voice
Isolator v1.5 offline model (Apache-2.0) for its `foreground` and
`both` voice policies: a band-split dual-path network (transformer
and bidirectional Mamba blocks) over the 48 kHz STFT, with per-band
decoder heads predicting a bounded complex mask and residual.

## Usage

```sh
voice-isolator-rs song.mp3
voice-isolator-rs interview.wav --policy both --json
voice-isolator-rs clip.wav -o voice.wav --background rest.wav --threads 4
voice-isolator-rs clip.wav --no-background
```

Input is MP3 or WAV (any sample rate, mono or stereo; channels are
averaged). The voice and background stems are written as mono
float32 WAV at the input sample rate and length, and sum back to the
input exactly. Defaults: `<input>.voice.wav` and
`<input>.background.wav` beside the input.

Options:

- `-o, --output <path>` voice output path
- `--background <path>` background output path
- `--no-background` skip the background stem
- `--policy foreground|both` keep the main foreground voice only, or
  all voices
- `--model <path>` model file (`.viq` or the official
  `denoiser.safetensors`); default `models/denoiser-q4.viq` beside
  the executable, then `./models/denoiser-q4.viq`
- `--threads <n>` worker threads (default: all cores)
- `--json` print run metrics as JSON on stdout (duration, load and
  process seconds, realtime factor, RMS/peak per stem)
- `-h, --help`, `-V, --version`

Exit codes: 0 success, 1 runtime error, 2 usage error. Progress and
human-readable results go to stderr.

## Model

The shipped package carries `models/denoiser-q4.viq`, our own
mixed-precision quantization of the official checkpoint, derived
with the built-in converter (no Python):

```sh
voice-isolator-rs convert denoiser.safetensors models/denoiser-q4.viq --recipe mixed
```

Recipes: `mixed` (backbone q4, encoders and decoder heads q8, norms,
biases, embeddings and Mamba rates f32), `q4` (every matrix q4),
`q8` (every matrix q8), `f32` (no quantization). Quantization is
symmetric block codes: blocks of 32 along the input dimension, one
f32 scale per block. The vocals branch of the checkpoint is not
carried into `.viq` files; this build covers the foreground and both
policies. Passing the official `denoiser.safetensors` with `--model`
runs the fp32 reference path.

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
for MP3 decoding. Everything else — GEMM, scan, attention, FFT/STFT,
resampling, WAV I/O, quantization, JSON — is implemented in this
repository.

## License

Apache-2.0. Model weights are the official Inworld checkpoint under
the Apache License 2.0; see `NOTICE`.
