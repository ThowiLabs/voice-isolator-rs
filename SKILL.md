# voice-isolator-rs

Isolate the voice from a recording with one Rust binary and a
compact quantized model, on CPU or NVIDIA CUDA GPUs. Independent
Rust implementation of the Inworld Voice Isolator v1.5 offline
model (Apache-2.0), `foreground` and `both` policies.

## Use

```sh
voice-isolator-rs song.mp3                     # voice + background WAVs
voice-isolator-rs a.m4a b.flac --out-dir stems/ --json
voice-isolator-rs serve                        # web UI + API, :8765
```

- Inputs detected by content: WAV, MP3, M4A/AAC/MP4, FLAC,
  OGG/Vorbis, AIFF, ALAC/CAF, any sample rate or length (streaming,
  roughly constant memory, checkpoint/`--resume` for long runs).
- `--policy foreground|both`, `--device auto|cpu|cuda|cuda:N[,M]`
  (auto uses every supported GPU, CC 7.5+, and uses CPU when
  none exists, which is a normal state; explicit cuda errors
  without a GPU), `--batch`, `--threads`, `--jobs`, `--overlap`,
  `--output-format auto|float32|pcm16`.
- `--json` prints JSON-lines events with percent and ETA; exit
  codes 0 ok, 1 any file failed, 2 usage error.
- Model: `models/denoiser-q4.viq` beside the executable (shipped
  in every release zip), or `--model <path>` (`.viq` or the
  official `denoiser.safetensors`). Regenerate the quantized model
  with `voice-isolator-rs convert denoiser.safetensors
  models/denoiser-q4.viq --recipe mixed`.
- `serve` API: `POST /api/jobs?filename=&policy=&device=` raw
  audio body, `GET /api/jobs/<id>/events` SSE progress,
  `GET /api/jobs/<id>/voice|background`, `GET /api/health`,
  `GET /api/devices`. Localhost by default; no authentication.

Measured on a 22.4 s song: Tesla T4 3.96 s, NVIDIA L4 2.74 s,
2x T4 2.77 s, 4-core Haswell CPU about 72 s. Voice output matched
the CPU reference at 102.5 dB SNR on GPU.
