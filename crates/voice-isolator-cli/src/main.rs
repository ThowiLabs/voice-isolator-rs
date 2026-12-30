//! voice-isolator-rs: CPU-only voice isolation CLI.
//!
//! Exit codes: 0 success, 1 runtime error (including a batch where
//! any file failed), 2 usage error. Human progress goes to stderr;
//! --json prints structured JSON-lines events on stdout.

mod executor;
mod pipeline;
mod serve;

use pipeline::{
    process_file, CheckpointMode, FileEvent, FileJob, FileResult, OutputFormatChoice,
};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use voice_isolator_core::audio::{probe_audio, WavFormat};
use voice_isolator_core::json::quote;
use executor::{cpu_specs, cuda_spec, SlotSpec, WindowPool};
use voice_isolator_core::{
    convert_model, kernels, precision_from_env, probe_gpus, DeviceChoice, GpuEngine, Model,
    Policy, Recipe,
};

pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");

const HELP: &str = "\
voice-isolator-rs - isolate the voice from a recording, CPU or CUDA GPU

USAGE:
    voice-isolator-rs <input> [<input> ...] [options]
    voice-isolator-rs serve [--host <addr>] [--port <n>] [--model <path>]
                            [--device <name>] [--threads <n>] [--batch <n>]
    voice-isolator-rs convert <denoiser.safetensors> <model.viq> [--recipe mixed|q4|q8|f32] [--json]

SERVE:
    Starts a local web UI and JSON API (default http://127.0.0.1:8765/).
    Drop a recording in the browser, watch live percent and ETA, then
    play and download the voice and background stems. API: POST
    /api/jobs?filename=<name>&policy=foreground|both&device=auto|cpu|cuda
    with the raw audio as body, GET /api/jobs/<id>/events (progress
    server-sent events), GET /api/jobs/<id>/voice and /background,
    GET /api/health and /api/devices, DELETE /api/jobs/<id>. Uploads
    are capped at 2 GiB, one file processes at a time (the rest
    queue), and job files are deleted one hour after completion.
    --host defaults to 127.0.0.1; binding another address exposes
    the UI and API to that network and prints a warning.

Input formats, detected by content (not extension): WAV, MP3,
M4A/AAC/MP4, FLAC, OGG/Vorbis, AIFF, ALAC/CAF. Any sample rate,
mono or multichannel (channels are averaged). Recordings of any
length stream window by window with roughly constant memory.

OPTIONS:
    -o, --output <path>       Voice output WAV (single input only;
                              default: <input>.voice.wav)
        --background <path>   Background output WAV (single input
                              only; default: <input>.background.wav)
        --no-background       Do not write the background stem
        --out-dir <dir>       Write stems into this directory
                              (created if missing)
        --jobs <n>            Files processed in parallel
                              (default: 1; each job needs roughly
                              0.7 GB of RAM on top of the model)
        --policy <name>       foreground (default) or both
        --model <path>        Model file (.viq or denoiser.safetensors).
                              Default: models/denoiser-q4.viq beside the
                              executable, then ./models/denoiser-q4.viq
        --threads <n>         Worker threads per file (default: all
                              cores divided by --jobs)
        --device <name>       auto (default), cpu, cuda, cuda:N or
                              cuda:N,M. Auto uses every supported
                              CUDA GPU (compute capability 7.5+) when
                              the NVIDIA driver is present and uses
                              CPU otherwise (a normal state, not an
                              error). Explicit cuda requires a
                              supported GPU and fails clearly without
                              one. Windows are queued across
                              GPUs; parallel windows per GPU scale
                              with VRAM. The devices actually used
                              are reported in --json events
        --batch <n>           Windows computed in parallel across
                              all devices (default: auto, one per
                              compute slot)
        --overlap <seconds>   Window overlap (default: 0.5, model
                              config is 2; smaller is faster)
        --output-format <f>   auto (default), float32 or pcm16.
                              Auto keeps float32 up to 30 minutes
                              and uses 16-bit PCM beyond that, or
                              when the duration is unknown. Very
                              long outputs use RF64 WAV headers.
        --checkpoint          Save a resume checkpoint after every
                              window (default: on for recordings
                              of 10 minutes or more)
        --no-checkpoint       Never write checkpoints
        --resume              Continue from the checkpoint left by
                              an interrupted run
        --json                Print JSON-lines events on stdout:
                              file_start, progress (per window,
                              with percent and ETA), file_done,
                              file_error and a final batch_done
    -h, --help                Show this help
    -V, --version             Show the version

The voice and background stems are mono WAV at the input sample
rate and length and sum back to the input. Progress with percent
and ETA goes to stderr. In a batch one failure does not stop the
rest; the exit code is 0 when every file succeeded, 1 when any
file failed, 2 for usage errors.
";

struct Args {
    inputs: Vec<PathBuf>,
    output: Option<PathBuf>,
    background: Option<PathBuf>,
    no_background: bool,
    out_dir: Option<PathBuf>,
    jobs: usize,
    policy: Policy,
    overlap: Option<f64>,
    model: Option<PathBuf>,
    threads: usize,
    device: DeviceChoice,
    batch: usize,
    output_format: OutputFormatChoice,
    checkpoint: CheckpointMode,
    resume: bool,
    json: bool,
}

enum Parsed {
    Run(Args),
    Serve(serve::ServeArgs),
    Convert { input: PathBuf, output: PathBuf, recipe: Recipe, json: bool },
    Help,
    Version,
}

fn usage_error(msg: &str) -> String {
    format!("error: {msg}\n\n{HELP}")
}

fn stem_path(input: &Path, suffix: &str, out_dir: Option<&Path>) -> PathBuf {
    let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
    let name = format!("{stem}.{suffix}.wav");
    match out_dir {
        Some(dir) => dir.join(name),
        None => match input.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join(name),
            _ => PathBuf::from(name),
        },
    }
}

fn absolute_lexical(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Output paths a run would write, in input order (voice, then
/// background when enabled). Used for collision checks up front.
fn planned_outputs(args: &Args) -> Vec<(PathBuf, Option<PathBuf>)> {
    args.inputs
        .iter()
        .map(|input| {
            let voice = if args.inputs.len() == 1 {
                args.output
                    .clone()
                    .unwrap_or_else(|| stem_path(input, "voice", args.out_dir.as_deref()))
            } else {
                stem_path(input, "voice", args.out_dir.as_deref())
            };
            let background = if args.no_background {
                None
            } else if args.inputs.len() == 1 && args.background.is_some() {
                args.background.clone()
            } else {
                Some(stem_path(input, "background", args.out_dir.as_deref()))
            };
            (voice, background)
        })
        .collect()
}

fn validate_args(args: &Args) -> Result<(), String> {
    if args.inputs.is_empty() {
        return Err(usage_error("missing input file"));
    }
    if args.inputs.len() > 1 && args.output.is_some() {
        return Err(usage_error("--output only works with a single input; use --out-dir for batches"));
    }
    if args.inputs.len() > 1 && args.background.is_some() {
        return Err(usage_error("--background only works with a single input; use --out-dir for batches"));
    }
    if args.out_dir.is_some() && (args.output.is_some() || args.background.is_some()) {
        return Err(usage_error("--out-dir cannot be combined with --output or --background"));
    }
    if args.no_background && args.background.is_some() {
        return Err(usage_error("--background and --no-background cannot be combined"));
    }
    if args.resume && args.checkpoint == CheckpointMode::Off {
        return Err(usage_error("--resume and --no-checkpoint cannot be combined"));
    }
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let inputs: HashSet<PathBuf> = args.inputs.iter().map(|p| absolute_lexical(p)).collect();
    for (voice, background) in planned_outputs(args) {
        for output in std::iter::once(&voice).chain(background.iter()) {
            let key = absolute_lexical(output);
            if inputs.contains(&key) {
                return Err(usage_error(&format!(
                    "output {} would overwrite an input file",
                    output.display()
                )));
            }
            if !seen.insert(key) {
                return Err(usage_error(&format!(
                    "two stems would be written to {}; rename inputs or use separate --out-dir runs",
                    output.display()
                )));
            }
        }
    }
    Ok(())
}

fn parse_args(argv: &[String]) -> Result<Parsed, String> {
    if argv.is_empty() {
        return Err(usage_error("missing input file"));
    }
    match argv[0].as_str() {
        "-h" | "--help" => return Ok(Parsed::Help),
        "-V" | "--version" => return Ok(Parsed::Version),
        "convert" => {
            let mut positional: Vec<PathBuf> = Vec::new();
            let mut recipe = Recipe::Mixed;
            let mut json = false;
            let mut i = 1;
            while i < argv.len() {
                match argv[i].as_str() {
                    "--recipe" => {
                        i += 1;
                        let value = argv.get(i).ok_or_else(|| usage_error("--recipe needs a value"))?;
                        recipe = Recipe::from_name(value).map_err(|e| usage_error(&e.to_string()))?;
                    }
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(Parsed::Help),
                    other if other.starts_with('-') => {
                        return Err(usage_error(&format!("unknown option '{other}'")));
                    }
                    other => positional.push(PathBuf::from(other)),
                }
                i += 1;
            }
            if positional.len() != 2 {
                return Err(usage_error("convert needs <denoiser.safetensors> and <model.viq>"));
            }
            return Ok(Parsed::Convert { input: positional[0].clone(), output: positional[1].clone(), recipe, json });
        }
        "serve" => {
            let mut serve_args = serve::ServeArgs {
                host: "127.0.0.1".to_string(),
                port: 8765,
                model: None,
                device: DeviceChoice::Auto,
                threads: 0,
                batch: 0,
            };
            let mut i = 1;
            while i < argv.len() {
                let arg = argv[i].clone();
                let mut value = |name: &str| -> Result<String, String> {
                    i += 1;
                    argv.get(i).cloned().ok_or_else(|| usage_error(&format!("{name} needs a value")))
                };
                match arg.as_str() {
                    "--host" => serve_args.host = value("--host")?,
                    "--port" => {
                        let v = value("--port")?;
                        serve_args.port = v
                            .parse::<u16>()
                            .ok()
                            .filter(|n| *n >= 1)
                            .ok_or_else(|| usage_error("--port needs an integer between 1 and 65535"))?;
                    }
                    "--model" => serve_args.model = Some(PathBuf::from(value("--model")?)),
                    "--device" => {
                        let v = value("--device")?;
                        serve_args.device =
                            DeviceChoice::parse(&v).map_err(|e| usage_error(&e))?;
                    }
                    "--threads" => {
                        let v = value("--threads")?;
                        serve_args.threads = v
                            .parse::<usize>()
                            .ok()
                            .filter(|n| *n >= 1)
                            .ok_or_else(|| usage_error("--threads needs a positive integer"))?;
                    }
                    "--batch" => {
                        let v = value("--batch")?;
                        serve_args.batch = v
                            .parse::<usize>()
                            .ok()
                            .filter(|n| (1..=64).contains(n))
                            .ok_or_else(|| usage_error("--batch needs an integer between 1 and 64"))?;
                    }
                    "-h" | "--help" => return Ok(Parsed::Help),
                    other => {
                        return Err(usage_error(&format!("unknown serve option '{other}'")));
                    }
                }
                i += 1;
            }
            return Ok(Parsed::Serve(serve_args));
        }
        _ => {}
    }
    let mut args = Args {
        inputs: Vec::new(),
        output: None,
        background: None,
        no_background: false,
        out_dir: None,
        jobs: 1,
        policy: Policy::Foreground,
        overlap: Some(0.5),
        model: None,
        threads: 0,
        device: DeviceChoice::Auto,
        batch: 0,
        output_format: OutputFormatChoice::Auto,
        checkpoint: CheckpointMode::Auto,
        resume: false,
        json: false,
    };
    let mut i = 0;
    let mut positional_only = false;
    while i < argv.len() {
        let arg = argv[i].as_str();
        if positional_only {
            args.inputs.push(PathBuf::from(arg));
            i += 1;
            continue;
        }
        let mut value = |name: &str| -> Result<String, String> {
            i += 1;
            argv.get(i).cloned().ok_or_else(|| usage_error(&format!("{name} needs a value")))
        };
        match arg {
            "--" => positional_only = true,
            "-h" | "--help" => return Ok(Parsed::Help),
            "-V" | "--version" => return Ok(Parsed::Version),
            "-o" | "--output" => args.output = Some(PathBuf::from(value("--output")?)),
            "--background" => args.background = Some(PathBuf::from(value("--background")?)),
            "--no-background" => args.no_background = true,
            "--out-dir" => args.out_dir = Some(PathBuf::from(value("--out-dir")?)),
            "--jobs" => {
                let v = value("--jobs")?;
                args.jobs = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=16).contains(n))
                    .ok_or_else(|| usage_error("--jobs needs an integer between 1 and 16"))?;
            }
            "--policy" => {
                let v = value("--policy")?;
                args.policy = Policy::from_name(&v).map_err(|e| usage_error(&e.to_string()))?;
            }
            "--model" => args.model = Some(PathBuf::from(value("--model")?)),
            "--overlap" => {
                let v = value("--overlap")?;
                let parsed: f64 = v
                    .parse()
                    .map_err(|_| usage_error("--overlap needs a number of seconds"))?;
                if !(0.0..=4.0).contains(&parsed) {
                    return Err(usage_error("--overlap must be between 0 and 4 seconds"));
                }
                args.overlap = Some(parsed);
            }
            "--threads" => {
                let v = value("--threads")?;
                args.threads = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .ok_or_else(|| usage_error("--threads needs a positive integer"))?;
            }
            "--output-format" => {
                let v = value("--output-format")?;
                args.output_format = match v.as_str() {
                    "auto" => OutputFormatChoice::Auto,
                    _ => OutputFormatChoice::Fixed(
                        WavFormat::from_name(&v).map_err(|e| usage_error(&e.to_string()))?,
                    ),
                };
            }
            "--device" => {
                let v = value("--device")?;
                args.device = DeviceChoice::parse(&v).map_err(|e| usage_error(&e))?;
            }
            "--batch" => {
                let v = value("--batch")?;
                args.batch = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=64).contains(n))
                    .ok_or_else(|| usage_error("--batch needs an integer between 1 and 64"))?;
            }
            "--checkpoint" => args.checkpoint = CheckpointMode::On,
            "--no-checkpoint" => args.checkpoint = CheckpointMode::Off,
            "--resume" => args.resume = true,
            "--json" => args.json = true,
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(usage_error(&format!("unknown option '{other}'")));
            }
            other => args.inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }
    validate_args(&args)?;
    Ok(Parsed::Run(args))
}

pub(crate) fn default_model_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("denoiser-q4.viq"));
            candidates.push(dir.join("denoiser-q4.viq"));
            candidates.push(dir.join("models").join("denoiser.safetensors"));
        }
    }
    candidates.push(PathBuf::from("models/denoiser-q4.viq"));
    candidates.push(PathBuf::from("models/denoiser.safetensors"));
    candidates.into_iter().find(|p| p.is_file())
}

/// Peak resident set size of this process in MiB (Linux /proc).
fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix("VmHWM:")?
                    .split_whitespace()
                    .next()?
                    .parse::<f64>()
                    .ok()
            })
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

fn fmt_clock(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "--:--".to_string();
    }
    let total = seconds.round() as u64;
    let (h, m, s) = (total / 3600, (total % 3600) / 60, total % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

pub(crate) fn eta_seconds(elapsed: f64, fraction: f64) -> Option<f64> {
    if fraction > 0.01 && fraction < 1.0 {
        Some(elapsed / fraction - elapsed)
    } else if fraction >= 1.0 {
        Some(0.0)
    } else {
        None
    }
}

fn batch_exit_code(failed: usize) -> i32 {
    if failed == 0 { 0 } else { 1 }
}

struct ReporterState {
    started: Instant,
    durations: Vec<Option<f64>>,
    fractions: Vec<f64>,
    active: Vec<bool>,
    finished: Vec<bool>,
    last_print: Instant,
}

struct Reporter {
    json: bool,
    total_files: usize,
    model_path: String,
    model_format: String,
    policy: String,
    load_seconds: f64,
    threads_per_file: usize,
    jobs: usize,
    device: String,
    device_warning: Option<String>,
    state: Mutex<ReporterState>,
}

impl Reporter {
    fn new(
        json: bool,
        durations: Vec<Option<f64>>,
        model_path: &Path,
        model_format: &str,
        policy: Policy,
        load_seconds: f64,
        threads_per_file: usize,
        jobs: usize,
        device: String,
        device_warning: Option<String>,
    ) -> Reporter {
        let total_files = durations.len();
        Reporter {
            json,
            total_files,
            model_path: model_path.display().to_string(),
            model_format: model_format.to_string(),
            policy: policy.name().to_string(),
            load_seconds,
            threads_per_file,
            jobs,
            device,
            device_warning,
            state: Mutex::new(ReporterState {
                started: Instant::now(),
                durations,
                fractions: vec![0.0; total_files],
                active: vec![false; total_files],
                finished: vec![false; total_files],
                last_print: Instant::now(),
            }),
        }
    }

    fn print_json(&self, line: String) {
        let mut stdout = std::io::stdout().lock();
        let _ = writeln!(stdout, "{line}");
        let _ = stdout.flush();
    }

    /// Batch completion 0.0..=1.0, weighted by duration when every
    /// duration is known, by file otherwise.
    fn global_fraction(state: &ReporterState) -> f64 {
        if state.durations.iter().all(|d| d.is_some()) {
            let total: f64 = state.durations.iter().map(|d| d.unwrap()).sum();
            if total > 0.0 {
                let done: f64 = state
                    .durations
                    .iter()
                    .zip(&state.fractions)
                    .map(|(d, f)| d.unwrap() * f)
                    .sum();
                return (done / total).clamp(0.0, 1.0);
            }
        }
        if state.fractions.is_empty() {
            return 1.0;
        }
        (state.fractions.iter().sum::<f64>() / state.fractions.len() as f64).clamp(0.0, 1.0)
    }

    fn file_event(&self, index: usize, input: &Path, event: FileEvent) {
        let mut state = self.state.lock().unwrap();
        match event {
            FileEvent::Started(start) => {
                state.active[index] = true;
                if state.durations[index].is_none() {
                    state.durations[index] = start.info.duration_seconds();
                }
                state.last_print = Instant::now();
                if self.json {
                    self.print_json(format!(
                        "{{\"event\":\"file_start\",\"index\":{},\"total_files\":{},\"input\":{},\"input_format\":{},\"sample_rate\":{},\"channels\":{},\"duration_seconds\":{},\"output_format\":{},\"resumed\":{},\"windows_total\":{},\"device\":{}}}",
                        index + 1,
                        self.total_files,
                        quote(&input.display().to_string()),
                        quote(&start.info.format),
                        start.info.sample_rate,
                        start.info.channels,
                        start.info.duration_seconds().map(|d| format!("{d:.3}")).unwrap_or_else(|| "null".into()),
                        quote(start.output_format.name()),
                        start.resumed,
                        start.windows_total.map(|n| n.to_string()).unwrap_or_else(|| "null".into()),
                        quote(&self.device),
                    ));
                } else {
                    let duration = start
                        .info
                        .duration_seconds()
                        .map(|d| format!("{d:.2} s"))
                        .unwrap_or_else(|| "unknown length".to_string());
                    eprintln!(
                        "[{}/{}] {} ({}, {} Hz, {} channel{}, {}){}",
                        index + 1,
                        self.total_files,
                        input.display(),
                        duration,
                        start.info.sample_rate,
                        start.info.channels,
                        if start.info.channels == 1 { "" } else { "s" },
                        start.info.format,
                        if start.resumed { " [resumed from checkpoint]" } else { "" },
                    );
                }
            }
            FileEvent::Progress(progress) => {
                if let Some(fraction) = progress.fraction {
                    state.fractions[index] = fraction;
                }
                let global = Self::global_fraction(&state);
                let batch_elapsed = state.started.elapsed().as_secs_f64();
                let file_eta = progress
                    .fraction
                    .and_then(|f| eta_seconds(progress.elapsed_seconds, f));
                // A resumed single file starts at a high fraction,
                // so batch elapsed would understate the ETA; the
                // file ETA already includes the earlier segment.
                let batch_eta = if self.total_files == 1 {
                    file_eta
                } else {
                    eta_seconds(batch_elapsed, global)
                };
                state.last_print = Instant::now();
                if self.json {
                    self.print_json(format!(
                        "{{\"event\":\"progress\",\"index\":{},\"total_files\":{},\"input\":{},\"windows_done\":{},\"windows_total\":{},\"percent\":{},\"elapsed_seconds\":{:.3},\"eta_seconds\":{},\"batch_percent\":{:.1},\"batch_eta_seconds\":{}}}",
                        index + 1,
                        self.total_files,
                        quote(&input.display().to_string()),
                        progress.windows_done,
                        progress.windows_total.map(|n| n.to_string()).unwrap_or_else(|| "null".into()),
                        progress.fraction.map(|f| format!("{:.1}", f * 100.0)).unwrap_or_else(|| "null".into()),
                        progress.elapsed_seconds,
                        file_eta.map(|e| format!("{e:.1}")).unwrap_or_else(|| "null".into()),
                        global * 100.0,
                        batch_eta.map(|e| format!("{e:.1}")).unwrap_or_else(|| "null".into()),
                    ));
                } else {
                    let percent = progress
                        .fraction
                        .map(|f| format!("{:.0}%", f * 100.0))
                        .unwrap_or_else(|| "--%".to_string());
                    let windows = match progress.windows_total {
                        Some(total) => format!("window {}/{total}", progress.windows_done),
                        None => format!("window {}", progress.windows_done),
                    };
                    eprintln!(
                        "[{}/{}] {} {} {} elapsed {} eta {} | batch {:.0}% eta {}",
                        index + 1,
                        self.total_files,
                        input.display(),
                        percent,
                        windows,
                        fmt_clock(progress.elapsed_seconds),
                        file_eta.map(fmt_clock).unwrap_or_else(|| "--:--".into()),
                        global * 100.0,
                        batch_eta.map(fmt_clock).unwrap_or_else(|| "--:--".into()),
                    );
                }
            }
        }
    }

    fn file_done(&self, index: usize, result: &FileResult) {
        let mut state = self.state.lock().unwrap();
        state.active[index] = false;
        state.finished[index] = true;
        state.fractions[index] = 1.0;
        state.last_print = Instant::now();
        let rtf = if result.process_seconds > 0.0 {
            result.duration_seconds / result.process_seconds
        } else {
            0.0
        };
        if self.json {
            self.print_json(format!(
                "{{\"event\":\"file_done\",\"index\":{},\"total_files\":{},\"input\":{},\"output\":{},\"background\":{},\"policy\":{},\"model\":{},\"model_format\":{},\"input_format\":{},\"output_format\":{},\"sample_rate\":{},\"channels\":{},\"duration_seconds\":{:.3},\"load_seconds\":{:.3},\"process_seconds\":{:.3},\"realtime_factor\":{:.3},\"threads\":{},\"jobs\":{},\"device\":{},\"windows\":{},\"peak_rss_mb\":{:.1},\"voice_rms\":{:.6},\"voice_peak\":{:.6},\"background_rms\":{:.6},\"background_peak\":{:.6},\"clipped_samples\":{},\"skipped_packets\":{},\"resumed\":{},\"warning\":{}}}",
                index + 1,
                self.total_files,
                quote(&result.input.display().to_string()),
                quote(&result.output.display().to_string()),
                result.background.as_ref().map(|p| quote(&p.display().to_string())).unwrap_or_else(|| "null".into()),
                quote(&self.policy),
                quote(&self.model_path),
                quote(&self.model_format),
                quote(&result.input_format),
                quote(result.output_format.name()),
                result.sample_rate,
                result.channels,
                result.duration_seconds,
                self.load_seconds,
                result.process_seconds,
                rtf,
                self.threads_per_file,
                self.jobs,
                quote(&result.device),
                result.windows,
                peak_rss_mb(),
                result.voice_rms,
                result.voice_peak,
                result.background_rms,
                result.background_peak,
                result.clipped_samples,
                result.skipped_packets,
                result.resumed,
                result.warning.as_ref().map(|w| quote(w)).unwrap_or_else(|| "null".into()),
            ));
        } else {
            eprintln!(
                "[{}/{}] done {} -> {} (RMS {:.4}, peak {:.4}, {}, {:.2} s, {:.2}x real time)",
                index + 1,
                self.total_files,
                result.input.display(),
                result.output.display(),
                result.voice_rms,
                result.voice_peak,
                result.output_format.name(),
                result.process_seconds,
                rtf,
            );
            if let Some(background) = &result.background {
                eprintln!(
                    "[{}/{}] background {} (RMS {:.4}, peak {:.4})",
                    index + 1,
                    self.total_files,
                    background.display(),
                    result.background_rms,
                    result.background_peak,
                );
            }
            if result.clipped_samples > 0 {
                eprintln!(
                    "[{}/{}] warning: {} sample(s) clipped in 16-bit output",
                    index + 1,
                    self.total_files,
                    result.clipped_samples,
                );
            }
        }
        if let Some(warning) = &result.warning {
            eprintln!("[{}/{}] warning: {warning}", index + 1, self.total_files);
        }
    }

    fn file_error(&self, index: usize, input: &Path, error: &str) {
        let mut state = self.state.lock().unwrap();
        state.active[index] = false;
        state.finished[index] = true;
        state.fractions[index] = 1.0;
        state.last_print = Instant::now();
        if self.json {
            self.print_json(format!(
                "{{\"event\":\"file_error\",\"index\":{},\"total_files\":{},\"input\":{},\"error\":{}}}",
                index + 1,
                self.total_files,
                quote(&input.display().to_string()),
                quote(error),
            ));
        }
        eprintln!("[{}/{}] error: {}: {error}", index + 1, self.total_files, input.display());
    }

    /// Heartbeat between windows so a long window never looks hung.
    fn heartbeat(&self) {
        if self.json {
            return;
        }
        let mut state = self.state.lock().unwrap();
        if !state.active.iter().any(|a| *a) || state.last_print.elapsed() < Duration::from_secs(5) {
            return;
        }
        state.last_print = Instant::now();
        let global = Self::global_fraction(&state);
        let elapsed = state.started.elapsed().as_secs_f64();
        let eta = eta_seconds(elapsed, global);
        eprintln!(
            "working: batch {:.0}% elapsed {} eta {}",
            global * 100.0,
            fmt_clock(elapsed),
            eta.map(fmt_clock).unwrap_or_else(|| "--:--".into()),
        );
    }

    fn batch_done(&self, ok: usize, failed: usize, seconds: f64, failures: &[(PathBuf, String)]) {
        if self.json {
            let failure_list: Vec<String> = failures
                .iter()
                .map(|(input, error)| {
                    format!(
                        "{{\"input\":{},\"error\":{}}}",
                        quote(&input.display().to_string()),
                        quote(error)
                    )
                })
                .collect();
            self.print_json(format!(
                "{{\"event\":\"batch_done\",\"ok\":{},\"failed\":{},\"total\":{},\"seconds\":{:.3},\"load_seconds\":{:.3},\"exit_code\":{},\"peak_rss_mb\":{:.1},\"device\":{},\"device_warning\":{},\"failures\":[{}]}}",
                ok,
                failed,
                self.total_files,
                seconds,
                self.load_seconds,
                batch_exit_code(failed),
                peak_rss_mb(),
                quote(&self.device),
                self.device_warning.as_ref().map(|w| quote(w)).unwrap_or_else(|| "null".into()),
                failure_list.join(","),
            ));
        }
        eprintln!(
            "batch: {ok} ok, {failed} failed, {} total in {} (model load {:.2} s, {} job(s) x {} thread(s), device {}, peak RSS {:.0} MB)",
            self.total_files,
            fmt_clock(seconds),
            self.load_seconds,
            self.jobs,
            self.threads_per_file,
            self.device,
            peak_rss_mb(),
        );
        for (input, error) in failures {
            eprintln!("failed: {}: {error}", input.display());
        }
    }
}

pub(crate) struct ResolvedDevices {
    pub specs: Vec<SlotSpec>,
    pub label: String,
    pub warning: Option<String>,
    pub notice: Option<String>,
}

/// Only an explicit CUDA request may fail for lack of a GPU.
/// Auto without a GPU is a normal CPU run, never an error.
pub(crate) fn no_gpu_is_error(choice: &DeviceChoice) -> bool {
    matches!(choice, DeviceChoice::Cuda(_))
}

pub(crate) fn no_gpu_message(detail: &str) -> String {
    format!(
        "CUDA requested but no supported GPU is available ({detail}); use --device auto or --device cpu"
    )
}

/// Resolves --device into executor slots. Auto uses CUDA when a
/// supported GPU works and CPU otherwise, with a neutral notice
/// when no GPU exists. Explicit CUDA fails clearly in that case.
pub(crate) fn resolve_devices(
    choice: &DeviceChoice,
    model: &Model,
    jobs: usize,
) -> Result<ResolvedDevices, String> {
    let cpu = |label: &str, warning: Option<String>, notice: Option<String>| ResolvedDevices {
        specs: cpu_specs(jobs),
        label: label.to_string(),
        warning,
        notice,
    };
    let no_gpu = |detail: String| -> Result<ResolvedDevices, String> {
        if no_gpu_is_error(choice) {
            Err(no_gpu_message(&detail))
        } else {
            Ok(cpu(
                "cpu (no GPU found)",
                None,
                Some("CPU (no GPU found)".to_string()),
            ))
        }
    };
    let wanted: Option<Vec<usize>> = match choice {
        DeviceChoice::Cpu => return Ok(cpu("cpu", None, None)),
        DeviceChoice::Auto => None,
        // Empty list (plain "cuda") means every supported GPU.
        DeviceChoice::Cuda(indices) if indices.is_empty() => None,
        DeviceChoice::Cuda(indices) => Some(indices.clone()),
    };
    let gpus = match probe_gpus() {
        Ok(gpus) => gpus,
        Err(e) => return no_gpu(format!("CUDA unavailable: {e}")),
    };
    let picked: Vec<_> = gpus
        .iter()
        .filter(|gpu| gpu.supported())
        .filter(|gpu| wanted.as_ref().is_none_or(|w| w.contains(&gpu.index)))
        .cloned()
        .collect();
    if picked.is_empty() {
        let seen: Vec<String> = gpus
            .iter()
            .map(|gpu| {
                format!(
                    "{} (compute {}.{})",
                    gpu.label(),
                    gpu.compute_capability.0,
                    gpu.compute_capability.1
                )
            })
            .collect();
        let found = if seen.is_empty() {
            "none".to_string()
        } else {
            seen.join(", ")
        };
        return no_gpu(format!(
            "need compute capability 7.5+; found {found}"
        ));
    }
    // One engine per GPU (weights uploaded once per GPU) and
    // parallel window slots scaled by VRAM: a slot measured
    // about 1.6 GiB peak on a T4 including weights, so budget
    // 4 GiB per slot and cap at 4 to bound host RAM and queue
    // latency. A GPU that fails setup is skipped with a warning;
    // CPU only takes over when no GPU works at all.
    let mut specs = Vec::new();
    let mut labels = Vec::new();
    let mut warnings = Vec::new();
    for gpu in picked {
        let engine = match GpuEngine::new(model, gpu.clone(), precision_from_env()) {
            Ok(engine) => engine,
            Err(e) => {
                warnings.push(format!("{} setup failed ({e})", gpu.label()));
                continue;
            }
        };
        let slots = ((gpu.total_mem / (4 * 1024 * 1024 * 1024)) as usize).clamp(1, 4);
        let mut made = 0;
        for _ in 0..slots {
            match cuda_spec(engine.clone()) {
                Ok(spec) => {
                    specs.push(spec);
                    made += 1;
                }
                Err(e) => {
                    warnings.push(format!("{} slot failed ({e})", gpu.label()));
                    break;
                }
            }
        }
        if made > 0 {
            labels.push(format!("{} x{made}", engine.label()));
        }
    }
    if specs.is_empty() {
        let detail = format!("CUDA setup failed ({})", warnings.join("; "));
        if no_gpu_is_error(choice) {
            return Err(no_gpu_message(&detail));
        }
        return Ok(cpu(
            "cpu",
            Some(format!("{detail}; using CPU")),
            None,
        ));
    }
    let warning = if warnings.is_empty() {
        None
    } else {
        Some(warnings.join("; "))
    };
    Ok(ResolvedDevices {
        specs,
        label: labels.join(" + "),
        warning,
        notice: None,
    })
}

fn run(args: Args) -> i32 {
    let cores = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    let jobs = args.jobs.min(args.inputs.len()).max(1);
    let threads_per_file = if args.threads > 0 {
        args.threads
    } else {
        (cores / jobs).max(1)
    };
    kernels::set_threads(threads_per_file);

    let fail = |message: String| -> i32 {
        if args.json {
            println!("{{\"event\":\"error\",\"error\":{}}}", quote(&message));
        }
        eprintln!("error: {message}");
        1
    };
    let model_path = match &args.model {
        Some(p) => p.clone(),
        None => match default_model_path() {
            Some(p) => p,
            None => {
                return fail(
                    "no model found: pass --model <path> or place models/denoiser-q4.viq beside the executable"
                        .to_string(),
                )
            }
        },
    };
    if let Some(out_dir) = &args.out_dir {
        if let Err(e) = std::fs::create_dir_all(out_dir) {
            return fail(format!("cannot create output directory {}: {e}", out_dir.display()));
        }
    }
    let load_start = Instant::now();
    let model = match Model::load(&model_path) {
        Ok(model) => model,
        Err(e) => return fail(e.to_string()),
    };
    let load_seconds = load_start.elapsed().as_secs_f64();
    if !args.json {
        eprintln!("model: {} ({})", model_path.display(), model.format());
    }

    let resolved = match resolve_devices(&args.device, &model, jobs) {
        Ok(resolved) => resolved,
        Err(message) => return fail(message),
    };
    let (specs, device_label, device_warning) =
        (resolved.specs, resolved.label, resolved.warning);
    if let Some(warning) = &device_warning {
        eprintln!("warning: {warning}");
    }
    if !args.json {
        eprintln!("device: {device_label}");
    }
    let outputs = planned_outputs(&args);
    // Durations up front for batch percent/ETA; a file that does
    // not probe still goes through the pipeline, which reports the
    // same error as its file_error.
    let durations: Vec<Option<f64>> = args
        .inputs
        .iter()
        .map(|input| probe_audio(input).ok().and_then(|info| info.duration_seconds()))
        .collect();
    let reporter = Arc::new(Reporter::new(
        args.json,
        durations,
        &model_path,
        model.format(),
        args.policy,
        load_seconds,
        threads_per_file,
        jobs,
        device_label.clone(),
        device_warning,
    ));

    let batch_start = Instant::now();
    let stop_heartbeat = Arc::new(AtomicBool::new(false));
    let heartbeat = {
        let reporter = Arc::clone(&reporter);
        let stop = Arc::clone(&stop_heartbeat);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_secs(1));
                reporter.heartbeat();
            }
        })
    };

    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<FileResult, String>>>> =
        Mutex::new((0..args.inputs.len()).map(|_| None).collect());
    std::thread::scope(|scope| {
        let mut pool = WindowPool::spawn(scope, &model, specs, device_label.clone());
        let in_flight = if args.batch > 0 { args.batch } else { pool.slots };
        pool.in_flight_limit = in_flight.div_ceil(jobs).max(1);
        let jobs_list: Vec<FileJob> = args
            .inputs
            .iter()
            .zip(outputs)
            .map(|(input, (voice_path, background_path))| FileJob {
                input: input.clone(),
                voice_path,
                background_path,
                policy: args.policy,
                overlap: args.overlap,
                output_format: args.output_format,
                checkpoint: args.checkpoint,
                resume: args.resume,
                executor: pool.clone(),
            })
            .collect();
        std::thread::scope(|inner| {
            for _ in 0..jobs {
                inner.spawn(|| loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= jobs_list.len() {
                        break;
                    }
                    let job = &jobs_list[index];
                    let report = |event: FileEvent| reporter.file_event(index, &job.input, event);
                    let outcome = process_file(job, &model, &model_path, &report);
                    match &outcome {
                        Ok(result) => reporter.file_done(index, result),
                        Err(error) => reporter.file_error(index, &job.input, error),
                    }
                    results.lock().unwrap()[index] = Some(outcome);
                });
            }
        });
        drop(jobs_list);
        drop(pool);
    });
    stop_heartbeat.store(true, Ordering::Relaxed);
    let _ = heartbeat.join();

    let results = results.into_inner().unwrap();
    let mut ok = 0usize;
    let mut failures: Vec<(PathBuf, String)> = Vec::new();
    for (input, outcome) in args.inputs.iter().zip(results) {
        match outcome {
            Some(Ok(_)) => ok += 1,
            Some(Err(error)) => failures.push((input.clone(), error)),
            None => failures.push((input.clone(), "internal error: file was not processed".to_string())),
        }
    }
    let failed = failures.len();
    reporter.batch_done(ok, failed, batch_start.elapsed().as_secs_f64(), &failures);
    batch_exit_code(failed)
}

fn convert(input: &Path, output: &Path, recipe: Recipe, json: bool) -> Result<(), String> {
    let start = Instant::now();
    let report = convert_model(input, output, recipe).map_err(|e| e.to_string())?;
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "converted {} -> {} ({} recipe, {} tensors, {} params, {:.1} MB -> {:.1} MB in {:.2} s)",
        input.display(),
        output.display(),
        report.recipe,
        report.tensors,
        report.params,
        report.input_bytes as f64 / 1e6,
        report.output_bytes as f64 / 1e6,
        seconds,
    );
    if json {
        println!(
            "{{\"input\":{},\"output\":{},\"recipe\":{},\"tensors\":{},\"params\":{},\"input_bytes\":{},\
             \"output_bytes\":{},\"f32_tensors\":{},\"q8_tensors\":{},\"q4_tensors\":{},\"seconds\":{:.3}}}",
            quote(&input.display().to_string()),
            quote(&output.display().to_string()),
            quote(&report.recipe),
            report.tensors,
            report.params,
            report.input_bytes,
            report.output_bytes,
            report.f32_tensors,
            report.q8_tensors,
            report.q4_tensors,
            seconds,
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&argv) {
        Ok(Parsed::Help) => {
            print!("{HELP}");
            ExitCode::from(0)
        }
        Ok(Parsed::Version) => {
            println!("voice-isolator-rs {VERSION}");
            ExitCode::from(0)
        }
        Ok(Parsed::Run(args)) => ExitCode::from(run(args) as u8),
        Ok(Parsed::Serve(args)) => ExitCode::from(serve::run(args) as u8),
        Ok(Parsed::Convert { input, output, recipe, json }) => match convert(&input, &output, recipe, json) {
            Ok(()) => ExitCode::from(0),
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprint!("{e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<Parsed, String> {
        parse_args(&argv.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn batch_args_parse() {
        match parse(&["a.mp3", "b.flac", "--out-dir", "out", "--jobs", "2", "--json"]).unwrap() {
            Parsed::Run(args) => {
                assert_eq!(args.inputs.len(), 2);
                assert_eq!(args.jobs, 2);
                assert!(args.json);
                let outputs = planned_outputs(&args);
                assert_eq!(outputs[0].0, PathBuf::from("out/a.voice.wav"));
                assert_eq!(outputs[1].1, Some(PathBuf::from("out/b.background.wav")));
            }
            _ => panic!("expected run"),
        }
    }

    #[test]
    fn usage_errors_are_usage_errors() {
        for argv in [
            vec!["a.mp3", "b.mp3", "-o", "x.wav"],
            vec!["a.mp3", "--out-dir", "out", "-o", "x.wav"],
            vec!["a.mp3", "--jobs", "0"],
            vec!["a.mp3", "--jobs", "99"],
            vec!["a.mp3", "--output-format", "mp3"],
            vec!["a.mp3", "--resume", "--no-checkpoint"],
            vec!["a.mp3", "--nope"],
            vec!["a.mp3", "--device", "gpu"],
            vec!["a.mp3", "--device", "cuda:x"],
            vec!["--json"],
            vec!["dir/a.mp3", "other/a.mp3", "--out-dir", "out"],
            vec!["a.mp3", "-o", "a.mp3"],
        ] {
            assert!(parse(&argv).is_err(), "{argv:?} must be a usage error");
        }
    }

    #[test]
    fn serve_args_parse() {
        match parse(&["serve", "--port", "9000", "--host", "0.0.0.0", "--device", "cpu"]).unwrap() {
            Parsed::Serve(args) => {
                assert_eq!(args.port, 9000);
                assert_eq!(args.host, "0.0.0.0");
                assert_eq!(args.device, DeviceChoice::Cpu);
            }
            _ => panic!("expected serve"),
        }
        assert!(parse(&["serve", "--port", "0"]).is_err());
        assert!(parse(&["serve", "--nope"]).is_err());
    }

    #[test]
    fn auto_without_gpu_is_not_an_error() {
        assert!(!no_gpu_is_error(&DeviceChoice::Auto));
        assert!(!no_gpu_is_error(&DeviceChoice::Cpu));
        assert!(no_gpu_is_error(&DeviceChoice::Cuda(vec![])));
        assert!(no_gpu_is_error(&DeviceChoice::Cuda(vec![0])));
        assert!(no_gpu_message("none").contains("--device auto"));
    }

    #[test]
    fn eta_and_exit_codes() {
        assert_eq!(eta_seconds(10.0, 0.5), Some(10.0));
        assert_eq!(eta_seconds(10.0, 0.0), None);
        assert_eq!(eta_seconds(10.0, 1.0), Some(0.0));
        assert_eq!(batch_exit_code(0), 0);
        assert_eq!(batch_exit_code(2), 1);
        assert_eq!(fmt_clock(65.0), "1:05");
        assert_eq!(fmt_clock(3661.0), "1:01:01");
    }
}
