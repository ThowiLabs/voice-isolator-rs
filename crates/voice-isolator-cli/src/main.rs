//! voice-isolator-rs: CPU-only voice isolation CLI.
//!
//! Exit codes: 0 success, 1 runtime error, 2 usage error.
//! Human progress goes to stderr; --json metrics go to stdout.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use voice_isolator_core::audio::{read_audio, write_wav};
use voice_isolator_core::json::quote;
use voice_isolator_core::{convert_model, kernels, IsolateOptions, Model, Policy, Recipe};

const VERSION: &str = env!("CARGO_PKG_VERSION");

const HELP: &str = "\
voice-isolator-rs - isolate the voice from a recording, CPU only

USAGE:
    voice-isolator-rs <input.mp3|input.wav> [options]
    voice-isolator-rs convert <denoiser.safetensors> <model.viq> [--recipe mixed|q4|q8|f32] [--json]

OPTIONS:
    -o, --output <path>       Voice output WAV (default: <input>.voice.wav)
        --background <path>   Background output WAV (default: <input>.background.wav)
        --no-background       Do not write the background stem
        --policy <name>       foreground (default) or both
        --model <path>        Model file (.viq or denoiser.safetensors).
                              Default: models/denoiser-q4.viq beside the
                              executable, then ./models/denoiser-q4.viq
        --threads <n>         Worker threads (default: all cores)\n        --overlap <seconds>   Window overlap (default: 0.5, model config is 2)\n                              Smaller is faster, e.g. 1 or 0.5
        --json                Print run metrics as JSON on stdout
    -h, --help                Show this help
    -V, --version             Show the version

The voice and background stems are mono float32 WAV at the input
sample rate and sum back to the input. Exit codes: 0 ok, 1 error,
2 usage error.
";

struct Args {
    input: PathBuf,
    output: Option<PathBuf>,
    background: Option<PathBuf>,
    no_background: bool,
    policy: Policy,
    overlap: Option<f64>,
    model: Option<PathBuf>,
    threads: usize,
    json: bool,
}

enum Parsed {
    Run(Args),
    Convert { input: PathBuf, output: PathBuf, recipe: Recipe, json: bool },
    Help,
    Version,
}

fn usage_error(msg: &str) -> String {
    format!("error: {msg}\n\n{HELP}")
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
        _ => {}
    }
    let mut args = Args {
        input: PathBuf::new(),
        output: None,
        background: None,
        no_background: false,
        policy: Policy::Foreground,
        overlap: Some(0.5),
        model: None,
        threads: 0,
        json: false,
    };
    let mut have_input = false;
    let mut i = 0;
    while i < argv.len() {
        let arg = argv[i].as_str();
        let mut value = |name: &str| -> Result<String, String> {
            i += 1;
            argv.get(i).cloned().ok_or_else(|| usage_error(&format!("{name} needs a value")))
        };
        match arg {
            "-h" | "--help" => return Ok(Parsed::Help),
            "-V" | "--version" => return Ok(Parsed::Version),
            "-o" | "--output" => args.output = Some(PathBuf::from(value("--output")?)),
            "--background" => args.background = Some(PathBuf::from(value("--background")?)),
            "--no-background" => args.no_background = true,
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
            "--json" => args.json = true,
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(usage_error(&format!("unknown option '{other}'")));
            }
            other => {
                if have_input {
                    return Err(usage_error("only one input file is accepted"));
                }
                args.input = PathBuf::from(other);
                have_input = true;
            }
        }
        i += 1;
    }
    if !have_input {
        return Err(usage_error("missing input file"));
    }
    if args.no_background && args.background.is_some() {
        return Err(usage_error("--background and --no-background cannot be combined"));
    }
    Ok(Parsed::Run(args))
}

fn default_model_path() -> Option<PathBuf> {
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

fn stem_path(input: &Path, suffix: &str) -> PathBuf {
    let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
    let name = format!("{stem}.{suffix}.wav");
    match input.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(name),
        _ => PathBuf::from(name),
    }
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

fn rms_peak(samples: &[f32]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let sum: f64 = samples.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let peak = samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    ((sum / samples.len() as f64).sqrt(), peak as f64)
}

fn run(args: Args) -> Result<(), String> {
    kernels::set_threads(args.threads);
    let model_path = match &args.model {
        Some(p) => p.clone(),
        None => default_model_path().ok_or_else(|| {
            "no model found: pass --model <path> or place models/denoiser-q4.viq beside the executable".to_string()
        })?,
    };
    let audio = read_audio(&args.input).map_err(|e| e.to_string())?;
    let duration = audio.duration_seconds();
    eprintln!(
        "input: {} ({:.2} s, {} Hz, {} channel{})",
        args.input.display(),
        duration,
        audio.sample_rate,
        audio.channels,
        if audio.channels == 1 { "" } else { "s" }
    );
    let load_start = Instant::now();
    let model = Model::load(&model_path).map_err(|e| e.to_string())?;
    let load_seconds = load_start.elapsed().as_secs_f64();
    eprintln!("model: {} ({})", model_path.display(), model.format());
    let options = IsolateOptions { policy: args.policy, background: !args.no_background, overlap_seconds: args.overlap };
    let start = Instant::now();
    let stems = model
        .isolate_with_progress(&audio, options, &|done, total| {
            eprintln!("window {done}/{total}");
        })
        .map_err(|e| e.to_string())?;
    let process_seconds = start.elapsed().as_secs_f64();
    let voice_path = args.output.clone().unwrap_or_else(|| stem_path(&args.input, "voice"));
    write_wav(&voice_path, &stems.voice, stems.sample_rate).map_err(|e| e.to_string())?;
    let mut background_path: Option<PathBuf> = None;
    if let Some(background) = &stems.background {
        let path = args.background.clone().unwrap_or_else(|| stem_path(&args.input, "background"));
        write_wav(&path, background, stems.sample_rate).map_err(|e| e.to_string())?;
        background_path = Some(path);
    }
    let (voice_rms, voice_peak) = rms_peak(&stems.voice);
    let (bg_rms, bg_peak) = stems.background.as_deref().map(rms_peak).unwrap_or((0.0, 0.0));
    let rtf = if process_seconds > 0.0 { duration / process_seconds } else { 0.0 };
    eprintln!(
        "voice: {} (RMS {:.4}, peak {:.4})",
        voice_path.display(),
        voice_rms,
        voice_peak
    );
    if let Some(path) = &background_path {
        eprintln!("background: {} (RMS {:.4}, peak {:.4})", path.display(), bg_rms, bg_peak);
    }
    eprintln!(
        "done in {:.2} s ({:.2}x real time, {} threads)",
        process_seconds,
        rtf,
        kernels::threads()
    );
    if args.json {
        println!(
            "{{\"input\":{},\"output\":{},\"background\":{},\"policy\":{},\"model\":{},\"model_format\":{},\
             \"sample_rate\":{},\"channels\":{},\"duration_seconds\":{:.3},\"load_seconds\":{:.3},\
             \"process_seconds\":{:.3},\"realtime_factor\":{:.3},\"threads\":{},\"peak_rss_mb\":{:.1},\
             \"voice_rms\":{:.6},\"voice_peak\":{:.6},\"background_rms\":{:.6},\"background_peak\":{:.6}}}",
            quote(&args.input.display().to_string()),
            quote(&voice_path.display().to_string()),
            background_path.as_ref().map(|p| quote(&p.display().to_string())).unwrap_or_else(|| "null".into()),
            quote(args.policy.name()),
            quote(&model_path.display().to_string()),
            quote(model.format()),
            audio.sample_rate,
            audio.channels,
            duration,
            load_seconds,
            process_seconds,
            rtf,
            kernels::threads(),
            peak_rss_mb(),
            voice_rms,
            voice_peak,
            bg_rms,
            bg_peak,
        );
    }
    Ok(())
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
        Ok(Parsed::Run(args)) => match run(args) {
            Ok(()) => ExitCode::from(0),
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        },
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
