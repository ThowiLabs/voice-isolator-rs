//! Per-file streaming pipeline: decode -> resample to model rate ->
//! overlapping windows -> resample back -> incremental WAV stems,
//! with an optional per-window checkpoint so an interrupted long
//! run resumes instead of restarting. Memory is bounded by a few
//! windows plus the model, independent of recording length.

use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};
use voice_isolator_core::audio::{
    AudioInfo, AudioReader, Resampler, ResamplerState, WavFormat, WavWriter,
};
use crate::executor::WindowPool;
use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use voice_isolator_core::{IsolateOptions, Model, Policy, RendererState, WindowRenderer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormatChoice {
    /// float32 up to 30 minutes, pcm16 beyond or when the duration
    /// is unknown.
    Auto,
    Fixed(WavFormat),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointMode {
    /// On for recordings of 10 minutes or more, or unknown length.
    Auto,
    On,
    Off,
}

pub struct FileJob {
    pub input: PathBuf,
    pub voice_path: PathBuf,
    pub background_path: Option<PathBuf>,
    pub policy: Policy,
    pub overlap: Option<f64>,
    pub output_format: OutputFormatChoice,
    pub checkpoint: CheckpointMode,
    pub resume: bool,
    pub executor: WindowPool,
}

pub struct FileStart {
    pub info: AudioInfo,
    pub output_format: WavFormat,
    pub resumed: bool,
    pub windows_total: Option<usize>,
}

pub struct ProgressInfo {
    pub windows_done: usize,
    pub windows_total: Option<usize>,
    /// 0.0..=1.0 when a duration estimate exists.
    pub fraction: Option<f64>,
    pub elapsed_seconds: f64,
}

pub enum FileEvent {
    Started(FileStart),
    Progress(ProgressInfo),
}

pub struct FileResult {
    pub input: PathBuf,
    pub output: PathBuf,
    pub background: Option<PathBuf>,
    pub input_format: String,
    pub output_format: WavFormat,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_seconds: f64,
    pub process_seconds: f64,
    pub windows: usize,
    pub voice_rms: f64,
    pub voice_peak: f64,
    pub background_rms: f64,
    pub background_peak: f64,
    pub clipped_samples: u64,
    pub skipped_packets: u64,
    pub resumed: bool,
    pub warning: Option<String>,
    pub device: String,
}

fn file_identity(path: &Path) -> (String, u64, i64) {
    let canonical = std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string();
    let (size, mtime) = std::fs::metadata(path)
        .map(|m| {
            let mtime = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            (m.len(), mtime)
        })
        .unwrap_or((0, 0));
    (canonical, size, mtime)
}

#[derive(Debug, Clone, PartialEq)]
struct Identity {
    input_path: String,
    input_size: u64,
    input_mtime: i64,
    model_path: String,
    model_size: u64,
    model_mtime: i64,
    sample_rate: u32,
    channels: u64,
    total_frames: Option<u64>,
    policy: String,
    overlap: Option<f64>,
    output_format: WavFormat,
    background: bool,
    voice_path: String,
    background_path: Option<String>,
}

impl Identity {
    fn mismatch(&self, other: &Identity) -> Option<&'static str> {
        if self.input_path != other.input_path {
            Some("input path")
        } else if self.input_size != other.input_size || self.input_mtime != other.input_mtime {
            Some("input file changed")
        } else if self.model_path != other.model_path
            || self.model_size != other.model_size
            || self.model_mtime != other.model_mtime
        {
            Some("model file changed")
        } else if self.sample_rate != other.sample_rate
            || self.channels != other.channels
            || self.total_frames != other.total_frames
        {
            Some("input audio parameters")
        } else if self.policy != other.policy {
            Some("policy")
        } else if self.overlap != other.overlap {
            Some("overlap")
        } else if self.output_format != other.output_format {
            Some("output format")
        } else if self.background != other.background
            || self.voice_path != other.voice_path
            || self.background_path != other.background_path
        {
            Some("output paths")
        } else {
            None
        }
    }
}

struct Checkpoint {
    identity: Identity,
    frames_read: u64,
    resampler_in: ResamplerState,
    renderer: RendererState,
    resampler_out: ResamplerState,
    delay: Vec<f32>,
    voice_frames: u64,
    background_frames: u64,
    voice_rf64: bool,
    background_rf64: bool,
    voice_clipped: u64,
    background_clipped: u64,
    voice_sum_sq: f64,
    voice_peak: f32,
    background_sum_sq: f64,
    background_peak: f32,
    elapsed_seconds: f64,
}

// --- checkpoint binary format: magic, fields, FNV-1a checksum ---

struct Writer(Vec<u8>);
impl Writer {
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.u64(v as u64);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn bool(&mut self, v: bool) {
        self.0.push(v as u8);
    }
    fn opt_u64(&mut self, v: Option<u64>) {
        self.bool(v.is_some());
        self.u64(v.unwrap_or(0));
    }
    fn string(&mut self, v: &str) {
        self.u64(v.len() as u64);
        self.0.extend_from_slice(v.as_bytes());
    }
    fn opt_string(&mut self, v: &Option<String>) {
        self.bool(v.is_some());
        self.string(v.as_deref().unwrap_or(""));
    }
    fn samples(&mut self, v: &[f32]) {
        self.u64(v.len() as u64);
        for s in v {
            self.f32(*s);
        }
    }
    fn resampler(&mut self, v: &ResamplerState) {
        self.samples(&v.buf);
        self.u64(v.base);
        self.u64(v.received);
        self.u64(v.next_out);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err("checkpoint is corrupt: unexpected end".to_string());
        }
        let out = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn bool(&mut self) -> Result<bool, String> {
        Ok(self.take(1)?[0] != 0)
    }
    fn opt_u64(&mut self) -> Result<Option<u64>, String> {
        let present = self.bool()?;
        let value = self.u64()?;
        Ok(present.then_some(value))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        if len > 1_000_000 {
            return Err("checkpoint is corrupt: string too long".to_string());
        }
        String::from_utf8(self.take(len)?.to_vec())
            .map_err(|_| "checkpoint is corrupt: bad string".to_string())
    }
    fn opt_string(&mut self) -> Result<Option<String>, String> {
        let present = self.bool()?;
        let value = self.string()?;
        Ok(present.then_some(value))
    }
    fn samples(&mut self) -> Result<Vec<f32>, String> {
        let len = self.u64()? as usize;
        if len > 16_000_000 {
            return Err("checkpoint is corrupt: buffer too long".to_string());
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.f32()?);
        }
        Ok(out)
    }
    fn resampler(&mut self) -> Result<ResamplerState, String> {
        Ok(ResamplerState {
            buf: self.samples()?,
            base: self.u64()?,
            received: self.u64()?,
            next_out: self.u64()?,
        })
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for b in bytes {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

impl Checkpoint {
    fn serialize(&self) -> Vec<u8> {
        let mut w = Writer(Vec::new());
        w.0.extend_from_slice(b"VICKPT01");
        let id = &self.identity;
        w.string(&id.input_path);
        w.u64(id.input_size);
        w.i64(id.input_mtime);
        w.string(&id.model_path);
        w.u64(id.model_size);
        w.i64(id.model_mtime);
        w.u32(id.sample_rate);
        w.u64(id.channels);
        w.opt_u64(id.total_frames);
        w.string(&id.policy);
        w.bool(id.overlap.is_some());
        w.f64(id.overlap.unwrap_or(0.0));
        w.string(id.output_format.name());
        w.bool(id.background);
        w.string(&id.voice_path);
        w.opt_string(&id.background_path);
        w.u64(self.frames_read);
        w.resampler(&self.resampler_in);
        w.samples(&self.renderer.pending);
        w.u64(self.renderer.pending_base);
        w.u64(self.renderer.received);
        w.u64(self.renderer.next_start);
        w.opt_u64(self.renderer.prev_start);
        w.u64(self.renderer.windows_done as u64);
        w.samples(&self.renderer.acc);
        w.samples(&self.renderer.weight);
        w.u64(self.renderer.acc_base);
        w.resampler(&self.resampler_out);
        w.samples(&self.delay);
        w.u64(self.voice_frames);
        w.u64(self.background_frames);
        w.bool(self.voice_rf64);
        w.bool(self.background_rf64);
        w.u64(self.voice_clipped);
        w.u64(self.background_clipped);
        w.f64(self.voice_sum_sq);
        w.f32(self.voice_peak);
        w.f64(self.background_sum_sq);
        w.f32(self.background_peak);
        w.f64(self.elapsed_seconds);
        let checksum = fnv1a(&w.0);
        w.u64(checksum);
        w.0
    }

    fn deserialize(bytes: &[u8]) -> Result<Checkpoint, String> {
        if bytes.len() < 16 || &bytes[0..8] != b"VICKPT01" {
            return Err("checkpoint is corrupt: bad magic".to_string());
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        if fnv1a(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
            return Err("checkpoint is corrupt: checksum mismatch".to_string());
        }
        let mut r = Reader { bytes: body, pos: 8 };
        let identity = Identity {
            input_path: r.string()?,
            input_size: r.u64()?,
            input_mtime: r.i64()?,
            model_path: r.string()?,
            model_size: r.u64()?,
            model_mtime: r.i64()?,
            sample_rate: r.u32()?,
            channels: r.u64()?,
            total_frames: r.opt_u64()?,
            policy: r.string()?,
            overlap: {
                let present = r.bool()?;
                let value = r.f64()?;
                present.then_some(value)
            },
            output_format: WavFormat::from_name(&r.string()?).map_err(|e| e.to_string())?,
            background: r.bool()?,
            voice_path: r.string()?,
            background_path: r.opt_string()?,
        };
        Ok(Checkpoint {
            identity,
            frames_read: r.u64()?,
            resampler_in: r.resampler()?,
            renderer: RendererState {
                pending: r.samples()?,
                pending_base: r.u64()?,
                received: r.u64()?,
                next_start: r.u64()?,
                prev_start: r.opt_u64()?,
                windows_done: r.u64()? as usize,
                acc: r.samples()?,
                weight: r.samples()?,
                acc_base: r.u64()?,
            },
            resampler_out: r.resampler()?,
            delay: r.samples()?,
            voice_frames: r.u64()?,
            background_frames: r.u64()?,
            voice_rf64: r.bool()?,
            background_rf64: r.bool()?,
            voice_clipped: r.u64()?,
            background_clipped: r.u64()?,
            voice_sum_sq: r.f64()?,
            voice_peak: r.f32()?,
            background_sum_sq: r.f64()?,
            background_peak: r.f32()?,
            elapsed_seconds: r.f64()?,
        })
    }

    fn save(&self, path: &Path) -> Result<(), String> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, self.serialize())
            .map_err(|e| format!("cannot write checkpoint {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("cannot write checkpoint {}: {e}", path.display()))
    }

    fn load(path: &Path) -> Result<Checkpoint, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("cannot read checkpoint {}: {e}", path.display()))?;
        Checkpoint::deserialize(&bytes)
            .map_err(|e| format!("{} ({}); delete it to start over", e, path.display()))
    }
}

pub fn checkpoint_path(voice_path: &Path) -> PathBuf {
    let mut name = voice_path.as_os_str().to_owned();
    name.push(".checkpoint");
    PathBuf::from(name)
}

fn partial_path(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_owned();
    name.push(".partial");
    PathBuf::from(name)
}

struct Run {
    reader: AudioReader,
    resampler_in: Resampler,
    renderer: WindowRenderer,
    resampler_out: Resampler,
    /// Native input samples whose voice counterpart has not been
    /// emitted yet; background = delay - voice, sample by sample.
    delay: Vec<f32>,
    delay_pos: usize,
    voice_writer: WavWriter,
    background_writer: Option<WavWriter>,
    voice_sum_sq: f64,
    voice_peak: f32,
    background_sum_sq: f64,
    background_peak: f32,
    started: Instant,
    previous_elapsed: f64,
    checkpointed_windows: usize,
}

impl Run {
    fn elapsed(&self) -> f64 {
        self.previous_elapsed + self.started.elapsed().as_secs_f64()
    }

    fn write_native_voice(&mut self, samples: &[f32], target_frames: Option<u64>) -> Result<(), String> {
        let mut samples = samples;
        if let Some(target) = target_frames {
            let written = self.voice_writer.frames();
            if written >= target {
                return Ok(());
            }
            let keep = ((target - written) as usize).min(samples.len());
            samples = &samples[..keep];
        }
        if samples.is_empty() {
            return Ok(());
        }
        let available = self.delay.len() - self.delay_pos;
        if available < samples.len() {
            return Err(format!(
                "internal alignment error: voice is {} samples ahead of the input",
                samples.len() - available
            ));
        }
        for v in samples {
            self.voice_sum_sq += (*v as f64) * (*v as f64);
            self.voice_peak = self.voice_peak.max(v.abs());
        }
        self.voice_writer.write(samples).map_err(|e| e.to_string())?;
        if let Some(writer) = &mut self.background_writer {
            let background: Vec<f32> = samples
                .iter()
                .enumerate()
                .map(|(i, v)| self.delay[self.delay_pos + i] - v)
                .collect();
            for v in &background {
                self.background_sum_sq += (*v as f64) * (*v as f64);
                self.background_peak = self.background_peak.max(v.abs());
            }
            writer.write(&background).map_err(|e| e.to_string())?;
        }
        self.delay_pos += samples.len();
        if self.delay_pos == self.delay.len() {
            self.delay.clear();
            self.delay_pos = 0;
        } else if self.delay_pos > 65_536 {
            self.delay.drain(..self.delay_pos);
            self.delay_pos = 0;
        }
        Ok(())
    }

    fn emit_model_voice(&mut self, model_voice: &[f32], target_frames: Option<u64>) -> Result<(), String> {
        if model_voice.is_empty() {
            return Ok(());
        }
        let native = self.resampler_out.push(model_voice);
        self.write_native_voice(&native, target_frames)
    }
}

/// Formats whose stated frame count is exact enough to plan window
/// starts from. MP3/AAC estimates only drive progress percentages;
/// their renderer picks the final window at end of stream.
fn exact_total(format: &str) -> bool {
    matches!(format, "wav" | "flac" | "mp4" | "aiff" | "caf" | "ogg")
}

pub fn process_file(
    job: &FileJob,
    model: &Model,
    model_path: &Path,
    report: &dyn Fn(FileEvent),
) -> Result<FileResult, String> {
    let started = Instant::now();
    let reader = AudioReader::open(&job.input).map_err(|e| e.to_string())?;
    let info = reader.info().clone();
    let duration = info.duration_seconds();
    let output_format = match job.output_format {
        OutputFormatChoice::Fixed(format) => format,
        OutputFormatChoice::Auto => match duration {
            Some(seconds) if seconds <= 1800.0 => WavFormat::Float32,
            _ => WavFormat::Pcm16,
        },
    };
    let checkpoint_enabled = job.resume || match job.checkpoint {
        CheckpointMode::On => true,
        CheckpointMode::Off => false,
        CheckpointMode::Auto => duration.map(|s| s >= 600.0).unwrap_or(true),
    };
    let ckpt_path = checkpoint_path(&job.voice_path);
    let (input_path, input_size, input_mtime) = file_identity(&job.input);
    let (model_canonical, model_size, model_mtime) = file_identity(model_path);
    let identity = Identity {
        input_path,
        input_size,
        input_mtime,
        model_path: model_canonical,
        model_size,
        model_mtime,
        sample_rate: info.sample_rate,
        channels: info.channels as u64,
        total_frames: info.total_frames,
        policy: job.policy.name().to_string(),
        overlap: job.overlap,
        output_format,
        background: job.background_path.is_some(),
        voice_path: job.voice_path.display().to_string(),
        background_path: job.background_path.as_ref().map(|p| p.display().to_string()),
    };

    let options = IsolateOptions {
        policy: job.policy,
        background: job.background_path.is_some(),
        overlap_seconds: job.overlap,
    };
    let model_rate = model.sample_rate();
    let resampler_probe = Resampler::new(info.sample_rate, model_rate);
    let total_model = info.total_frames.map(|n| resampler_probe.output_len(n));
    let renderer_total = if exact_total(&info.format) { total_model } else { None };
    let chunk = model.chunk_samples();
    let overlap_samples = {
        let probe = model.renderer(options, renderer_total);
        probe.overlap()
    };
    let windows_total = total_model.map(|total| {
        let probe = WindowRenderer::new(chunk, overlap_samples, Some(total));
        probe.windows_total().unwrap_or(0)
    });

    let resumed_checkpoint = if job.resume {
        if !ckpt_path.is_file() {
            return Err(format!(
                "--resume given but no checkpoint exists at {}",
                ckpt_path.display()
            ));
        }
        let checkpoint = Checkpoint::load(&ckpt_path)?;
        if let Some(field) = checkpoint.identity.mismatch(&identity) {
            return Err(format!(
                "cannot resume {}: checkpoint does not match this run ({field}); delete {} to start over",
                job.input.display(),
                ckpt_path.display()
            ));
        }
        Some(checkpoint)
    } else {
        if checkpoint_enabled && ckpt_path.is_file() {
            return Err(format!(
                "a checkpoint from an interrupted run exists at {}; rerun with --resume to continue it, or delete it to start over",
                ckpt_path.display()
            ));
        }
        None
    };
    let resumed = resumed_checkpoint.is_some();

    report(FileEvent::Started(FileStart {
        info: info.clone(),
        output_format,
        resumed,
        windows_total,
    }));

    let result = run_pipeline(
        job,
        model,
        options,
        identity,
        reader,
        info.clone(),
        output_format,
        checkpoint_enabled,
        &ckpt_path,
        resumed_checkpoint,
        total_model,
        renderer_total,
        windows_total,
        started,
        report,
    );
    match result {
        Ok(mut file_result) => {
            file_result.resumed = resumed;
            Ok(file_result)
        }
        Err(message) => {
            if checkpoint_enabled && ckpt_path.is_file() {
                Err(format!(
                    "{message} (checkpoint kept at {}; rerun with --resume to continue)",
                    ckpt_path.display()
                ))
            } else {
                // No resume state worth keeping: remove partials so
                // a failed run leaves no half-written stems behind.
                let _ = std::fs::remove_file(partial_path(&job.voice_path));
                if let Some(background) = &job.background_path {
                    let _ = std::fs::remove_file(partial_path(background));
                }
                Err(message)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pipeline(
    job: &FileJob,
    model: &Model,
    options: IsolateOptions,
    identity: Identity,
    mut reader: AudioReader,
    info: AudioInfo,
    output_format: WavFormat,
    checkpoint_enabled: bool,
    ckpt_path: &Path,
    resumed_checkpoint: Option<Checkpoint>,
    total_model: Option<u64>,
    renderer_total: Option<u64>,
    windows_total: Option<usize>,
    started: Instant,
    report: &dyn Fn(FileEvent),
) -> Result<FileResult, String> {
    let model_rate = model.sample_rate();
    let chunk = model.chunk_samples();
    let overlap_samples = model.renderer(options, renderer_total).overlap();

    let mut previous_elapsed = 0.0f64;
    let mut run = match resumed_checkpoint {
        Some(checkpoint) => {
            // Re-decode and discard what the interrupted run had
            // already consumed; decoders are deterministic, and the
            // restored resampler/renderer state picks up exactly
            // where the checkpoint left off.
            let mut discarded = 0u64;
            while discarded < checkpoint.frames_read {
                let want = ((checkpoint.frames_read - discarded) as usize).min(65_536);
                let piece = reader.read_mono(want).map_err(|e| e.to_string())?;
                if piece.is_empty() {
                    return Err(format!(
                        "cannot resume {}: input ends after {discarded} frames, checkpoint consumed {}",
                        job.input.display(),
                        checkpoint.frames_read
                    ));
                }
                discarded += piece.len() as u64;
            }
            let voice_writer = WavWriter::resume(
                &job.voice_path,
                info.sample_rate,
                output_format,
                checkpoint.voice_rf64,
                checkpoint.voice_frames,
                checkpoint.voice_clipped,
            )
            .map_err(|e| e.to_string())?;
            let background_writer = match &job.background_path {
                Some(path) => Some(
                    WavWriter::resume(
                        path,
                        info.sample_rate,
                        output_format,
                        checkpoint.background_rf64,
                        checkpoint.background_frames,
                        checkpoint.background_clipped,
                    )
                    .map_err(|e| e.to_string())?,
                ),
                None => None,
            };
            let windows = checkpoint.renderer.windows_done;
            previous_elapsed = checkpoint.elapsed_seconds;
            Run {
                    reader,
                    resampler_in: Resampler::restore(
                        info.sample_rate,
                        model_rate,
                        checkpoint.resampler_in,
                    ),
                    renderer: WindowRenderer::restore(
                        chunk,
                        overlap_samples,
                        renderer_total,
                        checkpoint.renderer,
                    ),
                    resampler_out: Resampler::restore(
                        model_rate,
                        info.sample_rate,
                        checkpoint.resampler_out,
                    ),
                    delay: checkpoint.delay,
                    delay_pos: 0,
                    voice_writer,
                    background_writer,
                    voice_sum_sq: checkpoint.voice_sum_sq,
                    voice_peak: checkpoint.voice_peak,
                    background_sum_sq: checkpoint.background_sum_sq,
                    background_peak: checkpoint.background_peak,
                    started,
                    previous_elapsed: checkpoint.elapsed_seconds,
                    checkpointed_windows: windows,
            }
        }
        None => {
            let voice_writer = WavWriter::create(
                &job.voice_path,
                info.sample_rate,
                output_format,
                info.total_frames,
            )
            .map_err(|e| e.to_string())?;
            let background_writer = match &job.background_path {
                Some(path) => Some(
                    WavWriter::create(path, info.sample_rate, output_format, info.total_frames)
                        .map_err(|e| e.to_string())?,
                ),
                None => None,
            };
            Run {
                    reader,
                    resampler_in: Resampler::new(info.sample_rate, model_rate),
                    renderer: model.renderer(options, renderer_total),
                    resampler_out: Resampler::new(model_rate, info.sample_rate),
                    delay: Vec::new(),
                    delay_pos: 0,
                    voice_writer,
                    background_writer,
                    voice_sum_sq: 0.0,
                    voice_peak: 0.0,
                    background_sum_sq: 0.0,
                    background_peak: 0.0,
                    started,
                    previous_elapsed: 0.0,
                    checkpointed_windows: 0,
            }
        }
    };

    let executor = &job.executor;
    let mut pending: VecDeque<(u64, bool, Receiver<Result<Vec<f32>, String>>)> =
        VecDeque::new();
    let stride = (chunk - overlap_samples) as u64;
    let progress = |windows_done: usize, _total: Option<usize>, flushed: u64| {
        // Flushed samples lag one window behind on unknown-length
        // inputs; completed windows are the honest progress there.
        let by_windows = windows_done as u64 * stride;
        let fraction = total_model.filter(|total| *total > 0).map(|total| {
            if windows_total.map(|w| windows_done >= w).unwrap_or(false) {
                1.0
            } else {
                (flushed.max(by_windows) as f64 / total as f64).clamp(0.0, 1.0)
            }
        });
        report(FileEvent::Progress(ProgressInfo {
            windows_done,
            windows_total,
            fraction,
            elapsed_seconds: previous_elapsed + started.elapsed().as_secs_f64(),
        }));
    };

    // Quarter-second native chunks: bounded buffers, and a
    // checkpoint lands soon after each completed window (after each
    // completed batch of parallel windows when several are in
    // flight; a resume recomputes at most that batch).
    let read_chunk = (info.sample_rate as usize / 4).max(1024);
    loop {
        let piece = run.reader.read_mono(read_chunk).map_err(|e| e.to_string())?;
        if piece.is_empty() {
            break;
        }
        if piece.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "{} contains NaN or infinite samples",
                job.input.display()
            ));
        }
        if let (Some(total), true) = (info.total_frames, exact_total(&info.format)) {
            if run.reader.frames_read() > total + info.sample_rate as u64 {
                return Err(format!(
                    "{} holds more audio than its header states ({total} frames); refusing to guess the window layout",
                    job.input.display()
                ));
            }
        }
        run.delay.extend_from_slice(&piece);
        let at_model_rate = run.resampler_in.push(&piece);
        if !at_model_rate.is_empty() {
            let voice = run.renderer.push_samples(&at_model_rate);
            run.emit_model_voice(&voice, None)?;
        }
        submit_available(&mut run, &mut pending, executor, job.policy);
        while pending.len() >= executor.in_flight_limit {
            collect_one(&mut run, &mut pending, &progress, None)?;
            submit_available(&mut run, &mut pending, executor, job.policy);
        }
        if checkpoint_enabled
            && run.renderer.windows_done() >= run.checkpointed_windows + executor.in_flight_limit
            && run.renderer.windows_done() > run.checkpointed_windows
        {
            while !pending.is_empty() {
                collect_one(&mut run, &mut pending, &progress, None)?;
            }
            save_checkpoint(&mut run, &identity, ckpt_path)?;
        } else if checkpoint_enabled
            && pending.is_empty()
            && run.renderer.windows_done() > run.checkpointed_windows
        {
            save_checkpoint(&mut run, &identity, ckpt_path)?;
        }
    }

    if run.reader.frames_read() == 0 {
        return Err(format!("{} decoded to no audio", job.input.display()));
    }
    let actual_frames = run.reader.frames_read();

    // Flush resampler and renderer tails, then align the native
    // output length to the input exactly (pad or trim one sample
    // of resampling round-off, as the batch path always did).
    let tail = run.resampler_in.finish();
    if !tail.is_empty() {
        let voice = run.renderer.push_samples(&tail);
        run.emit_model_voice(&voice, Some(actual_frames))?;
    }
    run.renderer.close_input();
    submit_available(&mut run, &mut pending, executor, job.policy);
    while !pending.is_empty() {
        collect_one(&mut run, &mut pending, &progress, Some(actual_frames))?;
        submit_available(&mut run, &mut pending, executor, job.policy);
    }
    let voice = run.renderer.flush_tail();
    run.emit_model_voice(&voice, Some(actual_frames))?;
    let native_tail = run.resampler_out.finish();
    run.write_native_voice(&native_tail, Some(actual_frames))?;
    let written = run.voice_writer.frames();
    if written < actual_frames {
        let pad = vec![0.0f32; (actual_frames - written) as usize];
        run.write_native_voice(&pad, Some(actual_frames))?;
    }

    let process_seconds = run.elapsed();
    let clipped = run.voice_writer.clipped()
        + run.background_writer.as_ref().map(|w| w.clipped()).unwrap_or(0);
    let voice_frames = run.voice_writer.frames();
    let background_frames = run.background_writer.as_ref().map(|w| w.frames()).unwrap_or(0);
    run.voice_writer.finish().map_err(|e| e.to_string())?;
    if let Some(writer) = run.background_writer.take() {
        writer.finish().map_err(|e| e.to_string())?;
    }
    if checkpoint_enabled {
        let _ = std::fs::remove_file(ckpt_path);
    }

    let rms = |sum_sq: f64, frames: u64| {
        if frames == 0 {
            0.0
        } else {
            (sum_sq / frames as f64).sqrt()
        }
    };
    let mut warning = run.reader.warning().map(|w| w.to_string());
    if run.reader.skipped_packets() > 0 {
        let note = format!(
            "{} damaged packet(s) skipped while decoding",
            run.reader.skipped_packets()
        );
        warning = Some(match warning {
            Some(existing) => format!("{existing}; {note}"),
            None => note,
        });
    }
    Ok(FileResult {
        input: job.input.clone(),
        output: job.voice_path.clone(),
        background: job.background_path.clone(),
        input_format: info.format.clone(),
        output_format,
        sample_rate: info.sample_rate,
        channels: info.channels,
        duration_seconds: actual_frames as f64 / info.sample_rate as f64,
        process_seconds,
        windows: run.renderer.windows_done(),
        voice_rms: rms(run.voice_sum_sq, voice_frames),
        voice_peak: run.voice_peak as f64,
        background_rms: rms(run.background_sum_sq, background_frames),
        background_peak: run.background_peak as f64,
        clipped_samples: clipped,
        skipped_packets: run.reader.skipped_packets(),
        resumed: false,
        warning,
        device: job.executor.label.clone(),
    })
}

type PendingWindow = (u64, bool, Receiver<Result<Vec<f32>, String>>);

fn submit_available(
    run: &mut Run,
    pending: &mut VecDeque<PendingWindow>,
    executor: &WindowPool,
    policy: Policy,
) {
    while pending.len() < executor.in_flight_limit {
        match run.renderer.extract_window() {
            Some(window) => {
                let reply = executor.submit(window.audio, policy);
                pending.push_back((window.start, window.is_final, reply));
            }
            None => break,
        }
    }
}

fn collect_one(
    run: &mut Run,
    pending: &mut VecDeque<PendingWindow>,
    progress: &dyn Fn(usize, Option<usize>, u64),
    target_frames: Option<u64>,
) -> Result<(), String> {
    let (start, is_final, reply) = pending.pop_front().expect("collect with none pending");
    let voice = reply
        .recv()
        .map_err(|_| "window executor stopped unexpectedly".to_string())??;
    let flushed = run.renderer.complete_window(start, is_final, &voice, progress);
    run.emit_model_voice(&flushed, target_frames)
}

fn save_checkpoint(run: &mut Run, identity: &Identity, ckpt_path: &Path) -> Result<(), String> {
    run.voice_writer.sync().map_err(|e| e.to_string())?;
    if let Some(writer) = &mut run.background_writer {
        writer.sync().map_err(|e| e.to_string())?;
    }
    let checkpoint = Checkpoint {
        identity: identity.clone(),
        frames_read: run.reader.frames_read(),
        resampler_in: run.resampler_in.snapshot(),
        renderer: run.renderer.snapshot(),
        resampler_out: run.resampler_out.snapshot(),
        delay: run.delay[run.delay_pos..].to_vec(),
        voice_frames: run.voice_writer.frames(),
        background_frames: run.background_writer.as_ref().map(|w| w.frames()).unwrap_or(0),
        voice_rf64: run.voice_writer.rf64(),
        background_rf64: run.background_writer.as_ref().map(|w| w.rf64()).unwrap_or(false),
        voice_clipped: run.voice_writer.clipped(),
        background_clipped: run.background_writer.as_ref().map(|w| w.clipped()).unwrap_or(0),
        voice_sum_sq: run.voice_sum_sq,
        voice_peak: run.voice_peak,
        background_sum_sq: run.background_sum_sq,
        background_peak: run.background_peak,
        elapsed_seconds: run.elapsed(),
    };
    checkpoint.save(ckpt_path)?;
    run.checkpointed_windows = run.renderer.windows_done();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_roundtrip_and_corruption() {
        let checkpoint = Checkpoint {
            identity: Identity {
                input_path: "/tmp/in.mp3".to_string(),
                input_size: 123,
                input_mtime: 456,
                model_path: "/tmp/model.viq".to_string(),
                model_size: 789,
                model_mtime: 1011,
                sample_rate: 44100,
                channels: 2,
                total_frames: Some(999),
                policy: "foreground".to_string(),
                overlap: Some(0.5),
                output_format: WavFormat::Pcm16,
                background: true,
                voice_path: "out.voice.wav".to_string(),
                background_path: Some("out.background.wav".to_string()),
            },
            frames_read: 4242,
            resampler_in: ResamplerState { buf: vec![0.1, -0.2], base: 3, received: 5, next_out: 4 },
            renderer: RendererState {
                pending: vec![0.3],
                pending_base: 10,
                received: 11,
                next_start: 12,
                prev_start: Some(5),
                windows_done: 2,
                acc: vec![0.4, 0.5],
                weight: vec![1.0, 0.5],
                acc_base: 9,
            },
            resampler_out: ResamplerState { buf: vec![], base: 0, received: 7, next_out: 7 },
            delay: vec![0.6, -0.6],
            voice_frames: 100,
            background_frames: 100,
            voice_rf64: true,
            background_rf64: false,
            voice_clipped: 1,
            background_clipped: 2,
            voice_sum_sq: 1.25,
            voice_peak: 0.75,
            background_sum_sq: 0.5,
            background_peak: 0.25,
            elapsed_seconds: 33.5,
        };
        let bytes = checkpoint.serialize();
        let back = Checkpoint::deserialize(&bytes).unwrap();
        assert_eq!(back.identity, checkpoint.identity);
        assert_eq!(back.frames_read, 4242);
        assert_eq!(back.renderer.windows_done, 2);
        assert_eq!(back.delay, vec![0.6, -0.6]);
        assert_eq!(back.elapsed_seconds, 33.5);
        let mut corrupt = bytes.clone();
        corrupt[20] ^= 0xFF;
        assert!(Checkpoint::deserialize(&corrupt).is_err());
        assert!(Checkpoint::deserialize(&bytes[..10]).is_err());
    }

    #[test]
    fn identity_mismatch_names_the_field() {
        let base = Identity {
            input_path: "a".to_string(),
            input_size: 1,
            input_mtime: 2,
            model_path: "m".to_string(),
            model_size: 3,
            model_mtime: 4,
            sample_rate: 48000,
            channels: 1,
            total_frames: None,
            policy: "both".to_string(),
            overlap: None,
            output_format: WavFormat::Float32,
            background: false,
            voice_path: "v".to_string(),
            background_path: None,
        };
        assert_eq!(base.mismatch(&base.clone()), None);
        let mut other = base.clone();
        other.policy = "foreground".to_string();
        assert_eq!(base.mismatch(&other), Some("policy"));
    }
}
