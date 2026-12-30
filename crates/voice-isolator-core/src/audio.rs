//! Streaming audio input/output: own WAV reader/writer (classic and
//! RF64), decoding of MP3, M4A/AAC/MP4, FLAC, OGG/Vorbis, AIFF,
//! ALAC/CAF and WAV variants through symphonia (pure Rust), channel
//! downmix and Kaiser windowed-sinc resampling. Everything the model
//! sees is mono f32, and nothing here holds a whole file in memory:
//! readers and writers move bounded chunks.

use crate::{err, Error, Result};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const SUPPORTED_FORMATS: &str =
    "WAV, MP3, M4A/AAC/MP4, FLAC, OGG/Vorbis, AIFF, ALAC/CAF";

#[derive(Debug, Clone)]
pub struct Audio {
    /// Mono samples, channels averaged.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Channel count of the source file.
    pub channels: usize,
}

impl Audio {
    pub fn duration_seconds(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate.max(1) as f64
    }
}

/// What a reader knows before decoding: enough to plan a streaming
/// run (progress totals, output format) without touching samples.
#[derive(Debug, Clone)]
pub struct AudioInfo {
    pub sample_rate: u32,
    pub channels: usize,
    /// Total frames per channel, when the container states it.
    pub total_frames: Option<u64>,
    /// Container/codec label detected from the file content.
    pub format: String,
}

impl AudioInfo {
    pub fn duration_seconds(&self) -> Option<f64> {
        self.total_frames
            .map(|frames| frames as f64 / self.sample_rate.max(1) as f64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavFormat {
    /// Mono float32: voice + background sums to the input exactly
    /// and an overshooting voice never clips.
    Float32,
    /// Mono 16-bit PCM: half the size, for long recordings.
    Pcm16,
}

impl WavFormat {
    pub fn name(self) -> &'static str {
        match self {
            WavFormat::Float32 => "float32",
            WavFormat::Pcm16 => "pcm16",
        }
    }
    pub fn from_name(name: &str) -> Result<WavFormat> {
        match name {
            "float32" => Ok(WavFormat::Float32),
            "pcm16" => Ok(WavFormat::Pcm16),
            other => err(format!(
                "unknown output format '{other}' (expected auto, float32 or pcm16)"
            )),
        }
    }
    fn bytes_per_sample(self) -> u64 {
        match self {
            WavFormat::Float32 => 4,
            WavFormat::Pcm16 => 2,
        }
    }
}

/// Container label from magic bytes, never from the extension, so a
/// misnamed file still reports (and decodes as) what it really is.
fn sniff_format(head: &[u8]) -> &'static str {
    if head.len() >= 12 && (&head[0..4] == b"RIFF" || &head[0..4] == b"RF64") && &head[8..12] == b"WAVE" {
        "wav"
    } else if head.len() >= 4 && &head[0..4] == b"fLaC" {
        "flac"
    } else if head.len() >= 4 && &head[0..4] == b"OggS" {
        "ogg"
    } else if head.len() >= 12 && &head[0..4] == b"FORM" && (&head[8..12] == b"AIFF" || &head[8..12] == b"AIFC") {
        "aiff"
    } else if head.len() >= 4 && &head[0..4] == b"caff" {
        "caf"
    } else if head.len() >= 8 && &head[4..8] == b"ftyp" {
        "mp4"
    } else if head.len() >= 3 && &head[0..3] == b"ID3" {
        "mp3"
    } else if head.len() >= 2 && head[0] == 0xFF && head[1] & 0xE0 == 0xE0 {
        // ADTS AAC always has layer bits 00; MPEG audio does not.
        if head[1] & 0x06 == 0 { "aac" } else { "mp3" }
    } else {
        "unknown"
    }
}

fn check_rate_channels(path: &Path, rate: u32, channels: usize) -> Result<()> {
    if rate == 0 || rate > 768_000 {
        return err(format!(
            "{} has an unsupported sample rate ({rate} Hz)",
            path.display()
        ));
    }
    if channels == 0 || channels > 8 {
        return err(format!(
            "{} has an unsupported channel count ({channels})",
            path.display()
        ));
    }
    Ok(())
}


/// A virtual CAF file view with packet-table padding removed.
/// Some CAF writers pad the `pakt` chunk (and the file) with zero
/// bytes the CAF demuxer rejects; this source deletes that padding
/// range and patches the chunk size, streaming from the real file.
struct CafSource {
    file: File,
    len: u64,
    pos: u64,
    delete_start: u64,
    delete_len: u64,
    patch_offset: u64,
    patch_bytes: [u8; 8],
}

impl CafSource {
    fn physical(&self, virtual_pos: u64) -> u64 {
        if virtual_pos < self.delete_start {
            virtual_pos
        } else {
            virtual_pos + self.delete_len
        }
    }
}

impl Read for CafSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self.len.saturating_sub(self.pos) as usize;
        if remaining == 0 {
            return Ok(0);
        }
        let mut limit = buf.len().min(remaining);
        if self.pos < self.delete_start {
            limit = limit.min((self.delete_start - self.pos) as usize);
        }
        self.file.seek(SeekFrom::Start(self.physical(self.pos)))?;
        let count = self.file.read(&mut buf[..limit])?;
        for i in 0..count {
            let at = self.pos + i as u64;
            if at >= self.patch_offset && at < self.patch_offset + 8 {
                buf[i] = self.patch_bytes[(at - self.patch_offset) as usize];
            }
        }
        self.pos += count as u64;
        Ok(count)
    }
}

impl Seek for CafSource {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        let target = match position {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::Current(n) => self.pos as i128 + n as i128,
            SeekFrom::End(n) => self.len as i128 + n as i128,
        };
        if target < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek before start of file",
            ));
        }
        self.pos = target as u64;
        Ok(self.pos)
    }
}

impl symphonia::core::io::MediaSource for CafSource {
    fn is_seekable(&self) -> bool {
        true
    }
    fn byte_len(&self) -> Option<u64> {
        Some(self.len)
    }
}

/// Detects packet-table padding in a CAF file. Returns the virtual
/// source parameters when padding is present.
fn caf_padding(path: &Path) -> Option<(u64, u64, u64, u64, [u8; 8])> {
    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut frames_per_packet = 0u32;
    let mut pos = 8u64;
    let mut effective_len = file_len;
    let mut padding: Option<(u64, u64, u64, [u8; 8])> = None;
    loop {
        if pos + 12 > file_len {
            if pos > 8 && pos < file_len {
                effective_len = pos;
            }
            break;
        }
        file.seek(SeekFrom::Start(pos)).ok()?;
        let mut header = [0u8; 12];
        file.read_exact(&mut header).ok()?;
        let size = i64::from_be_bytes(header[4..12].try_into().unwrap());
        if size < 0 {
            break;
        }
        let end = pos + 12 + size as u64;
        if end > file_len {
            break;
        }
        match &header[0..4] {
            b"desc" if size == 32 => {
                let mut desc = [0u8; 32];
                file.read_exact(&mut desc).ok()?;
                frames_per_packet = u32::from_be_bytes(desc[20..24].try_into().unwrap());
            }
            b"pakt" if size >= 24 && size <= 16_000_000 => {
                let mut table = vec![0u8; size as usize];
                file.read_exact(&mut table).ok()?;
                let total_packets = i64::from_be_bytes(table[0..8].try_into().unwrap());
                if total_packets < 0 {
                    return None;
                }
                let mut at = 24usize;
                let varint = |table: &[u8], at: &mut usize| -> Option<()> {
                    loop {
                        let byte = *table.get(*at)?;
                        *at += 1;
                        if byte & 0x80 == 0 {
                            return Some(());
                        }
                    }
                };
                for _ in 0..total_packets {
                    varint(&table, &mut at)?;
                    if frames_per_packet == 0 {
                        varint(&table, &mut at)?;
                    }
                }
                let pad = size as usize - at;
                if pad > 0 {
                    let delete_start = pos + 12 + at as u64;
                    let patch = (size as u64 - pad as u64).to_be_bytes();
                    padding = Some((delete_start, pad as u64, pos + 4, patch));
                }
            }
            _ => {}
        }
        pos = end;
    }
    match padding {
        Some((delete_start, delete_len, patch_offset, patch)) => Some((
            effective_len - delete_len,
            delete_start,
            delete_len,
            patch_offset,
            patch,
        )),
        None if effective_len < file_len => {
            // Trailing padding only: cap the source, delete nothing.
            Some((effective_len, effective_len, 0, 0, [0; 8]))
        }
        None => None,
    }
}

struct WavInner {
    file: File,
    data_start: u64,
    frames: u64,
    next_frame: u64,
    tag: u16,
    bits: u16,
    channels: usize,
    frame_bytes: usize,
}

struct SymInner {
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::audio::AudioDecoder>,
    track_id: u32,
    pending: Vec<f32>,
    pending_pos: usize,
    eof: bool,
}

enum ReaderInner {
    Wav(WavInner),
    Symphonia(SymInner),
}

/// Streaming decoder: mono f32 chunks at the native sample rate,
/// channels averaged. Detection is by content; the extension is
/// only a probe hint for symphonia.
pub struct AudioReader {
    info: AudioInfo,
    inner: ReaderInner,
    frames_read: u64,
    skipped_packets: u64,
    warning: Option<String>,
    path: PathBuf,
}

impl AudioReader {
    pub fn open(path: &Path) -> Result<AudioReader> {
        let mut file = File::open(path)
            .map_err(|e| Error(format!("cannot open {}: {e}", path.display())))?;
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if file_len == 0 {
            return err(format!("{} is empty: no audio to isolate", path.display()));
        }
        let mut head = [0u8; 16];
        let head_len = file.read(&mut head).unwrap_or(0);
        let format = sniff_format(&head[..head_len]).to_string();
        file.seek(SeekFrom::Start(0))?;
        if format == "wav" {
            if let Some(reader) = Self::open_wav(path, file, file_len)? {
                return Ok(reader);
            }
            // A WAV encoding our reader does not cover (ADPCM, mu-law,
            // ...): fall through to symphonia below.
        }
        Self::open_symphonia(path, format)
    }

    /// Own WAV reader for PCM/float (classic + RF64). Returns None
    /// for other WAV encodings so symphonia can take them.
    fn open_wav(path: &Path, mut file: File, file_len: u64) -> Result<Option<AudioReader>> {
        let mut header = [0u8; 12];
        file.read_exact(&mut header)
            .map_err(|e| Error(format!("cannot read {}: {e}", path.display())))?;
        let rf64 = &header[0..4] == b"RF64";
        let mut format: Option<(u16, u16, u32, u16)> = None; // tag, channels, rate, bits
        let mut data: Option<(u64, u64)> = None; // offset, bytes
        let mut ds64_data_len: Option<u64> = None;
        let mut warning = None;
        let mut pos = 12u64;
        while pos + 8 <= file_len {
            file.seek(SeekFrom::Start(pos))?;
            let mut chunk = [0u8; 8];
            if file.read_exact(&mut chunk).is_err() {
                break;
            }
            let size32 = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let start = pos + 8;
            match &chunk[0..4] {
                b"fmt " if size32 >= 16 => {
                    let mut fmt = vec![0u8; (size32 as usize).min(64)];
                    file.seek(SeekFrom::Start(start))?;
                    file.read_exact(&mut fmt)
                        .map_err(|e| Error(format!("cannot read {}: {e}", path.display())))?;
                    let mut tag = u16::from_le_bytes(fmt[0..2].try_into().unwrap());
                    let channels = u16::from_le_bytes(fmt[2..4].try_into().unwrap());
                    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                    let bits = u16::from_le_bytes(fmt[14..16].try_into().unwrap());
                    if tag == 0xFFFE && fmt.len() >= 40 {
                        // WAVE_FORMAT_EXTENSIBLE: real tag is the GUID head.
                        tag = u16::from_le_bytes(fmt[24..26].try_into().unwrap());
                    }
                    format = Some((tag, channels, rate, bits));
                }
                b"ds64" if size32 >= 28 => {
                    let mut ds = [0u8; 28];
                    file.seek(SeekFrom::Start(start))?;
                    file.read_exact(&mut ds)
                        .map_err(|e| Error(format!("cannot read {}: {e}", path.display())))?;
                    ds64_data_len = Some(u64::from_le_bytes(ds[8..16].try_into().unwrap()));
                }
                b"data" => {
                    let declared = if rf64 && size32 == u32::MAX {
                        ds64_data_len.unwrap_or_else(|| file_len.saturating_sub(start))
                    } else if size32 == u32::MAX {
                        file_len.saturating_sub(start)
                    } else {
                        size32 as u64
                    };
                    let available = file_len.saturating_sub(start);
                    if declared > available {
                        warning = Some(format!(
                            "{} is truncated: header promises {declared} data bytes, file holds {available}",
                            path.display()
                        ));
                    }
                    data = Some((start, declared.min(available)));
                    if format.is_some() {
                        break;
                    }
                }
                _ => {}
            }
            if size32 == u32::MAX {
                break;
            }
            pos = start + size32 as u64 + (size32 as u64 & 1);
        }
        let (tag, channels, rate, bits) = match format {
            Some(f) => f,
            None => return err(format!("{} is a WAV file with no fmt chunk", path.display())),
        };
        let own = matches!((tag, bits), (1, 8) | (1, 16) | (1, 24) | (1, 32) | (3, 32) | (3, 64));
        if !own {
            return Ok(None);
        }
        let (data_start, data_len) = match data {
            Some(d) => d,
            None => return err(format!("{} is a WAV file with no data chunk", path.display())),
        };
        check_rate_channels(path, rate, channels as usize)?;
        let frame_bytes = (bits as usize).div_ceil(8) * channels as usize;
        let frames = data_len / frame_bytes as u64;
        if frames == 0 {
            return err(format!("{} contains no samples", path.display()));
        }
        Ok(Some(AudioReader {
            info: AudioInfo {
                sample_rate: rate,
                channels: channels as usize,
                total_frames: Some(frames),
                format: "wav".to_string(),
            },
            inner: ReaderInner::Wav(WavInner {
                file,
                data_start,
                frames,
                next_frame: 0,
                tag,
                bits,
                channels: channels as usize,
                frame_bytes,
            }),
            frames_read: 0,
            skipped_packets: 0,
            warning,
            path: path.to_path_buf(),
        }))
    }

    fn open_symphonia(path: &Path, format_label: String) -> Result<AudioReader> {
        use symphonia::core::codecs::audio::AudioDecoderOptions;
        use symphonia::core::codecs::CodecParameters;
        use symphonia::core::formats::probe::Hint;
        use symphonia::core::formats::{FormatOptions, TrackType};
        use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
        use symphonia::core::meta::MetadataOptions;

        let file = File::open(path)
            .map_err(|e| Error(format!("cannot open {}: {e}", path.display())))?;
        let source: Box<dyn symphonia::core::io::MediaSource> =
            match (format_label.as_str(), caf_padding(path)) {
                ("caf", Some((len, delete_start, delete_len, patch_offset, patch_bytes))) => {
                    Box::new(CafSource {
                        file,
                        len,
                        pos: 0,
                        delete_start,
                        delete_len,
                        patch_offset,
                        patch_bytes,
                    })
                }
                _ => Box::new(file),
            };
        let mss = MediaSourceStream::new(source, MediaSourceStreamOptions::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let format = symphonia::default::get_probe()
            .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
            .map_err(|e| {
                Error(format!(
                    "cannot decode {} as audio (supported: {SUPPORTED_FORMATS}): {e}",
                    path.display()
                ))
            })?;
        let track = format.default_track(TrackType::Audio).ok_or_else(|| {
            Error(format!(
                "{} has no audio track (supported: {SUPPORTED_FORMATS})",
                path.display()
            ))
        })?;
        let track_id = track.id;
        let params = match &track.codec_params {
            Some(CodecParameters::Audio(p)) => p.clone(),
            _ => {
                return err(format!(
                    "{} has no audio codec parameters (supported: {SUPPORTED_FORMATS})",
                    path.display()
                ))
            }
        };
        let mut total_frames = track.num_frames.filter(|n| *n > 0);
        if total_frames.is_none() {
            if let (Some(duration), Some(time_base), Some(rate)) =
                (track.duration, track.time_base, params.sample_rate)
            {
                let seconds = duration.get() as f64 * time_base.numer.get() as f64
                    / time_base.denom.get() as f64;
                let frames = (seconds * rate as f64).round() as u64;
                if frames > 0 {
                    total_frames = Some(frames);
                }
            }
        }
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .map_err(|e| {
                Error(format!(
                    "unsupported audio codec in {} (supported: {SUPPORTED_FORMATS}): {e}",
                    path.display()
                ))
            })?;
        let mut reader = AudioReader {
            info: AudioInfo {
                sample_rate: params.sample_rate.unwrap_or(0),
                channels: params.channels.map(|c| c.count()).unwrap_or(0),
                total_frames,
                format: format_label,
            },
            inner: ReaderInner::Symphonia(SymInner {
                format,
                decoder,
                track_id,
                pending: Vec::new(),
                pending_pos: 0,
                eof: false,
            }),
            frames_read: 0,
            skipped_packets: 0,
            warning: None,
            path: path.to_path_buf(),
        };
        // Some codecs only state rate/channels in the first packet.
        if reader.info.sample_rate == 0 || reader.info.channels == 0 {
            reader.fill_pending()?;
            if reader.info.sample_rate == 0 || reader.info.channels == 0 {
                return err(format!("{} decoded to no audio", path.display()));
            }
        }
        check_rate_channels(path, reader.info.sample_rate, reader.info.channels)?;
        Ok(reader)
    }

    pub fn info(&self) -> &AudioInfo {
        &self.info
    }
    pub fn frames_read(&self) -> u64 {
        self.frames_read
    }
    pub fn skipped_packets(&self) -> u64 {
        self.skipped_packets
    }
    pub fn warning(&self) -> Option<&str> {
        self.warning.as_deref()
    }

    /// Decodes one packet into the pending mono buffer. Returns
    /// false at end of stream. Bad packets are counted and skipped,
    /// never silently: the caller reports `skipped_packets`.
    fn fill_pending(&mut self) -> Result<bool> {
        use symphonia::core::errors::Error as SymError;
        let inner = match &mut self.inner {
            ReaderInner::Symphonia(inner) => inner,
            ReaderInner::Wav(_) => return Ok(false),
        };
        if inner.eof {
            return Ok(false);
        }
        loop {
            let packet = match inner.format.next_packet() {
                Ok(Some(p)) => p,
                Ok(None) => {
                    inner.eof = true;
                    return Ok(false);
                }
                Err(SymError::ResetRequired) => {
                    return err(format!("{} changed format mid-stream", self.path.display()));
                }
                Err(e) => return err(format!("cannot read {}: {e}", self.path.display())),
            };
            if packet.track_id != inner.track_id {
                continue;
            }
            match inner.decoder.decode(&packet) {
                Ok(buf) => {
                    let rate = buf.spec().rate();
                    let channels = buf.spec().channels().count();
                    if self.info.sample_rate == 0 {
                        self.info.sample_rate = rate;
                        self.info.channels = channels;
                    } else if rate != self.info.sample_rate || channels != self.info.channels {
                        return err(format!("{} changed format mid-stream", self.path.display()));
                    }
                    let mut interleaved = Vec::new();
                    buf.copy_to_vec_interleaved::<f32>(&mut interleaved);
                    if channels > 0 {
                        inner.pending.reserve(interleaved.len() / channels);
                        for frame in interleaved.chunks_exact(channels) {
                            inner.pending.push(frame.iter().sum::<f32>() / channels as f32);
                        }
                    }
                    return Ok(true);
                }
                Err(SymError::DecodeError(_)) => {
                    self.skipped_packets += 1;
                    continue;
                }
                Err(e) => return err(format!("cannot decode {}: {e}", self.path.display())),
            }
        }
    }

    /// Up to `max_frames` mono samples; empty means end of stream.
    pub fn read_mono(&mut self, max_frames: usize) -> Result<Vec<f32>> {
        if max_frames == 0 {
            return Ok(Vec::new());
        }
        let out = match &mut self.inner {
            ReaderInner::Wav(inner) => {
                let count = max_frames.min((inner.frames - inner.next_frame) as usize);
                if count == 0 {
                    return Ok(Vec::new());
                }
                let mut bytes = vec![0u8; count * inner.frame_bytes];
                inner
                    .file
                    .seek(SeekFrom::Start(
                        inner.data_start + inner.next_frame * inner.frame_bytes as u64,
                    ))
                    .and_then(|_| inner.file.read_exact(&mut bytes))
                    .map_err(|e| Error(format!("cannot read {}: {e}", self.path.display())))?;
                inner.next_frame += count as u64;
                let bytes_per = inner.frame_bytes / inner.channels;
                let mut samples = Vec::with_capacity(count);
                for f in 0..count {
                    let mut sum = 0.0f32;
                    for ch in 0..inner.channels {
                        let at = f * inner.frame_bytes + ch * bytes_per;
                        let raw = &bytes[at..at + bytes_per];
                        let v = match (inner.tag, inner.bits) {
                            (1, 8) => (raw[0] as f32 - 128.0) / 128.0,
                            (1, 16) => i16::from_le_bytes(raw.try_into().unwrap()) as f32 / 32768.0,
                            (1, 24) => {
                                let v = (raw[0] as i32)
                                    | ((raw[1] as i32) << 8)
                                    | ((raw[2] as i32) << 16);
                                ((v << 8) >> 8) as f32 / 8388608.0
                            }
                            (1, 32) => {
                                i32::from_le_bytes(raw.try_into().unwrap()) as f32 / 2147483648.0
                            }
                            (3, 32) => f32::from_le_bytes(raw.try_into().unwrap()),
                            (3, 64) => f64::from_le_bytes(raw.try_into().unwrap()) as f32,
                            _ => 0.0,
                        };
                        sum += v;
                    }
                    samples.push(sum / inner.channels as f32);
                }
                samples
            }
            ReaderInner::Symphonia(_) => {
                loop {
                    let available = match &self.inner {
                        ReaderInner::Symphonia(inner) => {
                            inner.pending.len() - inner.pending_pos
                        }
                        _ => unreachable!(),
                    };
                    if available >= max_frames {
                        break;
                    }
                    if !self.fill_pending()? {
                        break;
                    }
                }
                let inner = match &mut self.inner {
                    ReaderInner::Symphonia(inner) => inner,
                    _ => unreachable!(),
                };
                let count = max_frames.min(inner.pending.len() - inner.pending_pos);
                let out = inner.pending[inner.pending_pos..inner.pending_pos + count].to_vec();
                inner.pending_pos += count;
                if inner.pending_pos == inner.pending.len() {
                    inner.pending.clear();
                    inner.pending_pos = 0;
                } else if inner.pending_pos > 65_536 {
                    inner.pending.drain(..inner.pending_pos);
                    inner.pending_pos = 0;
                }
                out
            }
        };
        self.frames_read += out.len() as u64;
        Ok(out)
    }
}

/// Header-only probe for planning (batch totals, format choice).
pub fn probe_audio(path: &Path) -> Result<AudioInfo> {
    Ok(AudioReader::open(path)?.info().clone())
}

/// Reads a whole file as mono f32 at its native sample rate.
/// Kept for short clips and tests; long recordings should stream
/// through `AudioReader` instead.
pub fn read_audio(path: &Path) -> Result<Audio> {
    let mut reader = AudioReader::open(path)?;
    let mut samples = Vec::new();
    loop {
        let chunk = reader.read_mono(65_536)?;
        if chunk.is_empty() {
            break;
        }
        samples.extend_from_slice(&chunk);
    }
    if samples.is_empty() {
        return err(format!("{} decoded to no audio", path.display()));
    }
    Ok(Audio {
        samples,
        sample_rate: reader.info.sample_rate,
        channels: reader.info.channels,
    })
}

/// Incremental mono WAV writer. Samples land in `<name>.partial`
/// beside the target and are renamed into place by `finish`, so a
/// failure never leaves a truncated file under the final name; the
/// partial is exactly what checkpoint/resume continues from.
/// Classic RIFF headers up to the 4 GiB limit, RF64 beyond it (and
/// when the total length is unknown up front).
pub struct WavWriter {
    file: BufWriter<File>,
    staging: PathBuf,
    target: PathBuf,
    sample_rate: u32,
    format: WavFormat,
    rf64: bool,
    frames: u64,
    clipped: u64,
}

fn staging_path(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_owned();
    name.push(".partial");
    PathBuf::from(name)
}

impl WavWriter {
    pub fn create(
        target: &Path,
        sample_rate: u32,
        format: WavFormat,
        expected_frames: Option<u64>,
    ) -> Result<WavWriter> {
        let rf64 = match expected_frames {
            Some(frames) => frames * format.bytes_per_sample() > 0xFF00_0000,
            None => true,
        };
        let staging = staging_path(target);
        let mut file = BufWriter::new(File::create(&staging).map_err(|e| {
            Error(format!("cannot write {}: {e}", staging.display()))
        })?);
        file.write_all(&Self::header(sample_rate, format, rf64, 0))
            .map_err(|e| Error(format!("cannot write {}: {e}", staging.display())))?;
        Ok(WavWriter {
            file,
            staging,
            target: target.to_path_buf(),
            sample_rate,
            format,
            rf64,
            frames: 0,
            clipped: 0,
        })
    }

    /// Reopens the partial left by an interrupted run, truncating
    /// anything past `frames` (written after the last checkpoint).
    pub fn resume(
        target: &Path,
        sample_rate: u32,
        format: WavFormat,
        rf64: bool,
        frames: u64,
        clipped: u64,
    ) -> Result<WavWriter> {
        let staging = staging_path(target);
        let raw = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&staging)
            .map_err(|e| {
                Error(format!(
                    "cannot resume {}: partial file {} is missing or unreadable: {e}",
                    target.display(),
                    staging.display()
                ))
            })?;
        let header_len = Self::header(sample_rate, format, rf64, 0).len() as u64;
        let want = header_len + frames * format.bytes_per_sample();
        let have = raw.metadata().map(|m| m.len()).unwrap_or(0);
        if have < want {
            return err(format!(
                "cannot resume {}: partial file holds {have} bytes, checkpoint needs {want}",
                target.display()
            ));
        }
        raw.set_len(want)?;
        let mut file = BufWriter::new(raw);
        file.seek(SeekFrom::End(0))?;
        Ok(WavWriter {
            file,
            staging,
            target: target.to_path_buf(),
            sample_rate,
            format,
            rf64,
            frames,
            clipped,
        })
    }

    fn header(sample_rate: u32, format: WavFormat, rf64: bool, frames: u64) -> Vec<u8> {
        let bytes_per = format.bytes_per_sample() as u32;
        let data_len = frames * bytes_per as u64;
        let mut out = Vec::with_capacity(80);
        out.extend_from_slice(if rf64 { b"RF64" } else { b"RIFF" });
        let riff_size = if rf64 {
            u32::MAX
        } else {
            (36 + data_len) as u32
        };
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        if rf64 {
            out.extend_from_slice(b"ds64");
            out.extend_from_slice(&28u32.to_le_bytes());
            out.extend_from_slice(&(72 + data_len).to_le_bytes()); // riff size
            out.extend_from_slice(&data_len.to_le_bytes());
            out.extend_from_slice(&frames.to_le_bytes()); // sample count
            out.extend_from_slice(&0u32.to_le_bytes()); // no table
        }
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&match format {
            WavFormat::Float32 => 3u16,
            WavFormat::Pcm16 => 1u16,
        }.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * bytes_per).to_le_bytes());
        out.extend_from_slice(&(bytes_per as u16).to_le_bytes());
        out.extend_from_slice(&((bytes_per * 8) as u16).to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&if rf64 { u32::MAX } else { data_len as u32 }.to_le_bytes());
        out
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }
    pub fn clipped(&self) -> u64 {
        self.clipped
    }
    pub fn rf64(&self) -> bool {
        self.rf64
    }
    pub fn staging(&self) -> &Path {
        &self.staging
    }

    pub fn write(&mut self, samples: &[f32]) -> Result<()> {
        if samples.iter().any(|v| !v.is_finite()) {
            return err(format!(
                "refusing to write NaN or infinite samples to {}",
                self.target.display()
            ));
        }
        if !self.rf64
            && (self.frames + samples.len() as u64) * self.format.bytes_per_sample()
                > 0xFF00_0000
        {
            return err(format!(
                "{} would exceed the classic WAV size limit; use --output-format pcm16 for very long recordings",
                self.target.display()
            ));
        }
        let mut bytes = Vec::with_capacity(samples.len() * self.format.bytes_per_sample() as usize);
        match self.format {
            WavFormat::Float32 => {
                for s in samples {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
            WavFormat::Pcm16 => {
                for s in samples {
                    if *s > 32767.0 / 32768.0 || *s < -1.0 {
                        self.clipped += 1;
                    }
                    let v = (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        self.file
            .write_all(&bytes)
            .map_err(|e| Error(format!("cannot write {}: {e}", self.staging.display())))?;
        self.frames += samples.len() as u64;
        Ok(())
    }

    /// Flushes and syncs the partial, so a checkpoint written after
    /// this call never claims samples the disk does not hold.
    pub fn sync(&mut self) -> Result<()> {
        self.file.flush()?;
        self.file.get_ref().sync_data()?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.file.flush()?;
        let header = Self::header(self.sample_rate, self.format, self.rf64, self.frames);
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header)?;
        self.file.flush()?;
        self.file.get_ref().sync_data()?;
        drop(self.file);
        if self.target.exists() {
            let _ = std::fs::remove_file(&self.target);
        }
        std::fs::rename(&self.staging, &self.target).map_err(|e| {
            Error(format!("cannot write {}: {e}", self.target.display()))
        })?;
        Ok(self.frames)
    }
}

/// Writes a whole mono float32 WAV (short clips, tests).
pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let mut writer = WavWriter::create(path, sample_rate, WavFormat::Float32, Some(samples.len() as u64))?;
    writer.write(samples)?;
    writer.finish()?;
    Ok(())
}

/// Serializable resampler state for checkpoint/resume.
#[derive(Debug, Clone)]
pub struct ResamplerState {
    pub buf: Vec<f32>,
    pub base: u64,
    pub received: u64,
    pub next_out: u64,
}

/// Streaming Kaiser windowed-sinc resampling (beta 8.6, 64-tap
/// kernel), the same family upstream uses. Output is identical to
/// the batch `resample` below; memory is one kernel width plus the
/// chunk being pushed, regardless of stream length.
pub struct Resampler {
    from: u32,
    to: u32,
    ratio: f64,
    half: isize,
    taps: usize,
    table: Vec<f32>,
    buf: Vec<f32>,
    base: u64,
    received: u64,
    next_out: u64,
    finished: bool,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Resampler {
        let ratio = to as f64 / from.max(1) as f64;
        let (half, taps, table) = if from == to {
            (0, 0, Vec::new())
        } else {
            // Kernel half-width in input samples; wider when
            // downsampling so the cutoff tracks the lower Nyquist.
            let cutoff = ratio.min(1.0) * 0.92;
            let half = (32.0 / cutoff).ceil() as isize;
            let taps = (2 * half + 1) as usize;
            let phases = 1024usize;
            let beta = 8.6f64;
            let i0_beta = bessel_i0(beta);
            let mut table = vec![0.0f32; phases * taps];
            for p in 0..phases {
                let frac = p as f64 / phases as f64;
                let mut sum = 0.0f64;
                for t in 0..taps {
                    let x = (t as isize - half) as f64 - frac;
                    let arg = cutoff * x;
                    let sinc = if arg.abs() < 1e-9 {
                        1.0
                    } else {
                        (std::f64::consts::PI * arg).sin() / (std::f64::consts::PI * arg)
                    };
                    let u = x / (half as f64 + 1.0);
                    let window = if u.abs() >= 1.0 {
                        0.0
                    } else {
                        bessel_i0(beta * (1.0 - u * u).sqrt()) / i0_beta
                    };
                    let v = cutoff * sinc * window;
                    table[p * taps + t] = v as f32;
                    sum += v;
                }
                if sum.abs() > 1e-12 {
                    for t in 0..taps {
                        table[p * taps + t] = (table[p * taps + t] as f64 / sum) as f32;
                    }
                }
            }
            (half, taps, table)
        };
        Resampler {
            from,
            to,
            ratio,
            half,
            taps,
            table,
            buf: Vec::new(),
            base: 0,
            received: 0,
            next_out: 0,
            finished: false,
        }
    }

    pub fn restore(from: u32, to: u32, state: ResamplerState) -> Resampler {
        let mut resampler = Resampler::new(from, to);
        resampler.buf = state.buf;
        resampler.base = state.base;
        resampler.received = state.received;
        resampler.next_out = state.next_out;
        resampler
    }

    pub fn snapshot(&self) -> ResamplerState {
        ResamplerState {
            buf: self.buf.clone(),
            base: self.base,
            received: self.received,
            next_out: self.next_out,
        }
    }

    pub fn received(&self) -> u64 {
        self.received
    }
    pub fn produced(&self) -> u64 {
        self.next_out
    }
    /// Exact output length for a known input length.
    pub fn output_len(&self, input_len: u64) -> u64 {
        if self.from == self.to {
            input_len
        } else if input_len == 0 {
            0
        } else {
            ((input_len as f64 * self.ratio).round() as u64).max(1)
        }
    }

    fn emit_one(&self, out_index: u64) -> f32 {
        let pos = out_index as f64 / self.ratio;
        let center = pos.floor() as i64;
        let phases = 1024usize;
        let phase = (((pos - center as f64) * phases as f64) as usize).min(phases - 1);
        let row = &self.table[phase * self.taps..(phase + 1) * self.taps];
        let mut acc = 0.0f32;
        for t in 0..self.taps {
            let idx = center + (t as i64 - self.half as i64);
            if idx >= self.base as i64 && (idx as u64) < self.received {
                acc += row[t] * self.buf[(idx as u64 - self.base) as usize];
            }
        }
        acc
    }

    fn trim(&mut self) {
        if self.from == self.to {
            return;
        }
        let center = (self.next_out as f64 / self.ratio).floor() as i64;
        let keep_from = (center - self.half as i64).max(0) as u64;
        if keep_from > self.base {
            let drop = ((keep_from - self.base) as usize).min(self.buf.len());
            self.buf.drain(..drop);
            self.base += drop as u64;
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.from == self.to {
            self.received += samples.len() as u64;
            self.next_out += samples.len() as u64;
            self.base = self.received;
            return samples.to_vec();
        }
        self.buf.extend_from_slice(samples);
        self.received += samples.len() as u64;
        let mut out = Vec::new();
        loop {
            let center = (self.next_out as f64 / self.ratio).floor() as i64;
            if center + self.half as i64 > self.received as i64 - 1 {
                break;
            }
            out.push(self.emit_one(self.next_out));
            self.next_out += 1;
        }
        self.trim();
        out
    }

    pub fn finish(&mut self) -> Vec<f32> {
        if self.finished || self.from == self.to {
            self.finished = true;
            return Vec::new();
        }
        self.finished = true;
        let total = self.output_len(self.received);
        let mut out = Vec::new();
        while self.next_out < total {
            out.push(self.emit_one(self.next_out));
            self.next_out += 1;
        }
        out
    }
}

/// Batch resampling, identical output to the streaming resampler.
/// Identity when the rates match.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mut resampler = Resampler::new(from, to);
    let mut out = resampler.push(samples);
    out.extend_from_slice(&resampler.finish());
    out
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let y = x * x / 4.0;
    for k in 1..40 {
        term *= y / (k as f64 * k as f64);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("vi-audio-{}-{name}", std::process::id()))
    }

    #[test]
    fn wav_roundtrip() {
        let path = temp_path("roundtrip.wav");
        let x: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        write_wav(&path, &x, 48000).unwrap();
        let back = read_audio(&path).unwrap();
        assert_eq!(back.sample_rate, 48000);
        assert_eq!(back.channels, 1);
        assert_eq!(back.samples, x);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn wav_detected_by_content_not_extension() {
        let path = temp_path("misnamed.mp3");
        let x: Vec<f32> = (0..960).map(|i| (i as f32 * 0.02).sin() * 0.25).collect();
        write_wav(&path, &x, 44100).unwrap();
        let info = probe_audio(&path).unwrap();
        assert_eq!(info.format, "wav");
        assert_eq!(info.total_frames, Some(960));
        let mut reader = AudioReader::open(&path).unwrap();
        let mut got = Vec::new();
        loop {
            let chunk = reader.read_mono(100).unwrap();
            if chunk.is_empty() {
                break;
            }
            got.extend_from_slice(&chunk);
        }
        assert_eq!(got, x);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn pcm16_writer_roundtrip_and_clipping() {
        let path = temp_path("pcm16.wav");
        let x = vec![0.0, 0.5, -0.5, 1.5, -1.5, 0.25];
        let mut writer = WavWriter::create(&path, 48000, WavFormat::Pcm16, Some(x.len() as u64)).unwrap();
        writer.write(&x).unwrap();
        assert_eq!(writer.clipped(), 2);
        writer.finish().unwrap();
        let back = read_audio(&path).unwrap();
        assert_eq!(back.samples.len(), x.len());
        assert!((back.samples[1] - 0.5).abs() < 0.001);
        assert!(back.samples[3] > 0.999);
        assert!(back.samples[4] < -0.999);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rf64_writer_roundtrip() {
        let path = temp_path("rf64.wav");
        let x: Vec<f32> = (0..480).map(|i| (i as f32 * 0.03).sin() * 0.4).collect();
        // Expected length past the classic limit forces RF64.
        let mut writer =
            WavWriter::create(&path, 48000, WavFormat::Pcm16, Some(3_000_000_000)).unwrap();
        assert!(writer.rf64());
        writer.write(&x).unwrap();
        writer.finish().unwrap();
        let head = std::fs::read(&path).unwrap();
        assert_eq!(&head[0..4], b"RF64");
        let back = read_audio(&path).unwrap();
        assert_eq!(back.samples.len(), x.len());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn garbage_and_empty_files_error_loudly() {
        let path = temp_path("garbage.bin");
        std::fs::write(&path, b"this is not audio at all, just text padding......").unwrap();
        let message = match AudioReader::open(&path) {
            Ok(_) => panic!("garbage must not open"),
            Err(e) => e.to_string(),
        };
        assert!(message.contains("supported"), "{message}");
        std::fs::write(&path, b"").unwrap();
        assert!(AudioReader::open(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resample_keeps_tone() {
        let sr = 44100u32;
        let x: Vec<f32> = (0..sr as usize)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr as f32).sin() * 0.8)
            .collect();
        let y = resample(&x, sr, 48000);
        assert!((y.len() as i64 - 48000).abs() <= 1);
        let rms = (y[4800..43200].iter().map(|v| v * v).sum::<f32>() / 38400.0).sqrt();
        assert!((rms - 0.8 / std::f32::consts::SQRT_2).abs() < 0.01, "rms={rms}");
        let same = resample(&x, sr, sr);
        assert_eq!(same, x);
    }

    #[test]
    fn streaming_resampler_matches_batch() {
        for (from, to) in [(44100, 48000), (48000, 44100), (16000, 48000), (48000, 8000)] {
            let x: Vec<f32> = (0..from as usize / 2)
                .map(|i| (i as f32 * 0.017).sin() * 0.6 + (i as f32 * 0.11).cos() * 0.2)
                .collect();
            let batch = resample(&x, from, to);
            let mut streaming = Resampler::new(from, to);
            let mut got = Vec::new();
            let mut at = 0;
            for step in [1usize, 7, 1000, 333, 8192, 17] {
                let end = (at + step).min(x.len());
                got.extend_from_slice(&streaming.push(&x[at..end]));
                at = end;
            }
            got.extend_from_slice(&streaming.push(&x[at..]));
            got.extend_from_slice(&streaming.finish());
            assert_eq!(got.len(), batch.len(), "{from}->{to}");
            assert_eq!(got, batch, "{from}->{to}");
            // Snapshot/restore mid-stream keeps the same output.
            let mut first = Resampler::new(from, to);
            let mut head = first.push(&x[..x.len() / 3]);
            let mut resumed = Resampler::restore(from, to, first.snapshot());
            head.extend_from_slice(&resumed.push(&x[x.len() / 3..]));
            head.extend_from_slice(&resumed.finish());
            assert_eq!(head, batch, "restore {from}->{to}");
        }
    }
}
