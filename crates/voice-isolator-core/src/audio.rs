//! Audio input/output: own WAV reader/writer, MP3 decoding through
//! symphonia (pure Rust), channel downmix and Kaiser windowed-sinc
//! resampling. Everything the model sees is mono f32.

use crate::{err, Error, Result};
use std::path::Path;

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

/// Reads a WAV or MP3 file as mono f32 at its native sample rate.
pub fn read_audio(path: &Path) -> Result<Audio> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error(format!("cannot read {}: {e}", path.display())))?;
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return read_wav(&bytes);
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "wav" {
        return err(format!("{} is not a WAV file", path.display()));
    }
    read_mp3(path)
}

fn read_wav(bytes: &[u8]) -> Result<Audio> {
    let mut format: Option<(u16, u16, u32, u16)> = None; // tag, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let end = (start + size).min(bytes.len());
        match id {
            b"fmt " if end - start >= 16 => {
                let mut tag = u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap());
                let channels = u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
                let rate = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
                let bits = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
                if tag == 0xFFFE && end - start >= 40 {
                    // WAVE_FORMAT_EXTENSIBLE: real tag is the GUID head.
                    tag = u16::from_le_bytes(bytes[start + 24..start + 26].try_into().unwrap());
                }
                format = Some((tag, channels, rate, bits));
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        pos = start + size + (size & 1);
    }
    let (tag, channels, rate, bits) = format.ok_or_else(|| Error("WAV file has no fmt chunk".into()))?;
    let data = data.ok_or_else(|| Error("WAV file has no data chunk".into()))?;
    if channels == 0 || channels > 8 {
        return err(format!("unsupported WAV channel count {channels}"));
    }
    if rate == 0 {
        return err("WAV file has a zero sample rate");
    }
    let bytes_per = (bits as usize).div_ceil(8);
    if bytes_per == 0 {
        return err("WAV file has zero bits per sample");
    }
    let frame = bytes_per * channels as usize;
    let frames = data.len() / frame;
    let mut samples = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0.0f32;
        for ch in 0..channels as usize {
            let at = f * frame + ch * bytes_per;
            let raw = &data[at..at + bytes_per];
            let v = match (tag, bits) {
                (1, 8) => (raw[0] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes(raw.try_into().unwrap()) as f32 / 32768.0,
                (1, 24) => {
                    let v = (raw[0] as i32) | ((raw[1] as i32) << 8) | ((raw[2] as i32) << 16);
                    ((v << 8) >> 8) as f32 / 8388608.0
                }
                (1, 32) => i32::from_le_bytes(raw.try_into().unwrap()) as f32 / 2147483648.0,
                (3, 32) => f32::from_le_bytes(raw.try_into().unwrap()),
                (3, 64) => f64::from_le_bytes(raw.try_into().unwrap()) as f32,
                _ => return err(format!("unsupported WAV encoding: format {tag}, {bits} bits")),
            };
            sum += v;
        }
        samples.push(sum / channels as f32);
    }
    if samples.is_empty() {
        return err("WAV file contains no samples");
    }
    Ok(Audio { samples, sample_rate: rate, channels: channels as usize })
}

fn read_mp3(path: &Path) -> Result<Audio> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::codecs::CodecParameters;
    use symphonia::core::errors::Error as SymError;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::formats::probe::Hint;

    let file = std::fs::File::open(path)
        .map_err(|e| Error(format!("cannot open {}: {e}", path.display())))?;
    let mss = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| Error(format!("cannot decode {}: {e}", path.display())))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| Error(format!("{} has no audio track", path.display())))?;
    let track_id = track.id;
    let params = match &track.codec_params {
        Some(CodecParameters::Audio(p)) => p.clone(),
        _ => return err(format!("{} has no audio codec parameters", path.display())),
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|e| Error(format!("unsupported audio codec in {}: {e}", path.display())))?;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut packet_samples: Vec<f32> = Vec::new();
    let mut rate = params.sample_rate.unwrap_or(0);
    let mut channels = 0usize;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::ResetRequired) => {
                return err(format!("{} changed format mid-stream", path.display()));
            }
            Err(e) => return err(format!("cannot read {}: {e}", path.display())),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                rate = buf.spec().rate();
                channels = buf.spec().channels().count();
                // copy_to_vec_interleaved replaces the destination,
                // so decode into a scratch vec and append.
                buf.copy_to_vec_interleaved::<f32>(&mut packet_samples);
                interleaved.extend_from_slice(&packet_samples);
            }
            Err(SymError::DecodeError(_)) => continue, // skip a bad frame
            Err(e) => return err(format!("cannot decode {}: {e}", path.display())),
        }
    }
    if rate == 0 || channels == 0 || interleaved.is_empty() {
        return err(format!("{} decoded to no audio", path.display()));
    }
    let samples = interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    Ok(Audio { samples, sample_rate: rate, channels })
}

/// Writes mono float32 WAV. Float output keeps voice + background
/// exactly equal to the input and never clips an overshooting voice.
/// Written through a staging file so a failure leaves no partial file.
pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let data_len = (samples.len() * 4) as u64;
    if data_len > u32::MAX as u64 - 36 {
        return err("output is too large for a WAV file");
    }
    let mut out = Vec::with_capacity(44 + samples.len() * 4);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    let staging = path.with_extension("wav.partial");
    std::fs::write(&staging, &out)
        .map_err(|e| Error(format!("cannot write {}: {e}", staging.display())))?;
    std::fs::rename(&staging, path)
        .map_err(|e| Error(format!("cannot write {}: {e}", path.display())))?;
    Ok(())
}

/// Kaiser windowed-sinc resampling (beta 8.6, 64-tap kernel), the
/// same family upstream uses. Identity when the rates match.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((samples.len() as f64 * ratio).round() as usize).max(1);
    // Kernel half-width in input samples; wider when downsampling so
    // the cutoff tracks the lower Nyquist.
    let cutoff = ratio.min(1.0) * 0.92;
    let half = (32.0 / cutoff).ceil() as isize;
    // Phase table: 1024 fractional phases x (2*half+1) taps.
    let phases = 1024usize;
    let taps = (2 * half + 1) as usize;
    let beta = 8.6f64;
    let i0_beta = bessel_i0(beta);
    let mut table = vec![0.0f32; phases * taps];
    for p in 0..phases {
        let frac = p as f64 / phases as f64;
        let mut sum = 0.0f64;
        for t in 0..taps {
            let x = (t as isize - half) as f64 - frac; // distance in input samples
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
        // Normalize each phase to unit DC gain.
        if sum.abs() > 1e-12 {
            for t in 0..taps {
                table[p * taps + t] = (table[p * taps + t] as f64 / sum) as f32;
            }
        }
    }
    let mut out = vec![0.0f32; out_len];
    for (i, slot) in out.iter_mut().enumerate() {
        let pos = i as f64 / ratio;
        let center = pos.floor() as isize;
        let phase = (((pos - center as f64) * phases as f64) as usize).min(phases - 1);
        let row = &table[phase * taps..(phase + 1) * taps];
        let mut acc = 0.0f32;
        for t in 0..taps {
            let idx = center + (t as isize - half);
            if idx >= 0 && (idx as usize) < samples.len() {
                acc += row[t] * samples[idx as usize];
            }
        }
        *slot = acc;
    }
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

    #[test]
    fn wav_roundtrip() {
        let dir = std::env::temp_dir().join("vi-audio-test.wav");
        let x: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        write_wav(&dir, &x, 48000).unwrap();
        let back = read_audio(&dir).unwrap();
        assert_eq!(back.sample_rate, 48000);
        assert_eq!(back.channels, 1);
        assert_eq!(back.samples, x);
        let _ = std::fs::remove_file(&dir);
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
}
