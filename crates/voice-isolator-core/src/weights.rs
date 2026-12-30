//! Checkpoint loading and our own quantized model format.
//!
//! Two inputs are accepted:
//! - the official `denoiser.safetensors` (fp32 reference path), and
//! - a `.viq` file produced by `convert`: the same tensors needed for
//!   the foreground/both policies, with large matrices stored as
//!   block-quantized q4/q8 (blocks of 32 along the input dimension,
//!   one f32 scale per block, symmetric codes) and everything else
//!   (norms, biases, embeddings, Mamba rates) kept in f32.
//!
//! The vocals branch of the checkpoint is not carried into `.viq`:
//! this build implements the foreground and both policies only.

use crate::json::{self, Value};
use crate::{err, Error, Result};
use std::collections::HashMap;
use std::path::Path;

pub const QUANT_BLOCK: usize = 32;
const VIQ_MAGIC: &[u8; 4] = b"VIQ1";
/// Tensor prefixes the foreground/both policies need.
const KEEP_PREFIXES: [&str; 5] = ["encoders.", "band_embedding", "policy_embedding", "blocks.", "denoise_decoder."];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    Transformer,
    Mamba,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub width: usize,
    pub block_types: Vec<BlockKind>,
    pub num_heads: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub sample_rate: u32,
    pub band_plan: Vec<(usize, usize)>,
    pub correction_bound: f32,
    pub chunk_seconds: f64,
    pub overlap_seconds: f64,
    pub exclusive_time: bool,
    pub mamba_state: usize,
    pub mamba_conv: usize,
    pub mamba_expand: usize,
}

impl Config {
    pub fn from_json(v: &Value) -> Result<Config> {
        let get = |key: &str| v.get(key).ok_or_else(|| Error(format!("checkpoint config is missing '{key}'")));
        let width = get("width")?.as_usize().ok_or_else(|| Error("bad width in config".into()))?;
        let mut block_types = Vec::new();
        for b in get("block_types")?.as_arr().ok_or_else(|| Error("bad block_types in config".into()))? {
            block_types.push(match b.as_str() {
                Some("transformer") => BlockKind::Transformer,
                Some("mamba") => BlockKind::Mamba,
                other => return err(format!("unsupported block type {other:?}")),
            });
        }
        let mut band_plan = Vec::new();
        for pair in get("band_plan")?.as_arr().ok_or_else(|| Error("bad band_plan in config".into()))? {
            let pair = pair.as_arr().ok_or_else(|| Error("bad band_plan entry".into()))?;
            if pair.len() != 2 {
                return err("bad band_plan entry");
            }
            band_plan.push((
                pair[0].as_usize().ok_or_else(|| Error("bad band_plan width".into()))?,
                pair[1].as_usize().ok_or_else(|| Error("bad band_plan limit".into()))?,
            ));
        }
        if v.get("causal").and_then(|c| c.as_bool()) == Some(true) {
            return err("causal (streaming) checkpoints are not supported by this build");
        }
        if v.get("voice_policy_knob").and_then(|c| c.as_bool()) != Some(true) {
            return err("checkpoint has no voice policy knob; expected the v1.5 offline model");
        }
        let exclusive = v.get("exclusive_self_attention").and_then(|c| c.as_bool()).unwrap_or(false);
        let axes = v.get("exclusive_axes").and_then(|c| c.as_str()).unwrap_or("time");
        Ok(Config {
            width,
            block_types,
            num_heads: get("num_heads")?.as_usize().ok_or_else(|| Error("bad num_heads".into()))?,
            n_fft: get("n_fft")?.as_usize().ok_or_else(|| Error("bad n_fft".into()))?,
            hop_length: get("hop_length")?.as_usize().ok_or_else(|| Error("bad hop_length".into()))?,
            sample_rate: get("sample_rate")?.as_usize().ok_or_else(|| Error("bad sample_rate".into()))? as u32,
            band_plan,
            correction_bound: get("correction_bound")?.as_f64().unwrap_or(0.5) as f32,
            chunk_seconds: get("chunk_seconds")?.as_f64().ok_or_else(|| Error("bad chunk_seconds".into()))?,
            overlap_seconds: get("overlap_seconds")?.as_f64().ok_or_else(|| Error("bad overlap_seconds".into()))?,
            exclusive_time: exclusive && (axes == "time" || axes == "both"),
            mamba_state: get("mamba_state")?.as_usize().ok_or_else(|| Error("bad mamba_state".into()))?,
            mamba_conv: get("mamba_conv")?.as_usize().ok_or_else(|| Error("bad mamba_conv".into()))?,
            mamba_expand: get("mamba_expand")?.as_usize().ok_or_else(|| Error("bad mamba_expand".into()))?,
        })
    }

    /// Band bin ranges [start, end), covering every bin once.
    pub fn band_edges(&self) -> Vec<(usize, usize)> {
        let n_bins = self.n_fft / 2 + 1;
        let hz_per_bin = self.sample_rate as f64 / self.n_fft as f64;
        let mut edges = Vec::new();
        let mut start = 0usize;
        for &(width_hz, upto_hz) in &self.band_plan {
            let width = ((width_hz as f64 / hz_per_bin).round() as usize).max(1);
            let upto = ((upto_hz as f64 / hz_per_bin).round() as usize).min(n_bins);
            while start < upto {
                let end = (start + width).min(upto);
                edges.push((start, end));
                start = end;
            }
        }
        if start < n_bins {
            edges.push((start, n_bins));
        }
        edges
    }

    fn to_json(&self) -> String {
        let blocks: Vec<&str> = self
            .block_types
            .iter()
            .map(|b| match b {
                BlockKind::Transformer => "\"transformer\"",
                BlockKind::Mamba => "\"mamba\"",
            })
            .collect();
        let plan: Vec<String> = self.band_plan.iter().map(|(w, u)| format!("[{w},{u}]")).collect();
        format!(
            "{{\"width\":{},\"block_types\":[{}],\"num_heads\":{},\"n_fft\":{},\"hop_length\":{},\
             \"sample_rate\":{},\"band_plan\":[{}],\"correction_bound\":{},\"chunk_seconds\":{},\
             \"overlap_seconds\":{},\"exclusive_self_attention\":{},\"exclusive_axes\":\"time\",\
             \"mamba_state\":{},\"mamba_conv\":{},\"mamba_expand\":{},\"causal\":false,\
             \"voice_policy_knob\":true}}",
            self.width,
            blocks.join(","),
            self.num_heads,
            self.n_fft,
            self.hop_length,
            self.sample_rate,
            plan.join(","),
            self.correction_bound,
            self.chunk_seconds,
            self.overlap_seconds,
            self.exclusive_time,
            self.mamba_state,
            self.mamba_conv,
            self.mamba_expand,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

pub struct Checkpoint {
    pub config: Config,
    pub tensors: HashMap<String, Tensor>,
    /// "safetensors" or the .viq recipe name.
    pub format: String,
}

impl Checkpoint {
    pub fn take(&mut self, name: &str) -> Result<Tensor> {
        self.tensors
            .remove(name)
            .ok_or_else(|| Error(format!("checkpoint is missing tensor '{name}'")))
    }
}

fn keep(name: &str) -> bool {
    KEEP_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Loads a `.viq` or `.safetensors` checkpoint, dequantizing to f32.
pub fn load_checkpoint(path: &Path) -> Result<Checkpoint> {
    let bytes = std::fs::read(path).map_err(|e| Error(format!("cannot read model {}: {e}", path.display())))?;
    if bytes.len() >= 4 && &bytes[0..4] == VIQ_MAGIC {
        load_viq(&bytes)
    } else {
        load_safetensors(&bytes)
    }
}

fn load_safetensors(bytes: &[u8]) -> Result<Checkpoint> {
    if bytes.len() < 8 {
        return err("model file is too small to be safetensors");
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize.checked_add(header_len).filter(|e| *e <= bytes.len())
        .ok_or_else(|| Error("safetensors header length is out of range".into()))?;
    let header_text = std::str::from_utf8(&bytes[8..header_end])
        .map_err(|_| Error("safetensors header is not UTF-8".into()))?;
    let header = json::parse(header_text)?;
    let pairs = match &header {
        Value::Obj(pairs) => pairs,
        _ => return err("safetensors header is not an object"),
    };
    let metadata = header.get("__metadata__").ok_or_else(|| Error("safetensors has no metadata".into()))?;
    let config_text = metadata
        .get("config")
        .and_then(|c| c.as_str())
        .ok_or_else(|| Error("safetensors metadata has no embedded config".into()))?;
    let config = Config::from_json(&json::parse(config_text)?)?;
    let data_start = header_end;
    let mut tensors = HashMap::new();
    for (name, spec) in pairs {
        if name == "__metadata__" || !keep(name) {
            continue;
        }
        let dtype = spec.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
        if dtype != "F32" {
            return err(format!("tensor '{name}' has unsupported dtype '{dtype}' (expected F32)"));
        }
        let shape: Vec<usize> = spec
            .get("shape")
            .and_then(|s| s.as_arr())
            .ok_or_else(|| Error(format!("tensor '{name}' has no shape")))?
            .iter()
            .map(|d| d.as_usize().ok_or_else(|| Error(format!("tensor '{name}' has a bad shape"))))
            .collect::<Result<Vec<_>>>()?;
        let offsets = spec
            .get("data_offsets")
            .and_then(|o| o.as_arr())
            .ok_or_else(|| Error(format!("tensor '{name}' has no data_offsets")))?;
        if offsets.len() != 2 {
            return err(format!("tensor '{name}' has bad data_offsets"));
        }
        let (begin, end) = (
            offsets[0].as_usize().ok_or_else(|| Error("bad data offset".into()))?,
            offsets[1].as_usize().ok_or_else(|| Error("bad data offset".into()))?,
        );
        let numel: usize = shape.iter().product();
        if end - begin != numel * 4 || data_start + end > bytes.len() {
            return err(format!("tensor '{name}' data range does not match its shape"));
        }
        let raw = &bytes[data_start + begin..data_start + end];
        let data: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        tensors.insert(name.clone(), Tensor { shape, data });
    }
    if tensors.is_empty() {
        return err("safetensors contains none of the expected tensors");
    }
    Ok(Checkpoint { config, tensors, format: "safetensors-f32".into() })
}

// ---------------------------------------------------------------------
// Quantization: symmetric block codes along the input dimension.
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    Q8,
    Q4,
}

impl Dtype {
    fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::Q8 => "q8",
            Dtype::Q4 => "q4",
        }
    }
    fn from_name(name: &str) -> Result<Dtype> {
        match name {
            "f32" => Ok(Dtype::F32),
            "q8" => Ok(Dtype::Q8),
            "q4" => Ok(Dtype::Q4),
            other => err(format!("unknown tensor dtype '{other}' in model file")),
        }
    }
}

/// Encodes a [n, k] matrix. Layout: f32 scales [n * ceil(k/32)],
/// then codes row-major (q8: one i8 each; q4: two nibbles per byte,
/// low nibble first, code + 8).
pub fn quantize(data: &[f32], n: usize, k: usize, dtype: Dtype) -> Vec<u8> {
    debug_assert_eq!(data.len(), n * k);
    let blocks = k.div_ceil(QUANT_BLOCK);
    let max_code = match dtype {
        Dtype::Q4 => 7.0f32,
        Dtype::Q8 => 127.0,
        Dtype::F32 => unreachable!(),
    };
    let mut scales = vec![0.0f32; n * blocks];
    let mut codes = vec![0i8; n * k];
    for row in 0..n {
        for block in 0..blocks {
            let start = block * QUANT_BLOCK;
            let end = (start + QUANT_BLOCK).min(k);
            let max_abs = data[row * k + start..row * k + end]
                .iter()
                .fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / max_code } else { 1.0 };
            scales[row * blocks + block] = scale;
            for i in start..end {
                let q = (data[row * k + i] / scale).round().clamp(-max_code, max_code);
                codes[row * k + i] = q as i8;
            }
        }
    }
    let mut out = Vec::with_capacity(scales.len() * 4 + codes.len());
    for s in &scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    match dtype {
        Dtype::Q8 => out.extend(codes.iter().map(|c| *c as u8)),
        Dtype::Q4 => {
            for pair in codes.chunks(2) {
                let lo = (pair[0] + 8) as u8 & 0x0F;
                let hi = if pair.len() > 1 { ((pair[1] + 8) as u8 & 0x0F) << 4 } else { 0 };
                out.push(lo | hi);
            }
        }
        Dtype::F32 => unreachable!(),
    }
    out
}

/// Decodes a matrix written by `quantize` back to f32.
pub fn dequantize(bytes: &[u8], n: usize, k: usize, dtype: Dtype) -> Result<Vec<f32>> {
    let blocks = k.div_ceil(QUANT_BLOCK);
    let scale_bytes = n * blocks * 4;
    if bytes.len() < scale_bytes {
        return err("quantized tensor is truncated");
    }
    let scales: Vec<f32> = bytes[..scale_bytes]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let codes = &bytes[scale_bytes..];
    let code = |idx: usize| -> Result<i32> {
        match dtype {
            Dtype::Q8 => codes.get(idx).map(|b| *b as i8 as i32),
            Dtype::Q4 => codes.get(idx / 2).map(|b| {
                let nibble = if idx % 2 == 0 { b & 0x0F } else { b >> 4 };
                nibble as i32 - 8
            }),
            Dtype::F32 => None,
        }
        .ok_or_else(|| Error("quantized tensor is truncated".into()))
    };
    let mut out = vec![0.0f32; n * k];
    for row in 0..n {
        for i in 0..k {
            out[row * k + i] = code(row * k + i)? as f32 * scales[row * blocks + i / QUANT_BLOCK];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------
// .viq container and conversion recipes.
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recipe {
    /// Backbone q4, encoders and decoder heads q8, the rest f32.
    Mixed,
    /// Every matrix q4 (smallest).
    Q4,
    /// Every matrix q8.
    Q8,
    /// No quantization; only the vocals branch is dropped.
    F32,
}

impl Recipe {
    pub fn from_name(name: &str) -> Result<Recipe> {
        match name {
            "mixed" => Ok(Recipe::Mixed),
            "q4" => Ok(Recipe::Q4),
            "q8" => Ok(Recipe::Q8),
            "f32" => Ok(Recipe::F32),
            other => err(format!("unknown recipe '{other}' (expected mixed, q4, q8 or f32)")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Recipe::Mixed => "mixed",
            Recipe::Q4 => "q4",
            Recipe::Q8 => "q8",
            Recipe::F32 => "f32",
        }
    }

    fn dtype_for(self, name: &str, shape: &[usize]) -> Dtype {
        // Only 2-D matrices quantize; norms, biases, embeddings and
        // Mamba rates stay f32. The small Mamba projections that set
        // the scan rates (x_proj, dt_proj) and the decoder condition
        // stay f32 in every recipe: they are tiny and sensitive.
        if shape.len() != 2 || shape[1] < 8 {
            return Dtype::F32;
        }
        if name.contains(".x_proj.") || name.contains(".dt_proj.") || name.contains(".condition.") {
            return Dtype::F32;
        }
        match self {
            Recipe::F32 => Dtype::F32,
            Recipe::Q4 => Dtype::Q4,
            Recipe::Q8 => Dtype::Q8,
            Recipe::Mixed => {
                if name.starts_with("blocks.") {
                    Dtype::Q4
                } else {
                    Dtype::Q8
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConvertReport {
    pub recipe: String,
    pub tensors: usize,
    pub params: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub f32_tensors: usize,
    pub q8_tensors: usize,
    pub q4_tensors: usize,
}

/// Converts the official safetensors checkpoint into a `.viq` model.
pub fn convert_model(input: &Path, output: &Path, recipe: Recipe) -> Result<ConvertReport> {
    let input_bytes = std::fs::metadata(input).map(|m| m.len()).unwrap_or(0);
    let checkpoint = load_checkpoint(input)?;
    if checkpoint.format != "safetensors-f32" {
        return err("convert expects the official denoiser.safetensors as input");
    }
    let mut names: Vec<&String> = checkpoint.tensors.keys().collect();
    names.sort();
    let mut blobs: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::new();
    let (mut f32_count, mut q8_count, mut q4_count, mut params) = (0, 0, 0, 0usize);
    for name in &names {
        let tensor = &checkpoint.tensors[*name];
        params += tensor.numel();
        let dtype = recipe.dtype_for(name, &tensor.shape);
        let blob = match dtype {
            Dtype::F32 => {
                f32_count += 1;
                let mut b = Vec::with_capacity(tensor.data.len() * 4);
                for v in &tensor.data {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b
            }
            Dtype::Q8 => {
                q8_count += 1;
                quantize(&tensor.data, tensor.shape[0], tensor.shape[1], dtype)
            }
            Dtype::Q4 => {
                q4_count += 1;
                quantize(&tensor.data, tensor.shape[0], tensor.shape[1], dtype)
            }
        };
        blobs.push(((*name).clone(), tensor.shape.clone(), dtype, blob));
    }
    let mut header = format!(
        "{{\"format\":\"voice-isolator-q\",\"version\":1,\"recipe\":{},\"quant_block\":{},\"config\":{},\"tensors\":[",
        json::quote(recipe.name()),
        QUANT_BLOCK,
        checkpoint.config.to_json(),
    );
    let mut offset = 0usize;
    for (i, (name, shape, dtype, blob)) in blobs.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let shape_text: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "{{\"name\":{},\"shape\":[{}],\"dtype\":{},\"offset\":{},\"length\":{}}}",
            json::quote(name),
            shape_text.join(","),
            json::quote(dtype.name()),
            offset,
            blob.len(),
        ));
        offset += blob.len();
    }
    header.push_str("]}");
    let mut out = Vec::with_capacity(8 + header.len() + offset);
    out.extend_from_slice(VIQ_MAGIC);
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for (_, _, _, blob) in &blobs {
        out.extend_from_slice(blob);
    }
    let staging = output.with_extension("viq.partial");
    std::fs::write(&staging, &out).map_err(|e| Error(format!("cannot write {}: {e}", staging.display())))?;
    std::fs::rename(&staging, output).map_err(|e| Error(format!("cannot write {}: {e}", output.display())))?;
    Ok(ConvertReport {
        recipe: recipe.name().into(),
        tensors: blobs.len(),
        params,
        input_bytes,
        output_bytes: out.len() as u64,
        f32_tensors: f32_count,
        q8_tensors: q8_count,
        q4_tensors: q4_count,
    })
}

fn load_viq(bytes: &[u8]) -> Result<Checkpoint> {
    if bytes.len() < 8 {
        return err("model file is truncated");
    }
    let header_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let header_end = 8usize.checked_add(header_len).filter(|e| *e <= bytes.len())
        .ok_or_else(|| Error("model header length is out of range".into()))?;
    let header = json::parse(
        std::str::from_utf8(&bytes[8..header_end]).map_err(|_| Error("model header is not UTF-8".into()))?,
    )?;
    if header.get("format").and_then(|f| f.as_str()) != Some("voice-isolator-q") {
        return err("unrecognized model format");
    }
    let config = Config::from_json(header.get("config").ok_or_else(|| Error("model header has no config".into()))?)?;
    let recipe = header.get("recipe").and_then(|r| r.as_str()).unwrap_or("mixed").to_string();
    let data = &bytes[header_end..];
    let mut tensors = HashMap::new();
    for spec in header.get("tensors").and_then(|t| t.as_arr()).ok_or_else(|| Error("model header has no tensors".into()))? {
        let name = spec.get("name").and_then(|n| n.as_str()).ok_or_else(|| Error("tensor without a name".into()))?.to_string();
        let shape: Vec<usize> = spec
            .get("shape")
            .and_then(|s| s.as_arr())
            .ok_or_else(|| Error(format!("tensor '{name}' has no shape")))?
            .iter()
            .map(|d| d.as_usize().ok_or_else(|| Error(format!("tensor '{name}' has a bad shape"))))
            .collect::<Result<Vec<_>>>()?;
        let dtype = Dtype::from_name(spec.get("dtype").and_then(|d| d.as_str()).unwrap_or(""))?;
        let offset = spec.get("offset").and_then(|o| o.as_usize()).ok_or_else(|| Error("tensor without offset".into()))?;
        let length = spec.get("length").and_then(|o| o.as_usize()).ok_or_else(|| Error("tensor without length".into()))?;
        let blob = data
            .get(offset..offset + length)
            .ok_or_else(|| Error(format!("tensor '{name}' data is out of range")))?;
        let values = match dtype {
            Dtype::F32 => {
                if length % 4 != 0 {
                    return err(format!("tensor '{name}' has a bad f32 length"));
                }
                blob.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            }
            Dtype::Q8 | Dtype::Q4 => {
                if shape.len() != 2 {
                    return err(format!("quantized tensor '{name}' is not a matrix"));
                }
                dequantize(blob, shape[0], shape[1], dtype)?
            }
        };
        let numel: usize = shape.iter().product();
        if values.len() != numel {
            return err(format!("tensor '{name}' size does not match its shape"));
        }
        tensors.insert(name, Tensor { shape, data: values });
    }
    Ok(Checkpoint { config, tensors, format: format!("viq-{recipe}") })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_roundtrip() {
        let n = 7;
        let k = 100; // not a multiple of the block size
        let data: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        for (dtype, tol) in [(Dtype::Q8, 0.02), (Dtype::Q4, 0.35)] {
            let blob = quantize(&data, n, k, dtype);
            let back = dequantize(&blob, n, k, dtype).unwrap();
            let max_err = data.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < tol, "{dtype:?} max_err={max_err}");
        }
        // q4 really is about half a byte per weight plus scales.
        let blob = quantize(&data, n, k, Dtype::Q4);
        assert!(blob.len() < n * k / 2 + n * 4 * 4 + 8);
    }

    #[test]
    fn band_edges_cover_bins() {
        let config = Config {
            width: 512,
            block_types: vec![],
            num_heads: 8,
            n_fft: 2048,
            hop_length: 480,
            sample_rate: 48000,
            band_plan: vec![(100, 1000), (250, 4000), (500, 8000), (1000, 16000), (2000, 24000)],
            correction_bound: 0.5,
            chunk_seconds: 8.0,
            overlap_seconds: 2.0,
            exclusive_time: true,
            mamba_state: 16,
            mamba_conv: 4,
            mamba_expand: 2,
        };
        let edges = config.band_edges();
        assert_eq!(edges.len(), 46);
        assert_eq!(edges[0], (0, 4));
        assert_eq!(edges[45].1, 1025);
        for pair in edges.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
        }
    }
}
