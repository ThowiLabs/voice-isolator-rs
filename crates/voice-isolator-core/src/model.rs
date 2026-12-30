//! The v1.5 network forward for the foreground and both policies:
//! band-split STFT tokens, dual-path transformer/Mamba blocks, and
//! per-band decoder heads predicting a bounded complex mask plus a
//! bounded residual. Voice = input + iSTFT(correction);
//! background = input - voice. Long clips render in overlapping
//! windows with the upstream linear crossfade.

use crate::audio::{resample, Audio};
use crate::fft;
use crate::kernels::{self, Activation, PackedWeight};
use crate::weights::{load_checkpoint, BlockKind, Checkpoint, Config};
use crate::{err, Result};
use std::path::Path;


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Foreground,
    Both,
}

impl Policy {
    pub fn from_name(name: &str) -> Result<Policy> {
        match name {
            "foreground" => Ok(Policy::Foreground),
            "both" => Ok(Policy::Both),
            other => err(format!("unknown policy '{other}' (expected foreground or both)")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Policy::Foreground => "foreground",
            Policy::Both => "both",
        }
    }
    pub(crate) fn index(self) -> usize {
        match self {
            Policy::Foreground => 0,
            Policy::Both => 1,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct IsolateOptions {
    pub policy: Policy,
    pub background: bool,
    /// Window overlap in seconds; None uses the model config.
    /// Smaller overlap renders fewer redundant windows.
    pub overlap_seconds: Option<f64>,
}

impl Default for IsolateOptions {
    fn default() -> Self {
        IsolateOptions { policy: Policy::Foreground, background: true, overlap_seconds: None }
    }
}

#[derive(Debug, Clone)]
pub struct Stems {
    pub voice: Vec<f32>,
    pub background: Option<Vec<f32>>,
    pub sample_rate: u32,
}

pub(crate) struct Linear {
    pub(crate) pw: PackedWeight,
    pub(crate) bias: Option<Vec<f32>>,
}

impl Linear {
    fn load(ckpt: &mut Checkpoint, weight: &str, bias: Option<&str>) -> Result<Linear> {
        let w = ckpt.take(weight)?;
        if w.shape.len() != 2 {
            return err(format!("tensor '{weight}' is not a matrix"));
        }
        let (n, k) = (w.shape[0], w.shape[1]);
        let bias = match bias {
            Some(name) => {
                let b = ckpt.take(name)?;
                if b.data.len() != n {
                    return err(format!("tensor '{name}' has the wrong length"));
                }
                Some(b.data)
            }
            None => None,
        };
        Ok(Linear { pw: kernels::pack_weight(&w.data, n, k), bias })
    }

    fn forward(&self, x: &[f32], rows: usize, act: Activation, out: &mut [f32]) {
        kernels::linear(x, rows, &self.pw, self.bias.as_deref(), act, out);
    }

    fn forward_residual(&self, x: &[f32], rows: usize, residual: &[f32], out: &mut [f32]) {
        kernels::linear_residual(x, rows, &self.pw, self.bias.as_deref(), Activation::None, residual, out);
    }
}

pub(crate) struct Norm {
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

impl Norm {
    fn load(ckpt: &mut Checkpoint, prefix: &str) -> Result<Norm> {
        let weight = ckpt.take(&format!("{prefix}.weight"))?.data;
        let bias = ckpt.take(&format!("{prefix}.bias"))?.data;
        if weight.len() != bias.len() {
            return err(format!("norm '{prefix}' weight/bias length mismatch"));
        }
        Ok(Norm { weight, bias })
    }
    fn forward(&self, x: &[f32], width: usize, out: &mut [f32]) {
        kernels::layernorm(x, width, &self.weight, &self.bias, out);
    }
    fn forward_add(&self, x: &[f32], width: usize, residual: &[f32], out: &mut [f32]) {
        kernels::layernorm_add(x, width, &self.weight, &self.bias, residual, out);
    }
}

/// One pre-norm transformer layer (time or band axis; same shapes).
pub(crate) struct AttnBlock {
    pub(crate) norm1: Norm,
    pub(crate) qkv: Linear,
    pub(crate) proj: Linear,
    pub(crate) norm2: Norm,
    pub(crate) ffn_up: Linear,
    pub(crate) ffn_down: Linear,
}

impl AttnBlock {
    fn load_time(ckpt: &mut Checkpoint, prefix: &str) -> Result<AttnBlock> {
        Ok(AttnBlock {
            norm1: Norm::load(ckpt, &format!("{prefix}.norm1"))?,
            qkv: Linear::load(ckpt, &format!("{prefix}.attn.qkv.weight"), Some(&format!("{prefix}.attn.qkv.bias")))?,
            proj: Linear::load(ckpt, &format!("{prefix}.attn.proj.weight"), Some(&format!("{prefix}.attn.proj.bias")))?,
            norm2: Norm::load(ckpt, &format!("{prefix}.norm2"))?,
            ffn_up: Linear::load(ckpt, &format!("{prefix}.ffn.0.weight"), Some(&format!("{prefix}.ffn.0.bias")))?,
            ffn_down: Linear::load(ckpt, &format!("{prefix}.ffn.3.weight"), Some(&format!("{prefix}.ffn.3.bias")))?,
        })
    }
    fn load_band(ckpt: &mut Checkpoint, prefix: &str) -> Result<AttnBlock> {
        Ok(AttnBlock {
            norm1: Norm::load(ckpt, &format!("{prefix}.norm1"))?,
            qkv: Linear::load(
                ckpt,
                &format!("{prefix}.self_attn.in_proj_weight"),
                Some(&format!("{prefix}.self_attn.in_proj_bias")),
            )?,
            proj: Linear::load(
                ckpt,
                &format!("{prefix}.self_attn.out_proj.weight"),
                Some(&format!("{prefix}.self_attn.out_proj.bias")),
            )?,
            norm2: Norm::load(ckpt, &format!("{prefix}.norm2"))?,
            ffn_up: Linear::load(ckpt, &format!("{prefix}.linear1.weight"), Some(&format!("{prefix}.linear1.bias")))?,
            ffn_down: Linear::load(ckpt, &format!("{prefix}.linear2.weight"), Some(&format!("{prefix}.linear2.bias")))?,
        })
    }
}

pub(crate) struct MambaLayer {
    pub(crate) in_proj: Linear,
    pub(crate) conv_w_t: Vec<f32>, // [conv, inner] tap-major
    pub(crate) conv_bias: Vec<f32>,
    pub(crate) x_proj: Linear,
    pub(crate) dt_proj: Linear,
    pub(crate) a_t: Vec<f32>, // [state, inner], already -exp(A_log)
    pub(crate) d: Vec<f32>,
    pub(crate) out_proj: Linear,
}

impl MambaLayer {
    fn load(ckpt: &mut Checkpoint, prefix: &str, config: &Config) -> Result<MambaLayer> {
        let inner = config.width * config.mamba_expand;
        let state = config.mamba_state;
        let conv = ckpt.take(&format!("{prefix}.conv1d.weight"))?;
        if conv.shape != [inner, 1, config.mamba_conv] {
            return err(format!("tensor '{prefix}.conv1d.weight' has an unexpected shape"));
        }
        let mut conv_w_t = vec![0.0f32; config.mamba_conv * inner];
        for ch in 0..inner {
            for tap in 0..config.mamba_conv {
                conv_w_t[tap * inner + ch] = conv.data[ch * config.mamba_conv + tap];
            }
        }
        let a_log = ckpt.take(&format!("{prefix}.A_log"))?;
        if a_log.shape != [inner, state] {
            return err(format!("tensor '{prefix}.A_log' has an unexpected shape"));
        }
        let mut a_t = vec![0.0f32; state * inner];
        for ch in 0..inner {
            for n in 0..state {
                a_t[n * inner + ch] = -a_log.data[ch * state + n].exp();
            }
        }
        Ok(MambaLayer {
            in_proj: Linear::load(ckpt, &format!("{prefix}.in_proj.weight"), None)?,
            conv_w_t,
            conv_bias: ckpt.take(&format!("{prefix}.conv1d.bias"))?.data,
            x_proj: Linear::load(ckpt, &format!("{prefix}.x_proj.weight"), None)?,
            dt_proj: Linear::load(ckpt, &format!("{prefix}.dt_proj.weight"), Some(&format!("{prefix}.dt_proj.bias")))?,
            a_t,
            d: ckpt.take(&format!("{prefix}.D"))?.data,
            out_proj: Linear::load(ckpt, &format!("{prefix}.out_proj.weight"), None)?,
        })
    }
}

pub(crate) struct BidirMamba {
    pub(crate) forward: MambaLayer,
    pub(crate) backward: MambaLayer,
    pub(crate) output_proj: Linear,
    pub(crate) norm: Norm,
}

impl BidirMamba {
    fn load(ckpt: &mut Checkpoint, prefix: &str, config: &Config) -> Result<BidirMamba> {
        Ok(BidirMamba {
            forward: MambaLayer::load(ckpt, &format!("{prefix}.forward_blocks"), config)?,
            backward: MambaLayer::load(ckpt, &format!("{prefix}.backward_blocks"), config)?,
            output_proj: Linear::load(
                ckpt,
                &format!("{prefix}.output_proj.weight"),
                Some(&format!("{prefix}.output_proj.bias")),
            )?,
            norm: Norm::load(ckpt, &format!("{prefix}.norm"))?,
        })
    }
}

pub(crate) enum Block {
    Transformer { time: AttnBlock, band: AttnBlock },
    Mamba { time: BidirMamba, freq: BidirMamba },
}

pub(crate) struct Head {
    pub(crate) norm: Norm,
    pub(crate) hidden: Linear,
    pub(crate) out: Linear,
}

pub struct Model {
    pub(crate) config: Config,
    pub(crate) edges: Vec<(usize, usize)>,
    pub(crate) encoders: Vec<(Norm, Linear)>,
    /// Encoder bias + band embedding + policy row, per policy per band.
    pub(crate) encoder_bias: [Vec<Vec<f32>>; 2],
    pub(crate) blocks: Vec<Block>,
    pub(crate) heads: Vec<Head>,
    pub(crate) decoder_scale: Vec<f32>, // 1 + scale
    pub(crate) decoder_shift: Vec<f32>,
    pub(crate) window: Vec<f32>,
    pub(crate) format: String,
}

impl Model {
    pub fn load(path: &Path) -> Result<Model> {
        let mut ckpt = load_checkpoint(path)?;
        let config = ckpt.config.clone();
        let edges = config.band_edges();
        let width = config.width;

        let band_embedding = ckpt.take("band_embedding")?;
        let policy_embedding = ckpt.take("policy_embedding.weight")?;
        if band_embedding.shape != [edges.len(), width] || policy_embedding.shape != [2, width] {
            return err("embedding tensors have unexpected shapes");
        }
        let mut encoders = Vec::new();
        let mut encoder_bias: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
        for (band, &(start, end)) in edges.iter().enumerate() {
            let norm = Norm::load(&mut ckpt, &format!("encoders.{band}.0"))?;
            if norm.weight.len() != 2 * (end - start) {
                return err(format!("encoder {band} norm has the wrong width"));
            }
            let linear = Linear::load(&mut ckpt, &format!("encoders.{band}.1.weight"), Some(&format!("encoders.{band}.1.bias")))?;
            let base_bias = linear.bias.clone().unwrap_or_else(|| vec![0.0; width]);
            for policy in 0..2 {
                let bias: Vec<f32> = (0..width)
                    .map(|i| base_bias[i] + band_embedding.data[band * width + i] + policy_embedding.data[policy * width + i])
                    .collect();
                encoder_bias[policy].push(bias);
            }
            encoders.push((norm, Linear { pw: linear.pw, bias: None }));
        }

        let mut blocks = Vec::new();
        for (index, kind) in config.block_types.iter().enumerate() {
            let prefix = format!("blocks.{index}");
            blocks.push(match kind {
                BlockKind::Transformer => Block::Transformer {
                    time: AttnBlock::load_time(&mut ckpt, &format!("{prefix}.time_transformer"))?,
                    band: AttnBlock::load_band(&mut ckpt, &format!("{prefix}.band_transformer"))?,
                },
                BlockKind::Mamba => Block::Mamba {
                    time: BidirMamba::load(&mut ckpt, &format!("{prefix}.time_mamba"), &config)?,
                    freq: BidirMamba::load(&mut ckpt, &format!("{prefix}.freq_mamba"), &config)?,
                },
            });
        }

        // Decoder condition: controls are [1, 0], so scale/shift are
        // the first column of the condition weight plus its bias.
        let condition_w = ckpt.take("denoise_decoder.condition.weight")?;
        let condition_b = ckpt.take("denoise_decoder.condition.bias")?;
        if condition_w.shape != [2 * width, 2] || condition_b.data.len() != 2 * width {
            return err("decoder condition tensors have unexpected shapes");
        }
        let cond: Vec<f32> = (0..2 * width).map(|i| condition_w.data[i * 2] + condition_b.data[i]).collect();
        let decoder_scale: Vec<f32> = cond[..width].iter().map(|s| 1.0 + s).collect();
        let decoder_shift: Vec<f32> = cond[width..].to_vec();

        let mut heads = Vec::new();
        for band in 0..edges.len() {
            heads.push(Head {
                norm: Norm::load(&mut ckpt, &format!("denoise_decoder.heads.{band}.0"))?,
                hidden: Linear::load(
                    &mut ckpt,
                    &format!("denoise_decoder.heads.{band}.1.weight"),
                    Some(&format!("denoise_decoder.heads.{band}.1.bias")),
                )?,
                out: Linear::load(
                    &mut ckpt,
                    &format!("denoise_decoder.heads.{band}.3.weight"),
                    Some(&format!("denoise_decoder.heads.{band}.3.bias")),
                )?,
            });
        }

        Ok(Model {
            window: fft::hann_window(config.n_fft),
            format: ckpt.format.clone(),
            config,
            edges,
            encoders,
            encoder_bias,
            blocks,
            heads,
            decoder_scale,
            decoder_shift,
        })
    }

    pub fn format(&self) -> &str {
        &self.format
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }
}

/// Reusable activation buffers for one window, sized by token count.
/// Fields are named by their width multiple: a = 4*width per token,
/// b/c/d = 2*width, e/f/g = width. Every buffer is fully written
/// before it is read within a window.
pub struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    d: Vec<f32>,
    e: Vec<f32>,
    f: Vec<f32>,
    g: Vec<f32>,
    h: Vec<f32>,
    small: Vec<f32>,
}

impl Scratch {
    fn new(tokens: usize, width: usize) -> Scratch {
        let make = |mult: usize| vec![0.0f32; tokens * width * mult];
        Scratch {
            a: make(4),
            b: make(2),
            d: make(2),
            e: make(1),
            f: make(1),
            g: make(1),
            h: make(1),
            small: vec![0.0f32; tokens * 128],
        }
    }
}

/// Copies columns [offset, offset+cols) of each row of x[rows, stride]
/// into out[rows, cols], parallel.
fn copy_columns(x: &[f32], rows: usize, stride: usize, offset: usize, cols: usize, out: &mut [f32]) {
    let xptr = x.as_ptr() as usize;
    kernels::parallel_rows(out, cols, |chunk, first| {
        let count = chunk.len() / cols;
        for r in 0..count {
            // SAFETY: row ranges partition both buffers.
            let src = unsafe {
                std::slice::from_raw_parts((xptr as *const f32).add((first + r) * stride + offset), cols)
            };
            chunk[r * cols..(r + 1) * cols].copy_from_slice(src);
        }
    });
    let _ = rows;
}

/// Transposes x[a, b, width] into out[b, a, width], parallel.
fn transpose_ab(x: &[f32], a: usize, b: usize, width: usize, out: &mut [f32]) {
        transpose_ab_inner(x, a, b, width, out);
}
fn transpose_ab_inner(x: &[f32], a: usize, b: usize, width: usize, out: &mut [f32]) {
    let xptr = x.as_ptr() as usize;
    kernels::parallel_rows(out, a * width, |chunk, first_b| {
        let count = chunk.len() / (a * width);
        for i in 0..count {
            let bb = first_b + i;
            for aa in 0..a {
                // SAFETY: (aa, bb) pairs partition both buffers.
                let src = unsafe {
                    std::slice::from_raw_parts((xptr as *const f32).add((aa * b + bb) * width), width)
                };
                chunk[(i * a + aa) * width..(i * a + aa + 1) * width].copy_from_slice(src);
            }
        }
    });
}

/// Rotary position embedding on the Q and K thirds of
/// qkv[batch, seq, 3*width], in place.
fn apply_rope(qkv: &mut [f32], batch: usize, seq: usize, heads: usize, head_dim: usize) {
    let width = heads * head_dim;
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; seq * half];
    let mut sin = vec![0.0f32; seq * half];
    for t in 0..seq {
        for i in 0..half {
            let inv = 10000f64.powf(-(i as f64) / half as f64);
            let angle = t as f64 * inv;
            cos[t * half + i] = angle.cos() as f32;
            sin[t * half + i] = angle.sin() as f32;
        }
    }
    let _ = batch;
    kernels::parallel_rows(qkv, 3 * width, |chunk, first| {
        let count = chunk.len() / (3 * width);
        for r in 0..count {
            let frame = (first + r) % seq;
            let row = &mut chunk[r * 3 * width..(r + 1) * 3 * width];
            #[cfg(target_arch = "x86_64")]
            if kernels::has_avx2() {
                // SAFETY: checked AVX2+FMA above.
                unsafe {
                    kernels::avx2::rope_row(
                        row,
                        width,
                        heads,
                        head_dim,
                        &cos[frame * half..(frame + 1) * half],
                        &sin[frame * half..(frame + 1) * half],
                    )
                };
                continue;
            }
            for third in 0..2 {
                let base = third * width;
                for h in 0..heads {
                    let hb = base + h * head_dim;
                    for i in 0..half {
                        let x1 = row[hb + i];
                        let x2 = row[hb + i + half];
                        let (c, s) = (cos[frame * half + i], sin[frame * half + i]);
                        row[hb + i] = x1 * c - x2 * s;
                        row[hb + i + half] = x1 * s + x2 * c;
                    }
                }
            }
        }
    });
}

/// Self-attention over qkv[batch, seq, 3*width] into out[batch, seq,
/// width]. With `exclusive`, each token's own value component is
/// removed from its output (exclusive self-attention, time axis).
fn attention(
    qkv: &[f32],
    batch: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
    exclusive: bool,
    out: &mut [f32],
) {
    let width = heads * head_dim;
    let tasks = batch * heads;
    let qptr = qkv.as_ptr() as usize;
    let optr = out.as_mut_ptr() as usize;
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Split tasks into per-thread ranges; each thread keeps its own
    // scores buffer. Long sequences go through the packed GEMM,
    // short ones (bands) through direct dot/axpy loops.
    let workers = kernels::threads().min(tasks).max(1);
    let per = tasks.div_ceil(workers);
    std::thread::scope(|scope| {
        for w in 0..workers {
            let start = w * per;
            if start >= tasks {
                break;
            }
            let end = (start + per).min(tasks);
            scope.spawn(move || {
                let mut scores = vec![0.0f32; seq * seq];
                // Contiguous per-head Q/K/V: the strided qkv layout
                // makes every GEMM operand cache-hostile.
                let mut qbuf = vec![0.0f32; seq * head_dim];
                let mut kbuf = vec![0.0f32; seq * head_dim];
                let mut vbuf = vec![0.0f32; seq * head_dim];
                for task in start..end {
                    let (bb, h) = (task / heads, task % heads);
                    // SAFETY: tasks partition the output heads; qkv is
                    // read-only. Slices below stay inside both.
                    unsafe {
                        let qkv = std::slice::from_raw_parts(qptr as *const f32, batch * seq * 3 * width);
                        let out = std::slice::from_raw_parts_mut(optr as *mut f32, batch * seq * width);
                        let base = bb * seq * 3 * width + h * head_dim;
                        if seq > 64 {
                            for t in 0..seq {
                                let src = base + t * 3 * width;
                                qbuf[t * head_dim..(t + 1) * head_dim]
                                    .copy_from_slice(&qkv[src..src + head_dim]);
                                kbuf[t * head_dim..(t + 1) * head_dim]
                                    .copy_from_slice(&qkv[src + width..src + width + head_dim]);
                                vbuf[t * head_dim..(t + 1) * head_dim]
                                    .copy_from_slice(&qkv[src + 2 * width..src + 2 * width + head_dim]);
                            }
                                                        kernels::gemm_strided(
                                &qbuf,
                                head_dim as isize,
                                1,
                                &kbuf,
                                1,
                                head_dim as isize,
                                seq,
                                head_dim,
                                seq,
                                scale,
                                &mut scores,
                                seq,
                            );
                                                        for row in scores.chunks_exact_mut(seq) {
                                kernels::softmax_row(row);
                            }
                                                        kernels::gemm_strided(
                                &scores,
                                seq as isize,
                                1,
                                &vbuf,
                                head_dim as isize,
                                1,
                                seq,
                                seq,
                                head_dim,
                                1.0,
                                &mut out[bb * seq * width + h * head_dim..],
                                width,
                            );
                        } else {
                            for i in 0..seq {
                                let q = &qkv[base + i * 3 * width..base + i * 3 * width + head_dim];
                                for j in 0..seq {
                                    let k = &qkv[base + width + j * 3 * width
                                        ..base + width + j * 3 * width + head_dim];
                                    scores[i * seq + j] = kernels::dot(q, k) * scale;
                                }
                            }
                            for row in scores.chunks_exact_mut(seq) {
                                kernels::softmax_row(row);
                            }
                            for i in 0..seq {
                                let dst = &mut out[(bb * seq + i) * width + h * head_dim
                                    ..(bb * seq + i) * width + (h + 1) * head_dim];
                                dst.fill(0.0);
                                for j in 0..seq {
                                    let p = scores[i * seq + j];
                                    let v = &qkv[base + 2 * width + j * 3 * width
                                        ..base + 2 * width + j * 3 * width + head_dim];
                                    kernels::axpy(dst, p, v);
                                }
                            }
                        }
                                                if exclusive {
                            for t in 0..seq {
                                let v = &qkv[base + 2 * width + t * 3 * width
                                    ..base + 2 * width + t * 3 * width + head_dim];
                                let o = &mut out[(bb * seq + t) * width + h * head_dim
                                    ..(bb * seq + t) * width + (h + 1) * head_dim];
                                let dot: f32 = kernels::dot(o, v);
                                let norm: f32 = kernels::dot(v, v);
                                let coef = dot / norm.max(1e-6);
                                kernels::axpy(o, -coef, v);
                            }
                        }
                    }
                }
            });
        }
    });
}

impl Model {
    /// One transformer layer over x[batch, seq, width], in place.
    fn attn_block(&self, block: &AttnBlock, x: &mut [f32], batch: usize, seq: usize, rope: bool, scratch: &mut Scratch) {
        let width = self.config.width;
        let tokens = batch * seq;
        block.norm1.forward(x, width, &mut scratch.e[..tokens * width]);
        block.qkv.forward(&scratch.e[..tokens * width], tokens, Activation::None, &mut scratch.a[..tokens * 3 * width]);
        if rope {
            apply_rope(&mut scratch.a[..tokens * 3 * width], batch, seq, self.config.num_heads, width / self.config.num_heads);
        }
        attention(
            &scratch.a[..tokens * 3 * width],
            batch,
            seq,
            self.config.num_heads,
            width / self.config.num_heads,
            rope && self.config.exclusive_time,
            &mut scratch.f[..tokens * width],
        );
        // x = x + proj(attn); keep the sum in scratch.e.
        block.proj.forward_residual(&scratch.f[..tokens * width], tokens, x, &mut scratch.e[..tokens * width]);
        block.norm2.forward(&scratch.e[..tokens * width], width, &mut scratch.f[..tokens * width]);
        block.ffn_up.forward(&scratch.f[..tokens * width], tokens, Activation::Gelu, &mut scratch.a[..tokens * 4 * width]);
        block.ffn_down.forward_residual(&scratch.a[..tokens * 4 * width], tokens, &scratch.e[..tokens * width], x);
    }

    /// One Mamba direction over x[rows, seq, width] into out.
    /// With `reverse` the sequence runs backwards (the backward scan).
    fn mamba_layer(&self, layer: &MambaLayer, x: &[f32], rows: usize, seq: usize, reverse: bool, scratch: &mut Scratch, out: &mut [f32]) {
        let width = self.config.width;
        let inner = width * self.config.mamba_expand;
        let state = self.config.mamba_state;
        let dt_rank = width.div_ceil(16);
        let tokens = rows * seq;
        // Backwards runs index the sequence in reverse inside the
        // conv and scan; row-wise projections do not care about
        // token order, so no flipped copies are materialized.
        let input: &[f32] = x;
        // xz stays packed in scratch.a: x is the first inner columns
        // of each row, z the second half. Conv, x_proj and the scan
        // read it with a 2*inner stride instead of copying halves out.
        layer.in_proj.forward(input, tokens, Activation::None, &mut scratch.a[..tokens * 2 * inner]);
        kernels::conv_silu(&mut scratch.a[..tokens * 2 * inner], rows, seq, inner, 2 * inner, reverse, &layer.conv_w_t, &layer.conv_bias);
        let xbc_width = dt_rank + 2 * state;
                kernels::gemm_packed(
            &scratch.a[..tokens * 2 * inner],
            (2 * inner) as isize,
            1,
            tokens,
            &layer.x_proj.pw,
            1.0,
            None,
            Activation::None,
            &mut scratch.small[..tokens * xbc_width],
            xbc_width,
            true,
            None,
        );
        // delta = softplus(dt @ dt_proj^T + bias), dt is the first
        // dt_rank columns of xbc.
        kernels::gemm_packed(
            &scratch.small[..tokens * xbc_width],
            xbc_width as isize,
            1,
            tokens,
            &layer.dt_proj.pw,
            1.0,
            layer.dt_proj.bias.as_deref(),
            Activation::Softplus,
            &mut scratch.d[..tokens * inner],
            inner,
            true,
            None,
        );
        // b and c into the tail of small (after xbc).
        let bc_at = tokens * xbc_width;
        let (xbc, bc) = scratch.small.split_at_mut(bc_at);
        copy_columns(&xbc[..tokens * xbc_width], tokens, xbc_width, dt_rank, state, &mut bc[..tokens * state]);
        copy_columns(
            &xbc[..tokens * xbc_width],
            tokens,
            xbc_width,
            dt_rank + state,
            state,
            &mut bc[tokens * state..2 * tokens * state],
        );
        // Scan into scratch.b, reading x/z strided from scratch.a.
                kernels::selective_scan(
            &scratch.a[..tokens * 2 * inner],
            &scratch.d[..tokens * inner],
            &scratch.small[bc_at..bc_at + tokens * state],
            &scratch.small[bc_at + tokens * state..bc_at + 2 * tokens * state],
            &scratch.a[inner..tokens * 2 * inner],
            &layer.a_t,
            &layer.d,
            rows,
            seq,
            inner,
            state,
            2 * inner,
            reverse,
            &mut scratch.b[..tokens * inner],
        );
        layer.out_proj.forward(&scratch.b[..tokens * inner], tokens, Activation::None, out);
    }

}

impl Model {
    /// Bidirectional Mamba over x[rows, seq, width] into out:
    /// norm(output_proj(cat(forward + x, backward + x))).
    /// `out` must not alias scratch fields a-f/small; callers pass a
    /// dedicated buffer. x may live in scratch.g (transpose buffer),
    /// which this function never touches.
    fn bidir_mamba(&self, block: &BidirMamba, x: &[f32], rows: usize, seq: usize, scratch: &mut Scratch, out: &mut [f32]) {
        let width = self.config.width;
        let tokens = rows * seq;
        // Forward result held in scratch.h. The raw pointer split is
        // sound because mamba_layer never touches scratch.h.
        let hold = scratch.h.as_mut_ptr();
        // SAFETY: see above; hold covers tokens*width.
        let hold_slice = unsafe { std::slice::from_raw_parts_mut(hold, tokens * width) };
        self.mamba_layer(&block.forward, x, rows, seq, false, scratch, hold_slice);
        // Backward result into scratch.e (mamba_layer's own reverse
        // temp is also e, but it flips into `out` last, so passing e
        // as out would alias: use scratch.f instead, dead by then).
        let back = scratch.f.as_mut_ptr();
        // SAFETY: mamba_layer uses f only as its flipped input, which
        // is dead once the scan starts; the flip back into out is its
        // last step and reads e, not f.
        let back_slice = unsafe { std::slice::from_raw_parts_mut(back, tokens * width) };
        self.mamba_layer(&block.backward, x, rows, seq, true, scratch, back_slice);
                // cat(forward + x, backward + x) into scratch.b.
        let xptr = x.as_ptr() as usize;
        let hptr = scratch.h.as_ptr() as usize;
        let fptr = scratch.f.as_ptr() as usize;
        kernels::parallel_rows(&mut scratch.b[..tokens * 2 * width], 2 * width, |chunk, first| {
            let count = chunk.len() / (2 * width);
            for r in 0..count {
                let row = first + r;
                // SAFETY: rows partition chunk; sources are read-only.
                unsafe {
                    let xv = std::slice::from_raw_parts((xptr as *const f32).add(row * width), width);
                    let hv = std::slice::from_raw_parts((hptr as *const f32).add(row * width), width);
                    let fv = std::slice::from_raw_parts((fptr as *const f32).add(row * width), width);
                    let dst = &mut chunk[r * 2 * width..(r + 1) * 2 * width];
                    for i in 0..width {
                        dst[i] = hv[i] + xv[i];
                        dst[width + i] = fv[i] + xv[i];
                    }
                }
            }
        });
        block.output_proj.forward(&scratch.b[..tokens * 2 * width], tokens, Activation::None, &mut scratch.e[..tokens * width]);
        // Residual add fused into the norm; out may alias x because
        // x is fully read before this point and the add is row-wise.
        block.norm.forward_add(&scratch.e[..tokens * width], width, x, out);
    }

    /// One dual-path block over features[bands, frames, width].
    fn run_block(&self, block: &Block, features: &mut [f32], bands: usize, frames: usize, scratch: &mut Scratch) {
        let width = self.config.width;
        let tokens = bands * frames;
        match block {
            Block::Transformer { time, band } => {
                self.attn_block(time, features, bands, frames, true, scratch);
                transpose_ab(features, bands, frames, width, &mut scratch.g[..tokens * width]);
                // SAFETY: attn_block never touches scratch.g.
                let transposed = unsafe { std::slice::from_raw_parts_mut(scratch.g.as_mut_ptr(), tokens * width) };
                self.attn_block(band, transposed, frames, bands, false, scratch);
                transpose_ab(&scratch.g[..tokens * width], frames, bands, width, features);
            }
            Block::Mamba { time, freq } => {
                // bidir_mamba adds its input back in the final norm,
                // so it can write over its input buffer: the input
                // is fully read before that point.
                // SAFETY: see above; out aliases features row-wise.
                let out = unsafe { std::slice::from_raw_parts_mut(features.as_mut_ptr(), tokens * width) };
                self.bidir_mamba(time, features, bands, frames, scratch, out);
                transpose_ab(features, bands, frames, width, &mut scratch.g[..tokens * width]);
                // SAFETY: bidir_mamba never touches scratch.g; out
                // aliases it row-wise as above.
                let transposed = unsafe { std::slice::from_raw_parts(scratch.g.as_ptr(), tokens * width) };
                let out = unsafe { std::slice::from_raw_parts_mut(scratch.g.as_mut_ptr(), tokens * width) };
                self.bidir_mamba(freq, transposed, frames, bands, scratch, out);
                transpose_ab(&scratch.g[..tokens * width], frames, bands, width, features);
            }
        }
    }
}

impl Model {
    /// Voice for one window of model-rate audio (any length up to the
    /// chunk size; longer input is the caller's render loop).
    pub fn forward_window(&self, audio: &[f32], policy: Policy, scratch: &mut Scratch) -> Vec<f32> {
        // Digital-silence windows need no inference: the voice is
        // silence and the background keeps the (silent) input.
        if audio.iter().all(|v| v.abs() < 1e-5) {
            return vec![0.0; audio.len()];
        }
        let config = &self.config;
        let width = config.width;
        let bins = config.n_fft / 2 + 1;
        let mut spec = fft::stft(audio, config.n_fft, config.hop_length, &self.window);
        let frames = fft::frame_count(audio.len(), config.hop_length);
        let bands = self.edges.len();
        let tokens = bands * frames;

        // Encode: per-band LayerNorm + Linear over interleaved
        // real/imaginary bin components, bias carries the band and
        // policy embeddings.
                let mut features = vec![0.0f32; tokens * width];
        for (band, &(start, end)) in self.edges.iter().enumerate() {
            let band_bins = end - start;
            let mut input = vec![0.0f32; frames * 2 * band_bins];
            for t in 0..frames {
                let src = &spec[(t * bins + start) * 2..(t * bins + end) * 2];
                input[t * 2 * band_bins..(t + 1) * 2 * band_bins].copy_from_slice(src);
            }
            let (norm, linear) = &self.encoders[band];
            let mut normed = vec![0.0f32; frames * 2 * band_bins];
            norm.forward(&input, 2 * band_bins, &mut normed);
            kernels::linear(
                &normed,
                frames,
                &linear.pw,
                Some(&self.encoder_bias[policy.index()][band]),
                Activation::None,
                &mut features[band * frames * width..(band + 1) * frames * width],
            );
        }

        for block in &self.blocks {
            self.run_block(block, &mut features, bands, frames, scratch);
        }

                // Decoder condition affine, then per-band heads into
        // raw[frames, bins, 4].
        kernels::affine_slice(&mut features, &self.decoder_scale, &self.decoder_shift);
        let mut raw = vec![0.0f32; frames * bins * 4];
        for (band, &(start, end)) in self.edges.iter().enumerate() {
            let head = &self.heads[band];
            head.norm.forward(
                &features[band * frames * width..(band + 1) * frames * width],
                width,
                &mut scratch.e[..frames * width],
            );
            head.hidden.forward(&scratch.e[..frames * width], frames, Activation::Gelu, &mut scratch.f[..frames * width]);
            kernels::gemm_packed(
                &scratch.f[..frames * width],
                width as isize,
                1,
                frames,
                &head.out.pw,
                1.0,
                head.out.bias.as_deref(),
                Activation::None,
                &mut raw[start * 4..],
                bins * 4,
                true,
                None,
            );
            let _ = end;
        }

        // Bounded complex mask + bounded residual correction.
        let bound = config.correction_bound;
        let raw_ptr = raw.as_ptr() as usize;
        kernels::parallel_rows(&mut spec, bins * 2, |chunk, first| {
            let count = chunk.len() / (bins * 2);
            for ti in 0..count {
                let frame = first + ti;
                for b in 0..bins {
                    let idx = frame * bins + b;
                    // SAFETY: raw covers frames*bins*4 and is read-only.
                    let r = unsafe { std::slice::from_raw_parts((raw_ptr as *const f32).add(idx * 4), 4) };
                    let mask_re = 2.0 * kernels::tanh_fast(r[0]);
                    let mask_im = 2.0 * kernels::tanh_fast(r[1]);
                    let res_re = kernels::tanh_fast(r[2]);
                    let res_im = kernels::tanh_fast(r[3]);
                    let spec_re = chunk[(ti * bins + b) * 2];
                    let spec_im = chunk[(ti * bins + b) * 2 + 1];
                    let magnitude = (spec_re * spec_re + spec_im * spec_im).sqrt();
                    let norm = (res_re * res_re + res_im * res_im).sqrt().max(1.0);
                    let res_scale = bound * magnitude / norm;
                    chunk[(ti * bins + b) * 2] = spec_re * mask_re - spec_im * mask_im + res_re * res_scale;
                    chunk[(ti * bins + b) * 2 + 1] = spec_re * mask_im + spec_im * mask_re + res_im * res_scale;
                }
            }
        });
        let correction = fft::istft(&spec, frames, config.n_fft, config.hop_length, &self.window, audio.len());
        audio.iter().zip(&correction).map(|(a, c)| a + c).collect()
    }

    /// Renders model-rate mono audio in overlapping windows with the
    /// upstream linear crossfade, streaming through `WindowRenderer`
    /// so batch and streaming output are the same samples.
    fn render(&self, audio: &[f32], policy: Policy, overlap_seconds: Option<f64>, progress: &dyn Fn(usize, usize)) -> Vec<f32> {
        let options = IsolateOptions { policy, background: true, overlap_seconds };
        let mut renderer = self.renderer(options, Some(audio.len() as u64));
        let mut scratch = self.window_scratch();
        let report = |done: usize, total: Option<usize>, _flushed: u64| progress(done, total.unwrap_or(done));
        let mut out = renderer.push(audio, &mut |window| self.forward_window(window, policy, &mut scratch), &report);
        out.extend_from_slice(&renderer.finish(&mut |window| self.forward_window(window, policy, &mut scratch), &report));
        out
    }

    /// Window geometry for a streaming run. `total_model_samples`
    /// is the exact model-rate length when the container states the
    /// duration; pass None to stream an unknown-length input (the
    /// final aligned window is then chosen at end of stream, with
    /// the same crossfade as the batch render).
    pub fn renderer(&self, options: IsolateOptions, total_model_samples: Option<u64>) -> WindowRenderer {
        let sr = self.config.sample_rate as f64;
        let chunk = (self.config.chunk_seconds * sr) as usize;
        let overlap = ((options.overlap_seconds.unwrap_or(self.config.overlap_seconds) * sr) as usize).min(chunk / 2);
        WindowRenderer::new(chunk, overlap, total_model_samples)
    }

    pub fn chunk_samples(&self) -> usize {
        (self.config.chunk_seconds * self.config.sample_rate as f64) as usize
    }

    /// Activation buffers sized for one full window.
    pub fn window_scratch(&self) -> Scratch {
        let frames = fft::frame_count(self.chunk_samples(), self.config.hop_length);
        Scratch::new(self.edges.len() * frames, self.config.width)
    }
}

/// Serializable renderer state for checkpoint/resume.
#[derive(Debug, Clone)]
pub struct RendererState {
    pub pending: Vec<f32>,
    pub pending_base: u64,
    pub received: u64,
    pub next_start: u64,
    pub prev_start: Option<u64>,
    pub windows_done: usize,
    pub acc: Vec<f32>,
    pub weight: Vec<f32>,
    pub acc_base: u64,
}

/// Streaming overlapping-window render with the upstream linear
/// crossfade. Input is pushed in bounded chunks; finalized voice
/// samples come back as soon as no future window can touch them.
/// Buffers hold about two windows regardless of stream length.
///
/// Window starts match the batch render exactly: stride steps from
/// zero, last window ending at the stream end. With an unknown
/// total, a regular window runs only once more audio exists beyond
/// it (proving it is not the final window), and the final aligned
/// window is picked in `finish`.
pub struct WindowRenderer {
    chunk: usize,
    overlap: usize,
    stride: usize,
    total: Option<u64>,
    pending: Vec<f32>,
    pending_base: u64,
    received: u64,
    next_start: u64,
    prev_start: Option<u64>,
    windows_done: usize,
    /// Windows handed out by extract_window (completed or not).
    extracted: usize,
    prev_extracted: Option<u64>,
    acc: Vec<f32>,
    weight: Vec<f32>,
    acc_base: u64,
    finished: bool,
}

/// One extracted window ready for inference on any device. Windows
/// may be computed in parallel but must be completed in extraction
/// order so the crossfade accumulation matches the sequential
/// render sample for sample.
pub struct WindowJob {
    pub start: u64,
    pub is_final: bool,
    pub audio: Vec<f32>,
}

impl WindowRenderer {
    pub fn new(chunk: usize, overlap: usize, total: Option<u64>) -> WindowRenderer {
        let overlap = overlap.min(chunk / 2);
        WindowRenderer {
            chunk,
            overlap,
            stride: chunk - overlap,
            total,
            pending: Vec::new(),
            pending_base: 0,
            received: 0,
            next_start: 0,
            prev_start: None,
            windows_done: 0,
            extracted: 0,
            prev_extracted: None,
            acc: Vec::new(),
            weight: Vec::new(),
            acc_base: 0,
            finished: false,
        }
    }

    pub fn restore(chunk: usize, overlap: usize, total: Option<u64>, state: RendererState) -> WindowRenderer {
        let mut renderer = WindowRenderer::new(chunk, overlap, total);
        renderer.pending = state.pending;
        renderer.pending_base = state.pending_base;
        renderer.received = state.received;
        renderer.next_start = state.next_start;
        renderer.prev_start = state.prev_start;
        renderer.windows_done = state.windows_done;
        renderer.extracted = state.windows_done;
        renderer.prev_extracted = state.prev_start;
        renderer.acc = state.acc;
        renderer.weight = state.weight;
        renderer.acc_base = state.acc_base;
        renderer
    }

    pub fn snapshot(&self) -> RendererState {
        debug_assert_eq!(self.in_flight(), 0, "snapshot with windows in flight");
        RendererState {
            pending: self.pending.clone(),
            pending_base: self.pending_base,
            received: self.received,
            next_start: self.next_start,
            prev_start: self.prev_start,
            windows_done: self.windows_done,
            acc: self.acc.clone(),
            weight: self.weight.clone(),
            acc_base: self.acc_base,
        }
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }
    pub fn overlap(&self) -> usize {
        self.overlap
    }
    pub fn windows_done(&self) -> usize {
        self.windows_done
    }
    /// Extracted windows not yet completed.
    pub fn in_flight(&self) -> usize {
        self.extracted - self.windows_done
    }
    pub fn received(&self) -> u64 {
        self.received
    }
    /// Model-rate samples already emitted (finalized).
    pub fn flushed(&self) -> u64 {
        self.acc_base
    }
    pub fn windows_total(&self) -> Option<usize> {
        self.total.map(|total| self.starts_total(total))
    }

    fn regular_starts(&self, total: u64) -> usize {
        if total <= self.chunk as u64 {
            0
        } else {
            ((total - self.chunk as u64 - 1) / self.stride as u64 + 1) as usize
        }
    }
    fn starts_total(&self, total: u64) -> usize {
        if total <= self.chunk as u64 {
            1
        } else {
            self.regular_starts(total) + 1
        }
    }
    fn start_at(&self, index: usize, total: u64) -> u64 {
        if total <= self.chunk as u64 {
            0
        } else if index < self.regular_starts(total) {
            index as u64 * self.stride as u64
        } else {
            total - self.chunk as u64
        }
    }

    fn flush_to(&mut self, bound: u64) -> Vec<f32> {
        let bound = bound.min(self.acc_base + self.acc.len() as u64);
        if bound <= self.acc_base {
            return Vec::new();
        }
        let count = (bound - self.acc_base) as usize;
        let out: Vec<f32> = (0..count)
            .map(|i| self.acc[i] / self.weight[i].max(1e-6))
            .collect();
        self.acc.drain(..count);
        self.weight.drain(..count);
        self.acc_base = bound;
        out
    }

    fn trim_pending(&mut self) {
        // Keep the last window of input even with a stated total:
        // if the container overstated the duration, finish() still
        // needs those samples for the true final window.
        let keep_from = self
            .next_start
            .min(self.received.saturating_sub(self.chunk as u64));
        if keep_from > self.pending_base {
            let drop = ((keep_from - self.pending_base) as usize).min(self.pending.len());
            self.pending.drain(..drop);
            self.pending_base += drop as u64;
        }
    }

    /// Appends model-rate input without running windows. Returns
    /// samples finalized by the advancing flush bound (unknown
    /// total only); windows become available through
    /// `extract_window`.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<f32> {
        self.pending.extend_from_slice(samples);
        self.received += samples.len() as u64;
        let mut out = Vec::new();
        if self.total.is_none() && self.windows_done > 0 {
            let bound = (self.windows_done as u64 * self.stride as u64)
                .min(self.received.saturating_sub(self.chunk as u64));
            out.extend_from_slice(&self.flush_to(bound));
        }
        self.trim_pending();
        out
    }

    /// Hands out the next window whose audio is fully received, or
    /// None when more input (or `close_input`) is needed first.
    /// Extracted windows may run in parallel on several devices;
    /// complete them in extraction order.
    pub fn extract_window(&mut self) -> Option<WindowJob> {
        let (start, len, is_final) = match self.total {
            Some(total) => {
                if total == 0 || self.extracted >= self.starts_total(total) {
                    return None;
                }
                let start = self.start_at(self.extracted, total);
                if Some(start) <= self.prev_extracted && self.extracted > 0 {
                    return None;
                }
                let len = if total <= self.chunk as u64 {
                    total as usize
                } else {
                    self.chunk
                };
                if self.received < start + len as u64 {
                    return None;
                }
                (start, len, self.extracted + 1 >= self.starts_total(total))
            }
            None => {
                let start = self.extracted as u64 * self.stride as u64;
                // A regular window is certain only once audio exists
                // beyond it; otherwise it might be the final aligned
                // window, chosen in close_input.
                if self.received <= start + self.chunk as u64 {
                    return None;
                }
                (start, self.chunk, false)
            }
        };
        let offset = (start - self.pending_base) as usize;
        let audio = self.pending[offset..offset + len].to_vec();
        self.prev_extracted = Some(start);
        self.extracted += 1;
        self.next_start = match self.total {
            Some(total) => {
                if self.extracted < self.starts_total(total) {
                    self.start_at(self.extracted, total)
                } else {
                    total
                }
            }
            None => self.extracted as u64 * self.stride as u64,
        };
        self.trim_pending();
        Some(WindowJob { start, is_final, audio })
    }

    /// Marks the input complete: the final aligned window (if any)
    /// becomes extractable.
    pub fn close_input(&mut self) {
        if !self.finished {
            self.finished = true;
            self.total = Some(self.received);
        }
    }

    /// Accumulates one completed window (in extraction order) and
    /// returns newly finalized voice samples.
    pub fn complete_window(
        &mut self,
        start: u64,
        is_final: bool,
        voice: &[f32],
        progress: &dyn Fn(usize, Option<usize>, u64),
    ) -> Vec<f32> {
        let len = voice.len();
        let mut w = vec![1.0f32; len];
        if let Some(prev) = self.prev_start {
            let fade_in = (prev + self.chunk as u64).saturating_sub(self.overlap as u64 + start) as usize;
            for v in &mut w[..fade_in.min(len)] {
                *v = 0.0;
            }
            if self.overlap > 0 {
                for i in 0..self.overlap {
                    if fade_in + i < len {
                        w[fade_in + i] = i as f32 / (self.overlap - 1).max(1) as f32;
                    }
                }
            }
        }
        if !is_final && self.overlap > 0 && len >= self.overlap {
            for i in 0..self.overlap {
                w[len - self.overlap + i] =
                    1.0 - i as f32 / (self.overlap - 1).max(1) as f32;
            }
        }
        let acc_offset = (start - self.acc_base) as usize;
        if self.acc.len() < acc_offset + len {
            self.acc.resize(acc_offset + len, 0.0);
            self.weight.resize(acc_offset + len, 0.0);
        }
        for i in 0..len {
            self.acc[acc_offset + i] += voice[i] * w[i];
            self.weight[acc_offset + i] += w[i];
        }
        self.prev_start = Some(start);
        self.windows_done += 1;
        let bound = if is_final {
            self.total.unwrap_or(self.received)
        } else {
            match self.total {
                Some(total) => {
                    if self.windows_done < self.starts_total(total) {
                        self.start_at(self.windows_done, total)
                    } else {
                        total
                    }
                }
                // The final window may start before the next regular
                // start; only samples no future window can touch
                // are final. Future starts are >= received - chunk.
                None => (self.windows_done as u64 * self.stride as u64)
                    .min(self.received.saturating_sub(self.chunk as u64)),
            }
        };
        progress(self.windows_done, self.windows_total(), bound);
        let out = self.flush_to(bound);
        self.trim_pending();
        out
    }

    /// Flushes the accumulated tail after the final window.
    pub fn flush_tail(&mut self) -> Vec<f32> {
        let total = self.total.unwrap_or(self.received);
        self.flush_to(total)
    }

    /// Pushes model-rate input; returns finalized voice samples.
    /// `progress(windows_done, windows_total, flushed)` fires after each
    /// window; the total is None while the length is unknown.
    pub fn push(
        &mut self,
        samples: &[f32],
        forward: &mut dyn FnMut(&[f32]) -> Vec<f32>,
        progress: &dyn Fn(usize, Option<usize>, u64),
    ) -> Vec<f32> {
        let mut out = self.push_samples(samples);
        while let Some(job) = self.extract_window() {
            let voice = forward(&job.audio);
            out.extend_from_slice(&self.complete_window(job.start, job.is_final, &voice, progress));
        }
        out
    }

    /// Ends the stream: runs the remaining window(s) and returns
    /// the tail. Total emitted samples equal total pushed samples.
    pub fn finish(
        &mut self,
        forward: &mut dyn FnMut(&[f32]) -> Vec<f32>,
        progress: &dyn Fn(usize, Option<usize>, u64),
    ) -> Vec<f32> {
        self.close_input();
        if self.received == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        while let Some(job) = self.extract_window() {
            let voice = forward(&job.audio);
            out.extend_from_slice(&self.complete_window(job.start, job.is_final, &voice, progress));
        }
        out.extend_from_slice(&self.flush_tail());
        out
    }
}

impl Model {
    /// Isolates mono audio at any sample rate. The voice comes back
    /// at the input rate and length; the background is the input
    /// minus the voice, so the two stems sum to the input exactly.
    pub fn isolate(&self, audio: &Audio, options: IsolateOptions) -> Result<Stems> {
        self.isolate_with_progress(audio, options, &|_, _| {})
    }

    /// Like `isolate`, reporting (windows done, windows) after each window.
    pub fn isolate_with_progress(
        &self,
        audio: &Audio,
        options: IsolateOptions,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Stems> {
        if audio.samples.is_empty() {
            return err("the audio is empty: there is nothing to isolate");
        }
        if audio.samples.iter().any(|v| !v.is_finite()) {
            return err("the audio contains NaN or infinite samples");
        }
        let model_rate = self.config.sample_rate;
        let at_model_rate = resample(&audio.samples, audio.sample_rate, model_rate);
        let voice_model = self.render(&at_model_rate, options.policy, options.overlap_seconds, progress);
        let mut voice = resample(&voice_model, model_rate, audio.sample_rate);
        voice.resize(audio.samples.len(), 0.0);
        let background = if options.background {
            Some(audio.samples.iter().zip(&voice).map(|(a, v)| a - v).collect())
        } else {
            None
        };
        Ok(Stems { voice, background, sample_rate: audio.sample_rate })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_roundtrip() {
        let (a, b, w) = (3, 5, 4);
        let x: Vec<f32> = (0..a * b * w).map(|i| i as f32).collect();
        let mut y = vec![0.0f32; a * b * w];
        let mut z = vec![0.0f32; a * b * w];
        transpose_ab(&x, a, b, w, &mut y);
        for aa in 0..a {
            for bb in 0..b {
                assert_eq!(&y[(bb * a + aa) * w..(bb * a + aa + 1) * w], &x[(aa * b + bb) * w..(aa * b + bb + 1) * w]);
            }
        }
        transpose_ab(&y, b, a, w, &mut z);
        assert_eq!(x, z);
    }

    #[test]
    fn rope_is_rotation() {
        // One batch, seq 4, one head of dim 8: norms are preserved and
        // frame 0 is unchanged.
        let (seq, heads, hd) = (4, 1, 8);
        let width = heads * hd;
        let mut qkv: Vec<f32> = (0..seq * 3 * width).map(|i| (i as f32 * 0.13).sin()).collect();
        let orig = qkv.clone();
        apply_rope(&mut qkv, 1, seq, heads, hd);
        assert_eq!(&qkv[..width], &orig[..width]);
        for t in 0..seq {
            let before: f32 = orig[t * 3 * width..t * 3 * width + width].iter().map(|v| v * v).sum();
            let after: f32 = qkv[t * 3 * width..t * 3 * width + width].iter().map(|v| v * v).sum();
            assert!((before - after).abs() < 1e-5);
        }
    }

    #[test]
    fn attention_uniform_values() {
        // Zero queries/keys give uniform attention: output is the mean
        // of values. Exclusive removes the own-value component.
        let (batch, seq, heads, hd) = (1, 3, 1, 4);
        let width = heads * hd;
        let mut qkv = vec![0.0f32; batch * seq * 3 * width];
        for t in 0..seq {
            for d in 0..hd {
                qkv[t * 3 * width + 2 * width + d] = (t * hd + d) as f32;
            }
        }
        let mut out = vec![0.0f32; batch * seq * width];
        attention(&qkv, batch, seq, heads, hd, false, &mut out);
        for t in 0..seq {
            for d in 0..hd {
                let mean = (0..seq).map(|j| (j * hd + d) as f32).sum::<f32>() / seq as f32;
                assert!((out[t * width + d] - mean).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn streaming_renderer_reconstructs_identity() {
        // Identity forward: crossfade weights must sum back to the
        // input for every length, known or unknown total, chunked
        // pushes, and zero overlap.
        for overlap in [50usize, 0, 400] {
            for len in [1usize, 100, 799, 800, 801, 1500, 2400, 5000, 12345] {
                let x: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin()).collect();
                for known in [true, false] {
                    let total = if known { Some(len as u64) } else { None };
                    let mut renderer = WindowRenderer::new(800, overlap, total);
                    let mut got = Vec::new();
                    let mut at = 0;
                    while at < len {
                        let end = (at + 137).min(len);
                        got.extend_from_slice(&renderer.push(
                            &x[at..end],
                            &mut |w: &[f32]| w.to_vec(),
                            &|_, _, _| {},
                        ));
                        at = end;
                    }
                    got.extend_from_slice(&renderer.finish(&mut |w: &[f32]| w.to_vec(), &|_, _, _| {}));
                    assert_eq!(got.len(), len, "overlap {overlap} len {len} known {known}");
                    for (i, (a, b)) in got.iter().zip(&x).enumerate() {
                        assert!((a - b).abs() < 1e-5, "overlap {overlap} len {len} known {known} at {i}: {a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn streaming_renderer_snapshot_restore() {
        let len = 5000usize;
        let x: Vec<f32> = (0..len).map(|i| (i as f32 * 0.021).cos()).collect();
        let run = |restore_at: Option<usize>| -> Vec<f32> {
            let mut renderer = WindowRenderer::new(800, 50, None);
            let mut got = Vec::new();
            let split = restore_at.unwrap_or(len);
            got.extend_from_slice(&renderer.push(&x[..split], &mut |w: &[f32]| w.iter().map(|v| v * 2.0).collect(), &|_, _, _| {}));
            if restore_at.is_some() {
                renderer = WindowRenderer::restore(800, 50, None, renderer.snapshot());
            }
            got.extend_from_slice(&renderer.push(&x[split..], &mut |w: &[f32]| w.iter().map(|v| v * 2.0).collect(), &|_, _, _| {}));
            got.extend_from_slice(&renderer.finish(&mut |w: &[f32]| w.iter().map(|v| v * 2.0).collect(), &|_, _, _| {}));
            got
        };
        let whole = run(None);
        for split in [100usize, 900, 2000, 4999] {
            assert_eq!(run(Some(split)), whole, "split {split}");
        }
        for (a, b) in whole.iter().zip(&x) {
            assert!((a - 2.0 * b).abs() < 1e-5);
        }
    }
}
