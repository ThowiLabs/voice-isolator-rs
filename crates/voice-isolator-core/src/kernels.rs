//! CPU kernels: GEMM, selective scan, norms and activations.
//!
//! Everything here is our own code. On x86_64 with AVX2+FMA the hot
//! loops use intrinsics; elsewhere they fall back to scalar code with a
//! fast exponential approximation. Parallelism is a small std::thread
//! work splitter, no external runtime.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

static THREADS: OnceLock<usize> = OnceLock::new();

/// Sets the worker count used by every kernel. Call once at startup;
/// later calls are ignored. Zero means "all logical cores".
pub fn set_threads(n: usize) {
    let n = if n == 0 {
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
    } else {
        n
    };
    let _ = THREADS.set(n.max(1));
}

pub fn threads() -> usize {
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
    })
}

/// Runs `work(chunk_index)` for `chunks` chunks across the worker
/// threads. Small jobs run inline to avoid spawn overhead.
pub fn parallel_chunks<F>(chunks: usize, work: F)
where
    F: Fn(usize) + Sync,
{
    let workers = threads().min(chunks);
    if workers <= 1 {
        for i in 0..chunks {
            work(i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers - 1 {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= chunks {
                    break;
                }
                work(i);
            });
        }
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= chunks {
                break;
            }
            work(i);
        }
    });
}

/// Splits `data` into row blocks and runs `work(block, first_row)` in
/// parallel. `row_len` is the number of f32 per row.
pub fn parallel_rows<F>(data: &mut [f32], row_len: usize, work: F)
where
    F: Fn(&mut [f32], usize) + Sync,
{
    if row_len == 0 || data.is_empty() {
        return;
    }
    let rows = data.len() / row_len;
    let workers = threads().min(rows);
    // Inline only for truly small jobs: a scan has few rows (46
    // bands) but each row is seq*channels long.
    if workers <= 1 || data.len() < 1 << 16 {
        work(data, 0);
        return;
    }
    let blocks = (workers * 4).min(rows);
    let rows_per = rows.div_ceil(blocks);
    let ptr = data.as_mut_ptr() as usize;
    parallel_chunks(blocks, |b| {
        let start = b * rows_per;
        if start >= rows {
            return;
        }
        let count = rows_per.min(rows - start);
        // SAFETY: blocks partition the rows, so slices never overlap.
        let slice = unsafe {
            std::slice::from_raw_parts_mut((ptr as *mut f32).add(start * row_len), count * row_len)
        };
        work(slice, start);
    });
}

pub fn has_avx2() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Fast exp approximation, max relative error about 2.5e-7 on the
/// clamped range. Used by every activation and the scan decay.
#[inline(always)]
pub fn exp_fast(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let y = x * std::f32::consts::LOG2_E;
    let k = (y + 12582912.0) - 12582912.0;
    let r = x - k * 0.693145751953125 - k * 1.42860677e-6;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    p * f32::from_bits(((k as i32 + 127) << 23) as u32)
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp_fast(-x))
}

#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        exp_fast(x)
    } else {
        (1.0 + exp_fast(x)).ln()
    }
}

#[inline(always)]
pub fn tanh_fast(x: f32) -> f32 {
    let x = x.clamp(-9.0, 9.0);
    1.0 - 2.0 / (exp_fast(2.0 * x) + 1.0)
}

/// Exact GELU (erf form, as upstream) via the Abramowitz-Stegun 7.1.26
/// erf approximation, absolute error about 1e-7.
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    let s = x * std::f32::consts::FRAC_1_SQRT_2;
    let ax = s.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = (1.0 - poly * exp_fast(-ax * ax)).copysign(s);
    0.5 * x * (1.0 + erf)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Activation {
    None,
    Gelu,
    Silu,
    Softplus,
}

#[inline(always)]
pub fn activate(kind: Activation, x: f32) -> f32 {
    match kind {
        Activation::None => x,
        Activation::Gelu => gelu(x),
        Activation::Silu => silu(x),
        Activation::Softplus => softplus(x),
    }
}

/// Applies an activation in place, in parallel over chunks.
pub fn activate_slice(kind: Activation, data: &mut [f32]) {
    if kind == Activation::None || data.is_empty() {
        return;
    }
    parallel_rows(data, 4096, |chunk, _| {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: checked AVX2+FMA above.
            unsafe { avx2::activate_slice(kind, chunk) };
            return;
        }
        for v in chunk.iter_mut() {
            *v = activate(kind, *v);
        }
    });
}

/// out += other, elementwise, parallel.
pub fn add_inplace(out: &mut [f32], other: &[f32]) {
    debug_assert_eq!(out.len(), other.len());
    let ptr = other.as_ptr() as usize;
    parallel_rows(out, 4096, |chunk, start| {
        // SAFETY: chunk is the matching slice of `other`.
        let src = unsafe { std::slice::from_raw_parts((ptr as *const f32).add(start * 4096), chunk.len()) };
        for (o, s) in chunk.iter_mut().zip(src) {
            *o += *s;
        }
    });
}

/// data[row] = data[row] * scale + shift, per channel, parallel.
/// Dot product with AVX2 FMA accumulation (the scalar zip-sum form
/// is a latency-bound FP chain: Rust does not reassociate floats).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: checked AVX2+FMA above.
        return unsafe { avx2::dot(a, b) };
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// dst += alpha * src, AVX2 where available.
pub fn axpy(dst: &mut [f32], alpha: f32, src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: checked AVX2+FMA above.
        unsafe { avx2::axpy(dst, alpha, src) };
        return;
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

pub fn affine_slice(data: &mut [f32], scale: &[f32], shift: &[f32]) {
    let width = scale.len();
    let sptr = scale.as_ptr() as usize;
    let hptr = shift.as_ptr() as usize;
    parallel_rows(data, width, |chunk, _| {
        // SAFETY: scale/shift cover one row and are read-only.
        let scale = unsafe { std::slice::from_raw_parts(sptr as *const f32, width) };
        let shift = unsafe { std::slice::from_raw_parts(hptr as *const f32, width) };
        for row in chunk.chunks_exact_mut(width) {
            for i in 0..width {
                row[i] = row[i] * scale[i] + shift[i];
            }
        }
    });
}

/// LayerNorm over rows of `width`, PyTorch semantics (biased variance,
/// eps 1e-5), written into `out`.
pub fn layernorm(x: &[f32], width: usize, weight: &[f32], bias: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    let rows = x.len() / width;
    let xptr = x.as_ptr() as usize;
    parallel_rows(out, width, |chunk, first| {
        let count = chunk.len() / width;
        for r in 0..count {
            // SAFETY: rows partition both buffers identically.
            let row = unsafe {
                std::slice::from_raw_parts((xptr as *const f32).add((first + r) * width), width)
            };
            let dst = &mut chunk[r * width..(r + 1) * width];
            layernorm_row(row, weight, bias, dst);
        }
    });
    let _ = rows;
}

/// out = residual + LayerNorm(x), one pass. `out` may alias
/// `residual`: each element is read before it is written.
pub fn layernorm_add(x: &[f32], width: usize, weight: &[f32], bias: &[f32], residual: &[f32], out: &mut [f32]) {
    let xptr = x.as_ptr() as usize;
    let rptr = residual.as_ptr() as usize;
    parallel_rows(out, width, |chunk, first| {
        let count = chunk.len() / width;
        for r in 0..count {
            // SAFETY: rows partition all three buffers identically.
            let row = unsafe {
                std::slice::from_raw_parts((xptr as *const f32).add((first + r) * width), width)
            };
            let res = unsafe {
                std::slice::from_raw_parts((rptr as *const f32).add((first + r) * width), width)
            };
            let dst = &mut chunk[r * width..(r + 1) * width];
            #[cfg(target_arch = "x86_64")]
            if has_avx2() && width % 8 == 0 {
                // SAFETY: checked AVX2+FMA above.
                unsafe { avx2::layernorm_add_row(row, weight, bias, res, dst) };
                continue;
            }
            let n = width as f32;
            let mean = row.iter().sum::<f32>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for i in 0..width {
                dst[i] = (row[i] - mean) * inv * weight[i] + bias[i] + res[i];
            }
        }
    });
}

pub fn layernorm_row(x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && x.len() % 8 == 0 {
        // SAFETY: checked AVX2+FMA above.
        unsafe { avx2::layernorm_row(x, weight, bias, out) };
        return;
    }
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

/// Softmax over each row of `width`, in place.
pub fn softmax_rows(data: &mut [f32], width: usize) {
    parallel_rows(data, width, |chunk, _| {
        for row in chunk.chunks_exact_mut(width) {
            softmax_row(row);
        }
    });
}

pub fn softmax_row(row: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: checked AVX2+FMA above.
        unsafe { avx2::softmax_row(row) };
        return;
    }
    let max = row.iter().cloned().fold(f32::MIN, f32::max);
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = exp_fast(*v - max);
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// Transposes a [rows, cols] matrix into [cols, rows], parallel.
pub fn transpose(x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * cols);
    debug_assert_eq!(out.len(), rows * cols);
    let xptr = x.as_ptr() as usize;
    parallel_rows(out, rows, |chunk, first_col| {
        let count = chunk.len() / rows;
        for c in 0..count {
            let col = first_col + c;
            let dst = &mut chunk[c * rows..(c + 1) * rows];
            for r in 0..rows {
                // SAFETY: index inside the source matrix.
                dst[r] = unsafe { *(xptr as *const f32).add(r * cols + col) };
            }
        }
    });
}

// ---------------------------------------------------------------------
// GEMM: c[m, n] = a[m, k] @ w[n, k]^T (+ bias, + activation)
//
// Weights are packed once at load into column panels of 16 (32 with
// AVX-512): panel p holds, for each kk, the 16 values w[p*16+j][kk].
// The microkernel keeps a 6x16 tile in registers and streams the
// packed panel. A scalar version covers other CPUs and edge shapes.
// ---------------------------------------------------------------------

pub fn panel_width() -> usize {
    if has_avx512() { 32 } else { 16 }
}

pub fn has_avx512() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx512f")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

pub struct PackedWeight {
    pub n: usize,
    pub k: usize,
    pub panel: usize,
    pub data: Vec<f32>,
}

pub fn pack_weight(w: &[f32], n: usize, k: usize) -> PackedWeight {
    let panel = panel_width();
    let panels = n.div_ceil(panel);
    let mut data = vec![0.0f32; panels * k * panel];
    for p in 0..panels {
        for kk in 0..k {
            for j in 0..panel {
                let col = p * panel + j;
                if col < n {
                    data[(p * k + kk) * panel + j] = w[col * k + kk];
                }
            }
        }
    }
    PackedWeight { n, k, panel, data }
}

/// Packs a strided B[k, n] (element kk, j at b[kk*rsb + j*csb]) into
/// panels, for the small attention GEMMs.
fn pack_strided(b: &[f32], rsb: isize, csb: isize, k: usize, n: usize, panel: usize) -> Vec<f32> {
    let panels = n.div_ceil(panel);
    let mut data = vec![0.0f32; panels * k * panel];
    if csb == 1 && panel == 16 {
        // Panel rows are contiguous 16-float segments of b rows.
        for p in 0..panels {
            let cols = panel.min(n - p * panel);
            for kk in 0..k {
                // SAFETY: caller guarantees the strided view is valid.
                let src = unsafe { b.as_ptr().offset(kk as isize * rsb + (p * panel) as isize) };
                let dst = &mut data[(p * k + kk) * panel..(p * k + kk) * panel + cols];
                // SAFETY: src covers cols values by the same contract.
                dst.copy_from_slice(unsafe { std::slice::from_raw_parts(src, cols) });
            }
        }
        return data;
    }
    #[cfg(target_arch = "x86_64")]
    if rsb == 1 && panel == 16 && has_avx2() {
        // SAFETY: checked AVX2+FMA; caller guarantees the view.
        unsafe { avx2::pack_transpose(b, csb, k, n, &mut data) };
        return data;
    }
    for p in 0..panels {
        for kk in 0..k {
            for j in 0..panel {
                let col = p * panel + j;
                if col < n {
                    // SAFETY: caller guarantees the strided view is valid.
                    data[(p * k + kk) * panel + j] =
                        unsafe { *b.as_ptr().offset(kk as isize * rsb + col as isize * csb) };
                }
            }
        }
    }
    data
}

/// c = alpha * a @ packed_w^T (+ bias + activation). `a` is [m, k]
/// with row stride `rsa` and column stride `csa`; `c` is [m, n] with
/// row stride `rsc`. Parallel over row blocks unless `parallel` is
/// false (the caller already parallelizes).
#[allow(clippy::too_many_arguments)]
pub fn gemm_packed(
    a: &[f32],
    rsa: isize,
    csa: isize,
    m: usize,
    pw: &PackedWeight,
    alpha: f32,
    bias: Option<&[f32]>,
    act: Activation,
    c: &mut [f32],
    rsc: usize,
    parallel: bool,
    residual: Option<*const f32>,
) {
    if m == 0 || pw.n == 0 {
        return;
    }
    let aptr = a.as_ptr() as usize;
    let cptr = c.as_mut_ptr() as usize;
    let residual = residual.map(|p| p as usize);
    let panels = pw.n.div_ceil(pw.panel);
    let work = |first_row: usize, rows: usize, panel_start: usize, panel_end: usize| {
        let mut r = 0;
        while r < rows {
            let mr = (rows - r).min(6);
            // SAFETY: (row, panel) blocks partition c; a and pw are
            // read-only.
            unsafe {
                gemm_tile(
                    (aptr as *const f32).offset((first_row + r) as isize * rsa),
                    rsa,
                    csa,
                    mr,
                    pw,
                    alpha,
                    bias,
                    act,
                    (cptr as *mut f32).add((first_row + r) * rsc),
                    rsc,
                    residual.map(|p| (p as *const f32).add((first_row + r) * rsc)),
                    panel_start,
                    panel_end,
                )
            };
            r += mr;
        }
    };
    if parallel && m >= 256 {
        // Grid over row blocks and panel groups: a panel group of 16
        // (256 columns) keeps the packed weights cache-resident while
        // row blocks stream past, instead of re-streaming the whole
        // weight matrix for every 6 rows.
        let panel_groups = panels.div_ceil(16);
        let row_blocks = (threads() * 4).min(m.div_ceil(6));
        let rows_per = m.div_ceil(row_blocks).div_ceil(6) * 6;
        parallel_chunks(row_blocks * panel_groups, |task| {
            let (rb, pg) = (task / panel_groups, task % panel_groups);
            let start = rb * rows_per;
            if start < m {
                work(start, rows_per.min(m - start), pg * 16, ((pg + 1) * 16).min(panels));
            }
        });
    } else {
        work(0, m, 0, panels);
    }
}

/// One 6-row (or fewer) tile across all column panels.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile(
    a: *const f32,
    rsa: isize,
    csa: isize,
    mr: usize,
    pw: &PackedWeight,
    alpha: f32,
    bias: Option<&[f32]>,
    act: Activation,
    c: *mut f32,
    rsc: usize,
    residual: Option<*const f32>,
    panel_start: usize,
    panel_end: usize,
) {
    for p in panel_start..panel_end {
        let panel_ptr = unsafe { pw.data.as_ptr().add(p * pw.k * pw.panel) };
        let cols = pw.panel.min(pw.n - p * pw.panel);
        let bias_ptr = bias.map(|b| unsafe { b.as_ptr().add(p * pw.panel) });
        let c_ptr = unsafe { c.add(p * pw.panel) };
        let residual_ptr = residual.map(|r| unsafe { r.add(p * pw.panel) });
        // SAFETY: dispatch on detected CPU features; pointers are
        // valid for the tile by the caller's contract.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            {
                if pw.panel == 32 && has_avx512() {
                    avx512::microkernel(a, rsa, csa, mr, panel_ptr, pw.k, alpha, bias_ptr, act, c_ptr, rsc, cols, residual_ptr);
                    continue;
                }
                if has_avx2() {
                    avx2::microkernel(a, rsa, csa, mr, panel_ptr, pw.k, alpha, bias_ptr, act, c_ptr, rsc, cols, residual_ptr);
                    continue;
                }
            }
            microkernel_scalar(a, rsa, csa, mr, panel_ptr, pw.k, pw.panel, alpha, bias_ptr, act, c_ptr, rsc, cols, residual_ptr);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_scalar(
    a: *const f32,
    rsa: isize,
    csa: isize,
    mr: usize,
    panel: *const f32,
    k: usize,
    panel_width: usize,
    alpha: f32,
    bias: Option<*const f32>,
    act: Activation,
    c: *mut f32,
    rsc: usize,
    cols: usize,
    residual: Option<*const f32>,
) {
    let mut acc = [[0.0f32; 32]; 6];
    for kk in 0..k {
        // SAFETY: panel holds k rows of panel_width values.
        let brow = unsafe { std::slice::from_raw_parts(panel.add(kk * panel_width), panel_width) };
        for r in 0..mr {
            // SAFETY: a view is valid for mr rows and k columns.
            let av = unsafe { *a.offset(r as isize * rsa + kk as isize * csa) };
            for j in 0..cols {
                acc[r][j] += av * brow[j];
            }
        }
    }
    for r in 0..mr {
        for j in 0..cols {
            let mut v = acc[r][j] * alpha;
            if let Some(b) = bias {
                // SAFETY: bias covers the panel columns.
                v += unsafe { *b.add(j) };
            }
            v = activate(act, v);
            if let Some(res) = residual {
                // SAFETY: residual tile matches the c tile.
                v += unsafe { *res.add(r * rsc + j) };
            }
            // SAFETY: c tile is valid for mr rows and cols columns.
            unsafe { *c.add(r * rsc + j) = v };
        }
    }
}

/// Strided GEMM for attention: c[m, n] = alpha * a[m, k] @ b[k, n],
/// with element (i, j) of a at a[i*rsa + j*csa] and of b at
/// b[i*rsb + j*csb]. Sequential; the caller parallelizes over heads.
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided(
    a: &[f32],
    rsa: isize,
    csa: isize,
    b: &[f32],
    rsb: isize,
    csb: isize,
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    c: &mut [f32],
    rsc: usize,
) {
    let panel = panel_width();
    let packed = pack_strided(b, rsb, csb, k, n, panel);
    let pw = PackedWeight { n, k, panel, data: packed };
    gemm_packed(a, rsa, csa, m, &pw, alpha, None, Activation::None, c, rsc, false, None);
}

/// Linear layer: out[rows, n] = x[rows, k] @ w^T + bias (+ activation).
pub fn linear(
    x: &[f32],
    rows: usize,
    pw: &PackedWeight,
    bias: Option<&[f32]>,
    act: Activation,
    out: &mut [f32],
) {
    gemm_packed(x, pw.k as isize, 1, rows, pw, 1.0, bias, act, out, pw.n, true, None);
}

/// Linear layer with a residual add fused into the epilogue:
/// out = act(x @ w^T + bias) + residual. `residual` has out's layout.
pub fn linear_residual(
    x: &[f32],
    rows: usize,
    pw: &PackedWeight,
    bias: Option<&[f32]>,
    act: Activation,
    residual: &[f32],
    out: &mut [f32],
) {
    gemm_packed(x, pw.k as isize, 1, rows, pw, 1.0, bias, act, out, pw.n, true, Some(residual.as_ptr()));
}


// ---------------------------------------------------------------------
// Selective scan and depthwise conv (Mamba), scalar reference path.
// The AVX2 path below vectorizes over channels; this one is the
// fallback and the test reference.
// ---------------------------------------------------------------------

/// Selective scan over [rows, seq, channels]:
/// h = exp(delta * a) * h + delta * b * u; y = (c . h + d * u) * silu(z)
/// a_t is [state, channels] (already -exp(A_log), transposed),
/// b and c are [rows, seq, state].
#[allow(clippy::too_many_arguments)]
pub fn selective_scan(
    u: &[f32],
    delta: &[f32],
    b: &[f32],
    c: &[f32],
    z: &[f32],
    a_t: &[f32],
    d: &[f32],
    _rows: usize,
    seq: usize,
    channels: usize,
    state: usize,
    stride: usize,
    reverse: bool,
    y: &mut [f32],
) {
    let uptr = u.as_ptr() as usize;
    let dptr = delta.as_ptr() as usize;
    let bptr = b.as_ptr() as usize;
    let cptr = c.as_ptr() as usize;
    let zptr = z.as_ptr() as usize;
    parallel_rows(y, seq * channels, |chunk, first_row| {
        let count = chunk.len() / (seq * channels);
        for r in 0..count {
            let row = first_row + r;
            let yrow = &mut chunk[r * seq * channels..(r + 1) * seq * channels];
            // SAFETY: row slices of every input are valid and disjoint
            // from y.
            unsafe {
                let u_row = std::slice::from_raw_parts((uptr as *const f32).add(row * seq * stride), seq * stride);
                let d_row = std::slice::from_raw_parts((dptr as *const f32).add(row * seq * channels), seq * channels);
                let z_row = std::slice::from_raw_parts((zptr as *const f32).add(row * seq * stride), seq * stride);
                let b_row = std::slice::from_raw_parts((bptr as *const f32).add(row * seq * state), seq * state);
                let c_row = std::slice::from_raw_parts((cptr as *const f32).add(row * seq * state), seq * state);
                #[cfg(target_arch = "x86_64")]
                if has_avx2() && state == 16 && channels % 8 == 0 {
                    avx2::scan_row(u_row, d_row, b_row, c_row, z_row, a_t, d, seq, channels, stride, reverse, yrow);
                    continue;
                }
                scan_row_scalar(u_row, d_row, b_row, c_row, z_row, a_t, d, seq, channels, state, stride, reverse, yrow);
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn scan_row_scalar(
    u: &[f32],
    delta: &[f32],
    b: &[f32],
    c: &[f32],
    z: &[f32],
    a_t: &[f32],
    d: &[f32],
    seq: usize,
    channels: usize,
    state: usize,
    stride: usize,
    reverse: bool,
    y: &mut [f32],
) {
    let mut h = vec![0.0f32; channels * state];
    for ti in 0..seq {
        let t = if reverse { seq - 1 - ti } else { ti };
        let bt = &b[t * state..(t + 1) * state];
        let ct = &c[t * state..(t + 1) * state];
        for ch in 0..channels {
            let idx = t * channels + ch;
            let step = delta[idx];
            let x = u[t * stride + ch];
            let drive = step * x;
            let mut out = x * d[ch];
            for n in 0..state {
                let decay = exp_fast(step * a_t[n * channels + ch]);
                let hv = decay * h[ch * state + n] + drive * bt[n];
                h[ch * state + n] = hv;
                out += hv * ct[n];
            }
            y[idx] = out * silu(z[t * stride + ch]);
        }
    }
}

/// Causal depthwise conv (kernel 4) + SiLU, in place on u[rows, seq,
/// channels]. conv_w_t is [4, channels] (tap-major), bias [channels].
/// out[t] = silu(bias + sum_j w[j] * u[t-3+j]), u[<0] = 0.
pub fn conv_silu(u: &mut [f32], rows: usize, seq: usize, channels: usize, stride: usize, reverse: bool, conv_w_t: &[f32], bias: &[f32]) {
    parallel_rows(u, seq * stride, |chunk, _| {
        let count = chunk.len() / (seq * stride);
        for r in 0..count {
            let row = &mut chunk[r * seq * stride..(r + 1) * seq * stride];
            #[cfg(target_arch = "x86_64")]
            if has_avx2() && channels % 8 == 0 {
                // SAFETY: checked AVX2+FMA above.
                unsafe { avx2::conv_silu_row(row, seq, channels, stride, reverse, conv_w_t, bias) };
                continue;
            }
            conv_silu_row_scalar(row, seq, channels, stride, reverse, conv_w_t, bias);
        }
    });
    let _ = rows;
}

fn conv_silu_row_scalar(u: &mut [f32], seq: usize, channels: usize, stride: usize, reverse: bool, w: &[f32], bias: &[f32]) {
    // prev holds the three already-visited neighbours in scan
    // order, so reverse runs the causal conv on the flipped row
    // without materializing the flip.
    let mut prev = vec![0.0f32; 3 * channels];
    for ti in 0..seq {
        let t = if reverse { seq - 1 - ti } else { ti };
        let cur: Vec<f32> = u[t * stride..t * stride + channels].to_vec();
        for ch in 0..channels {
            let acc = bias[ch]
                + w[ch] * prev[ch]
                + w[channels + ch] * prev[channels + ch]
                + w[2 * channels + ch] * prev[2 * channels + ch]
                + w[3 * channels + ch] * cur[ch];
            u[t * stride + ch] = silu(acc);
        }
        prev.copy_within(channels..3 * channels, 0);
        prev[2 * channels..3 * channels].copy_from_slice(&cur);
    }
}

/// Softplus in place, parallel.
pub fn softplus_slice(data: &mut [f32]) {
    parallel_rows(data, 4096, |chunk, _| {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: checked AVX2+FMA above.
            unsafe { avx2::softplus_slice(chunk) };
            return;
        }
        for v in chunk.iter_mut() {
            *v = softplus(*v);
        }
    });
}

/// tanh in place, parallel.
pub fn tanh_slice(data: &mut [f32]) {
    parallel_rows(data, 4096, |chunk, _| {
        for v in chunk.iter_mut() {
            *v = tanh_fast(*v);
        }
    });
}


// ---------------------------------------------------------------------
// AVX2 + FMA kernels (x86_64). Every function here requires the
// caller to have checked has_avx2().
// ---------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::{activate, Activation};
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;

    /// Reciprocal via rcp + one Newton step (about 1 ulp), much
    /// cheaper than divps on Haswell.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn rcp_ps(x: __m256) -> __m256 {
        unsafe {
            let y = _mm256_rcp_ps(x);
            _mm256_mul_ps(y, _mm256_fnmadd_ps(x, y, _mm256_set1_ps(2.0)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn exp_ps(x: __m256) -> __m256 {
        {
            let x = _mm256_max_ps(_mm256_set1_ps(-87.0), _mm256_min_ps(_mm256_set1_ps(88.0), x));
            let y = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E));
            let magic = _mm256_set1_ps(12582912.0);
            let k = _mm256_sub_ps(_mm256_add_ps(y, magic), magic);
            let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.42860677e-6),
                        _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125), x));
            // exp(r), degree-4 Horner; |r| <= ln(2)/2 so the
            // dropped term is below 4e-5 relative, far under the
            // q4 model noise floor.
            let mut p = _mm256_set1_ps(1.0 / 24.0);
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
            let ki = _mm256_cvtps_epi32(k);
            let bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
            _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn log_ps(x: __m256) -> __m256 {
        {
            let i = _mm256_castps_si256(x);
            let e = _mm256_sub_epi32(
                _mm256_and_si256(_mm256_srli_epi32(i, 23), _mm256_set1_epi32(0xff)),
                _mm256_set1_epi32(127),
            );
            // mantissa in [1, 2)
            let m = _mm256_castsi256_ps(_mm256_or_si256(
                _mm256_and_si256(i, _mm256_set1_epi32(0x007f_ffff)),
                _mm256_set1_epi32(0x3f80_0000),
            ));
            // fold m > sqrt(2) down by 2, exponent up by 1
            let gt = _mm256_cmp_ps(m, _mm256_set1_ps(std::f32::consts::SQRT_2), _CMP_GT_OQ);
            let m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5)), gt);
            let e = _mm256_add_epi32(e, _mm256_and_si256(_mm256_castps_si256(gt), _mm256_set1_epi32(1)));
            let one = _mm256_set1_ps(1.0);
            let s = _mm256_mul_ps(_mm256_sub_ps(m, one), unsafe { rcp_ps(_mm256_add_ps(m, one)) });
            let s2 = _mm256_mul_ps(s, s);
            let mut p = _mm256_set1_ps(1.0 / 9.0);
            p = _mm256_fmadd_ps(p, s2, _mm256_set1_ps(1.0 / 7.0));
            p = _mm256_fmadd_ps(p, s2, _mm256_set1_ps(1.0 / 5.0));
            p = _mm256_fmadd_ps(p, s2, _mm256_set1_ps(1.0 / 3.0));
            p = _mm256_fmadd_ps(p, s2, one);
            let ef = _mm256_cvtepi32_ps(e);
            _mm256_fmadd_ps(ef, _mm256_set1_ps(std::f32::consts::LN_2),
                _mm256_mul_ps(_mm256_set1_ps(2.0), _mm256_mul_ps(s, p)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn gelu_ps(x: __m256) -> __m256 {
        unsafe {
            let s = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2));
            let ax = _mm256_and_ps(s, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)));
            let t = rcp_ps(_mm256_fmadd_ps(_mm256_set1_ps(0.3275911), ax, _mm256_set1_ps(1.0)));
            let mut poly = _mm256_set1_ps(1.061405429);
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453152027));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421413741));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284496736));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254829592));
            poly = _mm256_mul_ps(poly, t);
            let e = exp_ps(_mm256_mul_ps(_mm256_set1_ps(-1.0), _mm256_mul_ps(ax, ax)));
            let erf_abs = _mm256_fnmadd_ps(poly, e, _mm256_set1_ps(1.0));
            // copysign(erf_abs, s)
            let sign = _mm256_and_ps(s, _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN)));
            let erf = _mm256_or_ps(
                _mm256_and_ps(erf_abs, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff))),
                sign,
            );
            _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5), x),
                _mm256_add_ps(_mm256_set1_ps(1.0), erf))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn silu_ps(x: __m256) -> __m256 {
        unsafe {
            let e = exp_ps(_mm256_mul_ps(_mm256_set1_ps(-1.0), x));
            _mm256_mul_ps(x, rcp_ps(_mm256_add_ps(_mm256_set1_ps(1.0), e)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn activate_ps(kind: Activation, x: __m256) -> __m256 {
        unsafe {
            match kind {
                Activation::None => x,
                Activation::Gelu => gelu_ps(x),
                Activation::Silu => silu_ps(x),
                Activation::Softplus => softplus_ps(x),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn softplus_ps(x: __m256) -> __m256 {
        unsafe {
            // softplus(x) = max(x, 0) + log1p(exp(-|x|)), with
            // log1p(e) = 2*atanh(e/(2+e)) as a short series in
            // t = e/(2+e) <= 1/3 (dropped term below 6e-6).
            let ax = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)));
            let e = exp_ps(_mm256_mul_ps(_mm256_set1_ps(-1.0), ax));
            let t = _mm256_mul_ps(e, rcp_ps(_mm256_add_ps(_mm256_set1_ps(2.0), e)));
            let t2 = _mm256_mul_ps(t, t);
            let mut p = _mm256_set1_ps(1.0 / 7.0);
            p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps(1.0 / 5.0));
            p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps(1.0 / 3.0));
            p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps(1.0));
            let l = _mm256_mul_ps(_mm256_set1_ps(2.0), _mm256_mul_ps(t, p));
            let pos = _mm256_max_ps(x, _mm256_setzero_ps());
            _mm256_add_ps(pos, l)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layernorm_row(x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
        unsafe {
            let n = x.len();
            let mut acc = _mm256_setzero_ps();
            for chunk in x.chunks_exact(8) {
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(chunk.as_ptr()));
            }
            let mean = hsum_ps(acc) / n as f32;
            let mv = _mm256_set1_ps(mean);
            let mut vacc = _mm256_setzero_ps();
            for chunk in x.chunks_exact(8) {
                let d = _mm256_sub_ps(_mm256_loadu_ps(chunk.as_ptr()), mv);
                vacc = _mm256_fmadd_ps(d, d, vacc);
            }
            let inv = 1.0 / (hsum_ps(vacc) / n as f32 + 1e-5).sqrt();
            let invv = _mm256_set1_ps(inv);
            for i in (0..n).step_by(8) {
                let v = _mm256_loadu_ps(x.as_ptr().add(i));
                let normed = _mm256_mul_ps(_mm256_sub_ps(v, mv), invv);
                let w = _mm256_loadu_ps(weight.as_ptr().add(i));
                let b = _mm256_loadu_ps(bias.as_ptr().add(i));
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(normed, w, b));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layernorm_add_row(x: &[f32], weight: &[f32], bias: &[f32], residual: &[f32], out: &mut [f32]) {
        unsafe {
            let n = x.len();
            let mut acc = _mm256_setzero_ps();
            for chunk in x.chunks_exact(8) {
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(chunk.as_ptr()));
            }
            let mean = hsum_ps(acc) / n as f32;
            let mv = _mm256_set1_ps(mean);
            let mut vacc = _mm256_setzero_ps();
            for chunk in x.chunks_exact(8) {
                let d = _mm256_sub_ps(_mm256_loadu_ps(chunk.as_ptr()), mv);
                vacc = _mm256_fmadd_ps(d, d, vacc);
            }
            let inv = 1.0 / (hsum_ps(vacc) / n as f32 + 1e-5).sqrt();
            let invv = _mm256_set1_ps(inv);
            for i in (0..n).step_by(8) {
                let res = _mm256_loadu_ps(residual.as_ptr().add(i));
                let v = _mm256_loadu_ps(x.as_ptr().add(i));
                let normed = _mm256_mul_ps(_mm256_sub_ps(v, mv), invv);
                let w = _mm256_loadu_ps(weight.as_ptr().add(i));
                let b = _mm256_loadu_ps(bias.as_ptr().add(i));
                _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(_mm256_fmadd_ps(normed, w, b), res));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn activate_slice(kind: Activation, data: &mut [f32]) {
        unsafe {
            let mut chunks = data.chunks_exact_mut(8);
            for chunk in &mut chunks {
                let v = _mm256_loadu_ps(chunk.as_ptr());
                _mm256_storeu_ps(chunk.as_mut_ptr(), activate_ps(kind, v));
            }
            for v in chunks.into_remainder() {
                *v = activate(kind, *v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softplus_slice(data: &mut [f32]) {
        unsafe {
            let mut chunks = data.chunks_exact_mut(8);
            for chunk in &mut chunks {
                let x = _mm256_loadu_ps(chunk.as_ptr());
                _mm256_storeu_ps(chunk.as_mut_ptr(), softplus_ps(x));
            }
            for v in chunks.into_remainder() {
                *v = super::softplus(*v);
            }
        }
    }

    /// row[i] = exp(row[i] - max) in place; returns the sum.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_sub_slice(row: &mut [f32], max: f32) -> f32 {
        unsafe {
            let mv = _mm256_set1_ps(max);
            let mut acc = _mm256_setzero_ps();
            let mut chunks = row.chunks_exact_mut(8);
            for chunk in &mut chunks {
                let v = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(chunk.as_ptr()), mv));
                _mm256_storeu_ps(chunk.as_mut_ptr(), v);
                acc = _mm256_add_ps(acc, v);
            }
            let mut sum = hsum_ps(acc);
            for v in chunks.into_remainder() {
                *v = super::exp_fast(*v - max);
                sum += *v;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax_row(row: &mut [f32]) {
        unsafe {
            let mut mv = _mm256_set1_ps(f32::MIN);
            let mut i = 0;
            while i + 8 <= row.len() {
                mv = _mm256_max_ps(mv, _mm256_loadu_ps(row.as_ptr().add(i)));
                i += 8;
            }
            let mut max = hsum_max_ps(mv);
            while i < row.len() {
                max = max.max(row[i]);
                i += 1;
            }
            let sum = exp_sub_slice(row, max);
            let inv = _mm256_set1_ps(1.0 / sum);
            let mut i = 0;
            while i + 8 <= row.len() {
                let v = _mm256_loadu_ps(row.as_ptr().add(i));
                _mm256_storeu_ps(row.as_mut_ptr().add(i), _mm256_mul_ps(v, inv));
                i += 8;
            }
            let inv_s = 1.0 / sum;
            while i < row.len() {
                row[i] *= inv_s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum_max_ps(v: __m256) -> f32 {
        unsafe {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s = _mm_max_ps(lo, hi);
            let s = _mm_max_ps(s, _mm_shuffle_ps(s, s, 0x4E));
            let s = _mm_max_ps(s, _mm_shuffle_ps(s, s, 0xB1));
            _mm_cvtss_f32(s)
        }
    }

    /// Rotary embedding on one qkv row segment: rotates the Q and
    /// K thirds in place with precomputed cos/sin for this frame.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rope_row(row: &mut [f32], width: usize, heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
        unsafe {
            let half = head_dim / 2;
            for third in 0..2 {
                for h in 0..heads {
                    let hb = third * width + h * head_dim;
                    let mut i = 0;
                    while i + 8 <= half {
                        let x1 = _mm256_loadu_ps(row.as_ptr().add(hb + i));
                        let x2 = _mm256_loadu_ps(row.as_ptr().add(hb + i + half));
                        let c = _mm256_loadu_ps(cos.as_ptr().add(i));
                        let s = _mm256_loadu_ps(sin.as_ptr().add(i));
                        _mm256_storeu_ps(row.as_mut_ptr().add(hb + i), _mm256_fnmadd_ps(x2, s, _mm256_mul_ps(x1, c)));
                        _mm256_storeu_ps(row.as_mut_ptr().add(hb + i + half), _mm256_fmadd_ps(x1, s, _mm256_mul_ps(x2, c)));
                        i += 8;
                    }
                    while i < half {
                        let x1 = row[hb + i];
                        let x2 = row[hb + i + half];
                        row[hb + i] = x1 * cos[i] - x2 * sin[i];
                        row[hb + i + half] = x1 * sin[i] + x2 * cos[i];
                        i += 1;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn hsum_ps(v: __m256) -> f32 {
        unsafe {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s = _mm_add_ps(lo, hi);
            let s = _mm_hadd_ps(s, s);
            let s = _mm_hadd_ps(s, s);
            _mm_cvtss_f32(s)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i + 32 <= a.len() {
                for (j, accj) in acc.iter_mut().enumerate() {
                    let av = _mm256_loadu_ps(a.as_ptr().add(i + j * 8));
                    let bv = _mm256_loadu_ps(b.as_ptr().add(i + j * 8));
                    *accj = _mm256_fmadd_ps(av, bv, *accj);
                }
                i += 32;
            }
            while i + 8 <= a.len() {
                let av = _mm256_loadu_ps(a.as_ptr().add(i));
                let bv = _mm256_loadu_ps(b.as_ptr().add(i));
                acc[0] = _mm256_fmadd_ps(av, bv, acc[0]);
                i += 8;
            }
            let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let mut total = hsum_ps(sum);
            while i < a.len() {
                total += a[i] * b[i];
                i += 1;
            }
            total
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy(dst: &mut [f32], alpha: f32, src: &[f32]) {
        unsafe {
            let av = _mm256_set1_ps(alpha);
            let mut i = 0;
            while i + 8 <= dst.len() {
                let d = _mm256_loadu_ps(dst.as_ptr().add(i));
                let s = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(av, s, d));
                i += 8;
            }
            while i < dst.len() {
                dst[i] += alpha * src[i];
                i += 1;
            }
        }
    }

    /// Packs b[kk + j*csb] into 16-column panels via 8x8 AVX
    /// transposes: panel p, row kk holds b[kk + (p*16+j)*csb].
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn pack_transpose(b: &[f32], csb: isize, k: usize, n: usize, out: &mut [f32]) {
        unsafe {
            let panels = n.div_ceil(16);
            for p in 0..panels {
                let cols = 16.min(n - p * 16);
                let dst_base = out.as_mut_ptr().add(p * k * 16);
                let mut kk = 0;
                while kk + 8 <= k {
                    let mut j = 0;
                    while j + 8 <= cols {
                        // Load 8 columns x 8 kk values, transpose.
                        let mut r = [_mm256_setzero_ps(); 8];
                        for (jj, rj) in r.iter_mut().enumerate() {
                            *rj = _mm256_loadu_ps(
                                b.as_ptr().offset(kk as isize + (p * 16 + j + jj) as isize * csb),
                            );
                        }
                        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
                        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
                        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
                        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
                        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
                        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
                        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
                        let t7 = _mm256_unpackhi_ps(r[6], r[7]);
                        let u0 = _mm256_shuffle_ps(t0, t2, 0x44);
                        let u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                        let u2 = _mm256_shuffle_ps(t1, t3, 0x44);
                        let u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                        let u4 = _mm256_shuffle_ps(t4, t6, 0x44);
                        let u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                        let u6 = _mm256_shuffle_ps(t5, t7, 0x44);
                        let u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
                        let rows = [
                            _mm256_permute2f128_ps(u0, u4, 0x20),
                            _mm256_permute2f128_ps(u1, u5, 0x20),
                            _mm256_permute2f128_ps(u2, u6, 0x20),
                            _mm256_permute2f128_ps(u3, u7, 0x20),
                            _mm256_permute2f128_ps(u0, u4, 0x31),
                            _mm256_permute2f128_ps(u1, u5, 0x31),
                            _mm256_permute2f128_ps(u2, u6, 0x31),
                            _mm256_permute2f128_ps(u3, u7, 0x31),
                        ];
                        for (i, row) in rows.iter().enumerate() {
                            _mm256_storeu_ps(dst_base.add((kk + i) * 16 + j), *row);
                        }
                        j += 8;
                    }
                    while j < cols {
                        for i in 0..8 {
                            *dst_base.add((kk + i) * 16 + j) =
                                *b.as_ptr().offset((kk + i) as isize + (p * 16 + j) as isize * csb);
                        }
                        j += 1;
                    }
                    kk += 8;
                }
                while kk < k {
                    for j in 0..cols {
                        *dst_base.add(kk * 16 + j) =
                            *b.as_ptr().offset(kk as isize + (p * 16 + j) as isize * csb);
                    }
                    kk += 1;
                }
            }
        }
    }

    /// 6x16 (or fewer rows) GEMM microkernel over one packed panel.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn microkernel(
        a: *const f32,
        rsa: isize,
        csa: isize,
        mr: usize,
        panel: *const f32,
        k: usize,
        alpha: f32,
        bias: Option<*const f32>,
        act: Activation,
        c: *mut f32,
        rsc: usize,
        cols: usize,
        residual: Option<*const f32>,
    ) {
        unsafe {
            match mr {
                6 => microkernel_mr::<6>(a, rsa, csa, panel, k, alpha, bias, act, c, rsc, cols, residual),
                5 => microkernel_mr::<5>(a, rsa, csa, panel, k, alpha, bias, act, c, rsc, cols, residual),
                4 => microkernel_mr::<4>(a, rsa, csa, panel, k, alpha, bias, act, c, rsc, cols, residual),
                3 => microkernel_mr::<3>(a, rsa, csa, panel, k, alpha, bias, act, c, rsc, cols, residual),
                2 => microkernel_mr::<2>(a, rsa, csa, panel, k, alpha, bias, act, c, rsc, cols, residual),
                _ => microkernel_mr::<1>(a, rsa, csa, panel, k, alpha, bias, act, c, rsc, cols, residual),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn microkernel_mr<const MR: usize>(
        a: *const f32,
        rsa: isize,
        csa: isize,
        panel: *const f32,
        k: usize,
        alpha: f32,
        bias: Option<*const f32>,
        act: Activation,
        c: *mut f32,
        rsc: usize,
        cols: usize,
        residual: Option<*const f32>,
    ) {
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; MR];
            for kk in 0..k {
                let b0 = _mm256_loadu_ps(panel.add(kk * 16));
                let b1 = _mm256_loadu_ps(panel.add(kk * 16 + 8));
                for r in 0..MR {
                    let av = _mm256_set1_ps(*a.offset(r as isize * rsa + kk as isize * csa));
                    acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
                    acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
                }
            }
            let alphav = _mm256_set1_ps(alpha);
            let (bias0, bias1) = match bias {
                Some(b) => (_mm256_loadu_ps(b), _mm256_loadu_ps(b.add(8))),
                None => (_mm256_setzero_ps(), _mm256_setzero_ps()),
            };
            for r in 0..MR {
                let mut v0 = activate_ps(act, _mm256_fmadd_ps(acc[r][0], alphav, bias0));
                let mut v1 = activate_ps(act, _mm256_fmadd_ps(acc[r][1], alphav, bias1));
                if let Some(res) = residual {
                    v0 = _mm256_add_ps(v0, _mm256_loadu_ps(res.add(r * rsc)));
                    v1 = _mm256_add_ps(v1, _mm256_loadu_ps(res.add(r * rsc + 8)));
                }
                if cols == 16 {
                    _mm256_storeu_ps(c.add(r * rsc), v0);
                    _mm256_storeu_ps(c.add(r * rsc + 8), v1);
                } else {
                    let mut tmp = [0.0f32; 16];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), v0);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), v1);
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(r * rsc), cols);
                }
            }
        }
    }

    /// Selective scan for one row, vectorized over channels.
    /// state is fixed at 16 and channels is a multiple of 8.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scan_row(
        u: &[f32],
        delta: &[f32],
        b: &[f32],
        c: &[f32],
        z: &[f32],
        a_t: &[f32],
        d: &[f32],
        seq: usize,
        channels: usize,
        stride: usize,
        reverse: bool,
        y: &mut [f32],
    ) {
        unsafe {
            // 32 channels per pass: delta/u/z rows are read in
            // 128-byte segments so each cache line is fetched once,
            // and the 32x16 state stays L1-resident.
            let mut cb = 0;
            while cb < channels {
                let groups = ((channels - cb) / 8).min(4);
                let mut h = [[_mm256_setzero_ps(); 16]; 4];
                let mut dv = [_mm256_setzero_ps(); 4];
                for (g, dvg) in dv.iter_mut().enumerate().take(groups) {
                    *dvg = _mm256_loadu_ps(d.as_ptr().add(cb + g * 8));
                }
                for ti in 0..seq {
                    let t = if reverse { seq - 1 - ti } else { ti };
                    let mut bv = [_mm256_setzero_ps(); 16];
                    let mut cv = [_mm256_setzero_ps(); 16];
                    for n in 0..16 {
                        bv[n] = _mm256_set1_ps(b[t * 16 + n]);
                        cv[n] = _mm256_set1_ps(c[t * 16 + n]);
                    }
                    for g in 0..groups {
                        let ch = cb + g * 8;
                        let idx = t * channels + ch;
                        let step = _mm256_loadu_ps(delta.as_ptr().add(idx));
                        let x = _mm256_loadu_ps(u.as_ptr().add(t * stride + ch));
                        let drive = _mm256_mul_ps(step, x);
                        let mut out = _mm256_mul_ps(x, dv[g]);
                        for n in 0..16 {
                            let av = _mm256_loadu_ps(a_t.as_ptr().add(n * channels + ch));
                            let decay = exp_ps(_mm256_mul_ps(step, av));
                            h[g][n] = _mm256_fmadd_ps(decay, h[g][n], _mm256_mul_ps(drive, bv[n]));
                            out = _mm256_fmadd_ps(h[g][n], cv[n], out);
                        }
                        let zv = _mm256_loadu_ps(z.as_ptr().add(t * stride + ch));
                        out = _mm256_mul_ps(out, silu_ps(zv));
                        _mm256_storeu_ps(y.as_mut_ptr().add(idx), out);
                    }
                }
                cb += groups * 8;
            }
        }
    }

    /// Causal depthwise conv kernel 4 + SiLU for one row, in place.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv_silu_row(
        u: &mut [f32],
        seq: usize,
        channels: usize,
        stride: usize,
        reverse: bool,
        w: &[f32],
        bias: &[f32],
    ) {
        unsafe {
            // Ring of the three previous original rows (the output
            // overwrites u in place); no shifting copies per step.
            let mut ring = vec![0.0f32; 3 * channels];
            let mut cur = vec![0.0f32; channels];
            for ti in 0..seq {
                let t = if reverse { seq - 1 - ti } else { ti };
                cur.copy_from_slice(&u[t * stride..t * stride + channels]);
                // Tap j reads the row from step ti-3+j, held in
                // ring slot (ti-3+j) % 3; steps before 0 are zero
                // and skipped.
                let mut cb = 0;
                while cb < channels {
                    let mut acc = _mm256_loadu_ps(bias.as_ptr().add(cb));
                    for tap in 0..3 {
                        let back = 3 - tap;
                        if ti >= back {
                            let src = ring.as_ptr().add(((ti - back) % 3) * channels + cb);
                            let wv = _mm256_loadu_ps(w.as_ptr().add(tap * channels + cb));
                            acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(src), acc);
                        }
                    }
                    let wv = _mm256_loadu_ps(w.as_ptr().add(3 * channels + cb));
                    acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(cur.as_ptr().add(cb)), acc);
                    _mm256_storeu_ps(u.as_mut_ptr().add(t * stride + cb), silu_ps(acc));
                    cb += 8;
                }
                ring[(ti % 3) * channels..(ti % 3 + 1) * channels].copy_from_slice(&cur);
            }
        }
    }
}


// ---------------------------------------------------------------------
// AVX-512F GEMM microkernel (6x32 tile). Activations run through the
// scalar path on the epilogue; GEMM shapes here rarely fuse GELU on
// AVX-512 machines in v1.
// ---------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub mod avx512 {
    use super::{activate, Activation};
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn microkernel(
        a: *const f32,
        rsa: isize,
        csa: isize,
        mr: usize,
        panel: *const f32,
        k: usize,
        alpha: f32,
        bias: Option<*const f32>,
        act: Activation,
        c: *mut f32,
        rsc: usize,
        cols: usize,
        residual: Option<*const f32>,
    ) {
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 2]; 6];
            for kk in 0..k {
                let b0 = _mm512_loadu_ps(panel.add(kk * 32));
                let b1 = _mm512_loadu_ps(panel.add(kk * 32 + 16));
                for r in 0..mr {
                    let av = _mm512_set1_ps(*a.offset(r as isize * rsa + kk as isize * csa));
                    acc[r][0] = _mm512_fmadd_ps(av, b0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(av, b1, acc[r][1]);
                }
            }
            let alphav = _mm512_set1_ps(alpha);
            let (bias0, bias1) = match bias {
                Some(b) => (_mm512_loadu_ps(b), _mm512_loadu_ps(b.add(16))),
                None => (_mm512_setzero_ps(), _mm512_setzero_ps()),
            };
            for r in 0..mr {
                let mut tmp = [0.0f32; 32];
                _mm512_storeu_ps(tmp.as_mut_ptr(), _mm512_fmadd_ps(acc[r][0], alphav, bias0));
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), _mm512_fmadd_ps(acc[r][1], alphav, bias1));
                for (j, v) in tmp.iter_mut().enumerate() {
                    *v = activate(act, *v);
                    if let Some(res) = residual {
                        *v += *res.add(r * rsc + j);
                    }
                }
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(r * rsc), cols);
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn fill(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 9) as f32 / 8388608.0) - 1.0
            })
            .collect()
    }

    #[test]
    fn gemm_matches_naive() {
        set_threads(4);
        for (m, k, n) in [(1000, 512, 2048), (801, 512, 512), (37, 64, 100), (368, 32, 1536)] {
            let a = fill(m * k, 1);
            let w = fill(n * k, 2);
            let pw = pack_weight(&w, n, k);
            let bias = fill(n, 3);
            let residual = fill(m * n, 4);
            let mut c = vec![0.0f32; m * n];
            linear_residual(&a, m, &pw, Some(&bias), Activation::None, &residual, &mut c);
            for (i, j) in [(0, 0), (0, n - 1), (m - 1, 0), (m / 2, n / 2), (m - 1, n - 1)] {
                let naive: f32 = (0..k).map(|t| a[i * k + t] * w[j * k + t]).sum::<f32>()
                    + bias[j]
                    + residual[i * n + j];
                assert!((c[i * n + j] - naive).abs() < 0.05, "m={m} k={k} n={n} at {i},{j}");
            }
        }
    }

    #[test]
    fn scan_matches_scalar_reference() {
        set_threads(4);
        let (rows, seq, ch, state) = (3, 50, 64, 16);
        let u = fill(rows * seq * ch, 5);
        let delta: Vec<f32> = fill(rows * seq * ch, 6).iter().map(|v| (v + 1.0) * 0.05).collect();
        let z = fill(rows * seq * ch, 7);
        let b = fill(rows * seq * state, 8);
        let c = fill(rows * seq * state, 9);
        let a_t: Vec<f32> = (0..state * ch).map(|i| -((i / ch) as f32 + 1.0)).collect();
        let d = fill(ch, 10);
        let mut y = vec![0.0f32; rows * seq * ch];
        selective_scan(&u, &delta, &b, &c, &z, &a_t, &d, rows, seq, ch, state, ch, false, &mut y);
        // Independent scalar recurrence for row 0, channel 0.
        let mut h = [0.0f32; 16];
        for t in 0..seq {
            let idx = t * ch;
            let step = delta[idx];
            let drive = step * u[idx];
            let mut out = u[idx] * d[0];
            for n in 0..state {
                h[n] = (step * a_t[n * ch]).exp() * h[n] + drive * b[t * state + n];
                out += h[n] * c[t * state + n];
            }
            out *= z[idx] / (1.0 + (-z[idx]).exp());
            assert!((y[idx] - out).abs() < 1e-4, "t={t} {} vs {out}", y[idx]);
        }
    }

    #[test]
    fn activations_match_libm() {
        for x in [-5.0f32, -1.0, -0.1, 0.0, 0.3, 1.0, 5.0] {
            assert!((exp_fast(x) - x.exp()).abs() < 1e-5 * x.exp().max(1.0));
            assert!((tanh_fast(x) - x.tanh()).abs() < 1e-5);
            assert!((softplus(x) - (1.0 + x.exp()).ln()).abs() < 1e-5);
            let gelu_ref = 0.5 * x * (1.0 + erf_ref(x / std::f32::consts::SQRT_2));
            assert!((gelu(x) - gelu_ref).abs() < 1e-5, "gelu({x})");
        }
    }

    fn erf_ref(x: f32) -> f32 {
        // Numerical integration is overkill; use the tanh series form
        // via a fine Simpson rule on exp(-t^2).
        let n = 2000;
        let h = x / n as f32;
        let mut sum = 0.0f32;
        for i in 0..=n {
            let t = i as f32 * h;
            let w = if i == 0 || i == n { 1.0 } else if i % 2 == 0 { 2.0 } else { 4.0 };
            sum += w * (-t * t).exp();
        }
        2.0 / std::f32::consts::PI.sqrt() * sum * h / 3.0
    }
}
