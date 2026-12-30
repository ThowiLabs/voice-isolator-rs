use std::time::Instant;
use voice_isolator_core::kernels::*;

fn fill(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 9) as f32 / 8388608.0) - 1.0
        })
        .collect()
}

fn bench_gemm(m: usize, k: usize, n: usize, label: &str) {
    let a = fill(m * k, 1);
    let w = fill(n * k, 2);
    let pw = pack_weight(&w, n, k);
    let bias = fill(n, 3);
    let mut c = vec![0f32; m * n];
    linear(&a, m, &pw, Some(&bias), Activation::None, &mut c);
    let t = Instant::now();
    let reps = 3;
    for _ in 0..reps {
        linear(&a, m, &pw, Some(&bias), Activation::None, &mut c);
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    println!(
        "GEMM {label} m={m} k={k} n={n}: {:.3}s {:.1} GFLOPS checksum={:.3}",
        dt,
        2.0 * m as f64 * k as f64 * n as f64 / dt / 1e9,
        c.iter().step_by(9973).sum::<f32>()
    );
    // correctness spot check against naive dot for row 0, col 0
    let naive: f32 = (0..k).map(|i| a[i] * w[i]).sum::<f32>() + bias[0];
    println!("  check c[0]={:.4} naive={:.4}", c[0], naive);
}

fn main() {
    set_threads(4);
    println!("threads={} avx2={} avx512={} panel={}", threads(), has_avx2(), has_avx512(), panel_width());
    let tokens = 46 * 801;
    bench_gemm(tokens, 512, 2048, "ffn-up");
    bench_gemm(tokens, 2048, 512, "ffn-down");
    bench_gemm(tokens, 512, 1536, "qkv");
    bench_gemm(tokens, 1024, 512, "mamba-out");
    bench_gemm(801, 512, 512, "decoder-head");

    // scan
    let (rows, seq, ch, state) = (46usize, 801usize, 1024usize, 16usize);
    let u = fill(rows * seq * ch, 3);
    let delta: Vec<f32> = fill(rows * seq * ch, 4).iter().map(|v| (v + 1.0) * 0.05).collect();
    let z = fill(rows * seq * ch, 5);
    let b = fill(rows * seq * state, 6);
    let c = fill(rows * seq * state, 7);
    let a_t: Vec<f32> = (0..state * ch).map(|i| -((i / ch) as f32 + 1.0)).collect();
    let d = fill(ch, 8);
    let mut y = vec![0f32; rows * seq * ch];
    let t = Instant::now();
    selective_scan(&u, &delta, &b, &c, &z, &a_t, &d, rows, seq, ch, state, ch, false, &mut y);
    let dt = t.elapsed().as_secs_f64();
    println!("SCAN rows={rows} seq={seq} ch={ch}: {:.3}s checksum={:.3}", dt, y.iter().step_by(9973).sum::<f32>());

    // gelu
    let mut x = fill(tokens * 2048, 21);
    let t = Instant::now();
    activate_slice(Activation::Gelu, &mut x);
    println!("GELU {} elems: {:.3}s checksum={:.3}", x.len(), t.elapsed().as_secs_f64(), x.iter().step_by(9973).sum::<f32>());

    // softmax rows (time attention scores for one block)
    let mut s = fill(46 * 8 * 801 * 801, 31);
    let t = Instant::now();
    softmax_rows(&mut s, 801);
    println!("SOFTMAX {} rows x 801: {:.3}s checksum={:.3}", 46 * 8 * 801, t.elapsed().as_secs_f64(), s.iter().step_by(9973).sum::<f32>());
    bench_q4();
}

// --- Direct q4 GEMM prototype (evidence for the format decision) ---
// Packed layout per 16-column panel: for each block of 32 k values,
// 16 f32 scales, then 32 rows of 8 nibble bytes (column pairs).
// The microkernel dequantizes nibbles to f32 in registers and FMA's,
// exactly what a direct q4 path would do on this CPU.
#[cfg(target_arch = "x86_64")]
mod q4bench {
    use std::arch::x86_64::*;

    pub fn pack_q4(w: &[f32], n: usize, k: usize) -> Vec<u8> {
        let panels = n / 16;
        let blocks = k / 32;
        let mut out = Vec::with_capacity(panels * blocks * (64 + 256));
        for p in 0..panels {
            for block in 0..blocks {
                let mut scales = [0.0f32; 16];
                for j in 0..16 {
                    let row = &w[(p * 16 + j) * k + block * 32..(p * 16 + j) * k + block * 32 + 32];
                    let max = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    scales[j] = if max > 0.0 { max / 7.0 } else { 1.0 };
                }
                for s in scales {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                for kk in 0..32 {
                    for pair in 0..8 {
                        let code = |j: usize| -> u8 {
                            let v = w[(p * 16 + j) * k + block * 32 + kk];
                            ((v / scales[j]).round().clamp(-7.0, 7.0) as i32 + 8) as u8
                        };
                        out.push(code(pair * 2) | (code(pair * 2 + 1) << 4));
                    }
                }
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile(a: *const f32, m: usize, packed: *const u8, n: usize, k: usize, c: *mut f32) {
        unsafe {
            let panels = n / 16;
            let blocks = k / 32;
            let panel_bytes = blocks * (64 + 256);
            for p in 0..panels {
                let panel = packed.add(p * panel_bytes);
                let mut r = 0;
                while r < m {
                    let mr = (m - r).min(6);
                    let mut acc = [[_mm256_setzero_ps(); 2]; 6];
                    for block in 0..blocks {
                        let bp = panel.add(block * (64 + 256));
                        let s0 = _mm256_loadu_ps(bp as *const f32);
                        let s1 = _mm256_loadu_ps((bp as *const f32).add(8));
                        for kk in 0..32 {
                            let bytes = _mm_loadl_epi64(bp.add(64 + kk * 8) as *const __m128i);
                            let lo = _mm_and_si128(bytes, _mm_set1_epi8(0x0F));
                            let hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0F));
                            let nib = _mm_unpacklo_epi8(lo, hi); // cols 0..15 as u8
                            let cvt8 = |x: __m128i| -> __m256 {
                                let lo = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(x));
                                let hi = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(x, 4)));
                                _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1)
                            };
                            let w0 = _mm256_mul_ps(_mm256_sub_ps(cvt8(nib), _mm256_set1_ps(8.0)), s0);
                            let w1 = _mm256_mul_ps(
                                _mm256_sub_ps(cvt8(_mm_srli_si128(nib, 8)), _mm256_set1_ps(8.0)),
                                s1,
                            );
                            for row in 0..mr {
                                let av = _mm256_set1_ps(*a.add((r + row) * k + block * 32 + kk));
                                acc[row][0] = _mm256_fmadd_ps(av, w0, acc[row][0]);
                                acc[row][1] = _mm256_fmadd_ps(av, w1, acc[row][1]);
                            }
                        }
                    }
                    for row in 0..mr {
                        _mm256_storeu_ps(c.add((r + row) * n + p * 16), acc[row][0]);
                        _mm256_storeu_ps(c.add((r + row) * n + p * 16 + 8), acc[row][1]);
                    }
                    r += mr;
                }
            }
        }
    }

    pub fn gemm_q4(a: &[f32], m: usize, packed: &[u8], n: usize, k: usize, c: &mut [f32]) {
        // Single-threaded tile over row blocks, parallelized by caller
        // through voice_isolator_core::kernels::parallel_chunks.
        let aptr = a.as_ptr() as usize;
        let pptr = packed.as_ptr() as usize;
        let cptr = c.as_mut_ptr() as usize;
        voice_isolator_core::kernels::parallel_chunks(16, |chunk| {
            let rows_per = m.div_ceil(16);
            let start = chunk * rows_per;
            if start >= m {
                return;
            }
            let rows = rows_per.min(m - start);
            // SAFETY: row blocks partition c; a and packed are shared.
            unsafe {
                tile(
                    (aptr as *const f32).add(start * k),
                    rows,
                    pptr as *const u8,
                    n,
                    k,
                    (cptr as *mut f32).add(start * n),
                )
            };
        });
    }
}

pub fn bench_q4() {
    #[cfg(target_arch = "x86_64")]
    {
        let (m, k, n) = (36846usize, 512usize, 2048usize);
        let a = fill(m * k, 1);
        let w = fill(n * k, 2);
        let packed = q4bench::pack_q4(&w, n, k);
        let mut c = vec![0f32; m * n];
        q4bench::gemm_q4(&a, m, &packed, n, k, &mut c);
        let t = Instant::now();
        let reps = 3;
        for _ in 0..reps {
            q4bench::gemm_q4(&a, m, &packed, n, k, &mut c);
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        println!(
            "GEMM-Q4 direct m={m} k={k} n={n}: {:.3}s {:.1} GFLOPS checksum={:.3}",
            dt,
            2.0 * m as f64 * k as f64 * n as f64 / dt / 1e9,
            c.iter().step_by(9973).sum::<f32>()
        );
    }
}
