//! Radix-2 FFT and the STFT / iSTFT pair the model was trained with:
//! Hann window (periodic), center padding, reflect pad for long clips
//! and zero pad for short ones, matching the upstream PyTorch calls.

/// In-place iterative FFT. `re`/`im` have power-of-two length.
/// Forward uses the -2*pi*i exponent, inverse the conjugate and 1/n.
pub fn fft(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2;
    while len <= n {
        let ang = sign * 2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (ang.cos() as f32, ang.sin() as f32);
        for start in (0..n).step_by(len) {
            let (mut cwr, mut cwi) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let a = start + k;
                let b = a + len / 2;
                let tr = re[b] * cwr - im[b] * cwi;
                let ti = re[b] * cwi + im[b] * cwr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let next_r = cwr * wr - cwi * wi;
                cwi = cwr * wi + cwi * wr;
                cwr = next_r;
            }
        }
        len <<= 1;
    }
    if inverse {
        let scale = 1.0 / n as f32;
        for v in re.iter_mut().chain(im.iter_mut()) {
            *v *= scale;
        }
    }
}

/// Periodic Hann window, as torch.hann_window(n_fft) defaults to.
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos() as f32)
        .collect()
}

/// Number of STFT frames for `samples` with center padding.
pub fn frame_count(samples: usize, hop: usize) -> usize {
    1 + samples / hop
}

/// STFT of mono audio. Returns interleaved complex spectra
/// [frames, bins, 2] with bins = n_fft/2 + 1.
pub fn stft(audio: &[f32], n_fft: usize, hop: usize, window: &[f32]) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let frames = frame_count(audio.len(), hop);
    let pad = n_fft / 2;
    let reflect = audio.len() > pad;
    let sample = |idx: isize| -> f32 {
        let n = audio.len() as isize;
        if (0..n).contains(&idx) {
            audio[idx as usize]
        } else if reflect {
            // Mirror without repeating the endpoint, like torch reflect.
            let period = 2 * (n - 1);
            let mut m = idx.rem_euclid(period);
            if m >= n {
                m = period - m;
            }
            audio[m as usize]
        } else {
            0.0
        }
    };
    let mut out = vec![0.0f32; frames * bins * 2];
    crate::kernels::parallel_rows(&mut out, bins * 2, |chunk, first| {
        let count = chunk.len() / (bins * 2);
        let mut re = vec![0.0f32; n_fft];
        let mut im = vec![0.0f32; n_fft];
        for ti in 0..count {
            let t = first + ti;
            let start = t as isize * hop as isize - pad as isize;
            for i in 0..n_fft {
                re[i] = sample(start + i as isize) * window[i];
                im[i] = 0.0;
            }
            fft(&mut re, &mut im, false);
            for b in 0..bins {
                chunk[(ti * bins + b) * 2] = re[b];
                chunk[(ti * bins + b) * 2 + 1] = im[b];
            }
        }
    });
    out
}

/// Inverse STFT of interleaved spectra [frames, bins, 2], producing
/// exactly `length` samples (center padding removed).
pub fn istft(spec: &[f32], frames: usize, n_fft: usize, hop: usize, window: &[f32], length: usize) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let pad = n_fft / 2;
    let total = (frames - 1) * hop + n_fft;
    // Inverse FFTs in parallel into per-frame buffers, then a
    // serial overlap-add (cheap next to the transforms).
    let mut frame_out = vec![0.0f32; frames * n_fft];
    crate::kernels::parallel_rows(&mut frame_out, n_fft, |chunk, first| {
        let count = chunk.len() / n_fft;
        let mut re = vec![0.0f32; n_fft];
        let mut im = vec![0.0f32; n_fft];
        for ti in 0..count {
            let t = first + ti;
            for b in 0..bins {
                re[b] = spec[(t * bins + b) * 2];
                im[b] = spec[(t * bins + b) * 2 + 1];
            }
            for b in 1..bins - 1 {
                re[n_fft - b] = re[b];
                im[n_fft - b] = -im[b];
            }
            fft(&mut re, &mut im, true);
            for i in 0..n_fft {
                chunk[ti * n_fft + i] = re[i] * window[i];
            }
        }
    });
    let mut acc = vec![0.0f32; total];
    let mut envelope = vec![0.0f32; total];
    for t in 0..frames {
        let start = t * hop;
        for i in 0..n_fft {
            acc[start + i] += frame_out[t * n_fft + i];
            envelope[start + i] += window[i] * window[i];
        }
    }
    let mut out = vec![0.0f32; length];
    for (i, v) in out.iter_mut().enumerate() {
        let idx = pad + i;
        if idx < total && envelope[idx] > 1e-11 {
            *v = acc[idx] / envelope[idx];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 / 48000.0;
                0.6 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 1234.0 * t).sin()
            })
            .collect()
    }

    #[test]
    fn fft_roundtrip() {
        let mut re: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut im = vec![0.0f32; 256];
        let orig = re.clone();
        fft(&mut re, &mut im, false);
        fft(&mut re, &mut im, true);
        for (a, b) in re.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn stft_istft_roundtrip() {
        for n in [48000usize, 12345, 800, 100] {
            let x = signal(n);
            let window = hann_window(2048);
            let spec = stft(&x, 2048, 480, &window);
            let frames = frame_count(n, 480);
            assert_eq!(spec.len(), frames * 1025 * 2);
            let y = istft(&spec, frames, 2048, 480, &window, n);
            let max_err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "n={n} max_err={max_err}");
        }
    }
}
