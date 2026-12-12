//! Measurement helpers used by the physics tests (and handy for callers who
//! want to sanity-check generated audio): windowed single-frequency DFT,
//! a radix-2 FFT, Welch power spectra, band power, tone-peak search and a
//! cross-correlation lag estimator. `no_std`, all math via `libm`.

use alloc::vec;
use alloc::vec::Vec;

use libm::{cos, log10, sin, sqrt};

const TAU: f64 = 2.0 * core::f64::consts::PI;

fn hann(n: usize, len: usize) -> f64 {
    0.5 - 0.5 * cos(TAU * n as f64 / len as f64)
}

/// Amplitude of a sinusoid at `f` Hz in `x` (Hann-windowed DFT at one
/// frequency, corrected for the window's coherent gain). Exact for a
/// stationary tone well inside the record.
pub fn tone_amplitude(x: &[f32], fs: f64, f: f64) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let w = TAU * f / fs;
    let (mut re, mut im, mut wsum) = (0.0, 0.0, 0.0);
    // Rotate a phasor instead of calling sin/cos per sample.
    let (cw, sw) = (cos(w), sin(w));
    let (mut c, mut s) = (1.0, 0.0);
    for (i, &v) in x.iter().enumerate() {
        let h = hann(i, n);
        re += h * v as f64 * c;
        im -= h * v as f64 * s;
        wsum += h;
        let c2 = c * cw - s * sw;
        s = s * cw + c * sw;
        c = c2;
        if i % 1024 == 1023 {
            // Renormalise the phasor against rounding drift.
            let a = i as f64 + 1.0;
            c = cos(w * a);
            s = sin(w * a);
        }
    }
    2.0 * sqrt(re * re + im * im) / wsum
}

/// Frequency of the strongest spectral component in `[lo, hi]`: a scan of
/// [`tone_amplitude`] on a `step`-Hz grid, refined by a parabola through the
/// peak and its neighbours.
pub fn tone_peak(x: &[f32], fs: f64, lo: f64, hi: f64, step: f64) -> f64 {
    let n = ((hi - lo) / step) as usize + 1;
    let amps: Vec<f64> = (0..n)
        .map(|i| tone_amplitude(x, fs, lo + i as f64 * step))
        .collect();
    let mut best = 0;
    for i in 1..n {
        if amps[i] > amps[best] {
            best = i;
        }
    }
    let mut f = lo + best as f64 * step;
    if best > 0 && best + 1 < n {
        let (a, b, c) = (amps[best - 1], amps[best], amps[best + 1]);
        let den = a - 2.0 * b + c;
        if libm::fabs(den) > 1e-30 {
            f += 0.5 * (a - c) / den * step;
        }
    }
    f
}

/// In-place iterative radix-2 complex FFT (`re.len()` must be a power of two).
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -TAU / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = (cos(ang * k as f64), sin(ang * k as f64));
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// Welch power spectral density (Hann, 50 % overlap), one-sided, in power per
/// bin such that the sum over bins equals the mean square of `x`. Returns
/// `nfft / 2 + 1` bins spaced `fs / nfft`.
pub fn welch_psd(x: &[f32], nfft: usize) -> Vec<f64> {
    let mut acc = vec![0.0; nfft / 2 + 1];
    let w: Vec<f64> = (0..nfft).map(|i| hann(i, nfft)).collect();
    let wpow: f64 = w.iter().map(|v| v * v).sum();
    let mut segs = 0;
    let mut start = 0;
    while start + nfft <= x.len() {
        let mut re: Vec<f64> = (0..nfft).map(|i| x[start + i] as f64 * w[i]).collect();
        let mut im = vec![0.0; nfft];
        fft(&mut re, &mut im);
        for (k, a) in acc.iter_mut().enumerate() {
            let p = re[k] * re[k] + im[k] * im[k];
            let one_sided = if k == 0 || k == nfft / 2 { 1.0 } else { 2.0 };
            *a += one_sided * p / (wpow * nfft as f64);
        }
        segs += 1;
        start += nfft / 2;
    }
    if segs > 0 {
        for a in acc.iter_mut() {
            *a /= segs as f64;
        }
    }
    acc
}

/// Mean-square power of `x` in `[lo, hi]` Hz (Welch, 4096-point segments).
pub fn band_power(x: &[f32], fs: f64, lo: f64, hi: f64) -> f64 {
    let nfft = 4096.min(x.len().next_power_of_two() / 2).max(64);
    let psd = welch_psd(x, nfft);
    let df = fs / nfft as f64;
    psd.iter()
        .enumerate()
        .filter(|(k, _)| {
            let f = *k as f64 * df;
            f >= lo && f <= hi
        })
        .map(|(_, p)| p)
        .sum()
}

/// `10 log10` of a power ratio.
pub fn db(p: f64) -> f64 {
    10.0 * log10(p.max(1e-300))
}

/// Lag (in samples, fractional) that maximises the cross-correlation
/// `sum_n a[n] b[n + lag]`, searched over `-max_lag..=max_lag` and refined by
/// a parabola. A positive value means `b` lags `a`.
pub fn xcorr_lag(a: &[f32], b: &[f32], max_lag: usize) -> f64 {
    let n = a.len().min(b.len());
    let ml = max_lag as i64;
    let corr = |lag: i64| -> f64 {
        let mut s = 0.0;
        for i in 0..n as i64 {
            let j = i + lag;
            if j >= 0 && j < n as i64 {
                s += a[i as usize] as f64 * b[j as usize] as f64;
            }
        }
        s
    };
    let vals: Vec<f64> = (-ml..=ml).map(corr).collect();
    let mut best = 0;
    for i in 1..vals.len() {
        if vals[i] > vals[best] {
            best = i;
        }
    }
    let mut lag = best as f64 - ml as f64;
    if best > 0 && best + 1 < vals.len() {
        let (x0, x1, x2) = (vals[best - 1], vals[best], vals[best + 1]);
        let den = x0 - 2.0 * x1 + x2;
        if libm::fabs(den) > 1e-30 {
            lag += 0.5 * (x0 - x2) / den;
        }
    }
    lag
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_amplitude_and_peak_are_exact_on_a_clean_tone() {
        let fs = 16_000.0;
        let x: Vec<f32> = (0..16_000)
            .map(|n| (0.3 * sin(TAU * 1234.5 * n as f64 / fs)) as f32)
            .collect();
        assert!((tone_amplitude(&x, fs, 1234.5) - 0.3).abs() < 1e-4);
        let f = tone_peak(&x, fs, 1200.0, 1300.0, 0.25);
        assert!((f - 1234.5).abs() < 0.02, "{f}");
    }

    #[test]
    fn welch_sums_to_mean_square() {
        let x: Vec<f32> = (0..8192).map(|n| sin(n as f64 * 0.37) as f32).collect();
        let total: f64 = welch_psd(&x, 1024).iter().sum();
        assert!((total - 0.5).abs() < 0.01, "{total}");
    }
}
