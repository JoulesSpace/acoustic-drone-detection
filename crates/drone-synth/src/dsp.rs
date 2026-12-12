//! Small DSP building blocks, written from the textbook definitions.
//!
//! - [`Biquad`]: second-order IIR sections with the bilinear-transform designs
//!   of R. Bristow-Johnson's "Audio EQ Cookbook" (low-pass, high-pass,
//!   band-pass, peaking, shelving).
//! - [`OnePole`]: first-order low-pass, `y += (1 - a)(x - y)`, `a = exp(-2 pi fc / fs)`.
//! - [`Ou`]: Ornstein-Uhlenbeck process with the exact discretisation
//!   `x[n+1] = a x[n] + sigma sqrt(1 - a^2) w[n]`, `a = exp(-dt / tau)`, whose
//!   stationary standard deviation is exactly `sigma`.
//! - [`PinkNoise`]: approximately 1/f noise as a sum of octave-spaced
//!   first-order low-passed white noises (a sum of Lorentzian spectra with
//!   log-spaced corners and weights `1/sqrt(fc)` approximates `1/f` between the
//!   first and last corner).
//! - [`FracDelay`]: band-limited fractional-delay interpolation with a
//!   Kaiser-windowed sinc kernel (tabulated, linear interpolation between
//!   table phases, each phase normalised to unit DC gain).
//! - [`Complex`]: the few complex operations the ground-impedance model needs.

use alloc::vec;
use alloc::vec::Vec;

use libm::{cos, exp, floor, sin, sqrt};

use crate::rng::Rng;

const TAU: f64 = 2.0 * core::f64::consts::PI;

/// Second-order IIR section (direct form I).
#[derive(Debug, Clone)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn from_coeffs(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn w0_alpha(fs: f64, fc: f64, q: f64) -> (f64, f64, f64) {
        let fc = fc.clamp(1.0, 0.49 * fs);
        let w0 = TAU * fc / fs;
        let (s, c) = (sin(w0), cos(w0));
        (s / (2.0 * q.max(1e-3)), c, s)
    }

    /// Low-pass (cookbook LPF).
    pub fn lowpass(fs: f64, fc: f64, q: f64) -> Self {
        let (alpha, c, _) = Self::w0_alpha(fs, fc, q);
        Self::from_coeffs(
            (1.0 - c) / 2.0,
            1.0 - c,
            (1.0 - c) / 2.0,
            1.0 + alpha,
            -2.0 * c,
            1.0 - alpha,
        )
    }

    /// High-pass (cookbook HPF).
    pub fn highpass(fs: f64, fc: f64, q: f64) -> Self {
        let (alpha, c, _) = Self::w0_alpha(fs, fc, q);
        Self::from_coeffs(
            (1.0 + c) / 2.0,
            -(1.0 + c),
            (1.0 + c) / 2.0,
            1.0 + alpha,
            -2.0 * c,
            1.0 - alpha,
        )
    }

    /// Band-pass with 0 dB peak gain (cookbook BPF, constant peak).
    pub fn bandpass(fs: f64, fc: f64, q: f64) -> Self {
        let (alpha, c, _) = Self::w0_alpha(fs, fc, q);
        Self::from_coeffs(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Peaking EQ with `gain_db` at `fc`.
    pub fn peaking(fs: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        let a = libm::pow(10.0, gain_db / 40.0);
        let (alpha, c, _) = Self::w0_alpha(fs, fc, q);
        Self::from_coeffs(
            1.0 + alpha * a,
            -2.0 * c,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * c,
            1.0 - alpha / a,
        )
    }

    fn shelf(fs: f64, fc: f64, gain_db: f64, high: bool) -> Self {
        let a = libm::pow(10.0, gain_db / 40.0);
        // Shelf slope S = 1: alpha = sin(w0)/2 * sqrt(2).
        let (_, c, s) = Self::w0_alpha(fs, fc, 0.707);
        let alpha = s / 2.0 * core::f64::consts::SQRT_2;
        let k = 2.0 * sqrt(a) * alpha;
        if high {
            Self::from_coeffs(
                a * ((a + 1.0) + (a - 1.0) * c + k),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
                a * ((a + 1.0) + (a - 1.0) * c - k),
                (a + 1.0) - (a - 1.0) * c + k,
                2.0 * ((a - 1.0) - (a + 1.0) * c),
                (a + 1.0) - (a - 1.0) * c - k,
            )
        } else {
            Self::from_coeffs(
                a * ((a + 1.0) - (a - 1.0) * c + k),
                2.0 * a * ((a - 1.0) - (a + 1.0) * c),
                a * ((a + 1.0) - (a - 1.0) * c - k),
                (a + 1.0) + (a - 1.0) * c + k,
                -2.0 * ((a - 1.0) + (a + 1.0) * c),
                (a + 1.0) + (a - 1.0) * c - k,
            )
        }
    }

    /// Low shelf with `gain_db` below `fc`.
    pub fn low_shelf(fs: f64, fc: f64, gain_db: f64) -> Self {
        Self::shelf(fs, fc, gain_db, false)
    }

    /// High shelf with `gain_db` above `fc`.
    pub fn high_shelf(fs: f64, fc: f64, gain_db: f64) -> Self {
        Self::shelf(fs, fc, gain_db, true)
    }

    /// Filter one sample.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Filter a buffer in place.
    pub fn run(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            *s = self.process(*s as f64) as f32;
        }
    }
}

/// First-order low-pass.
#[derive(Debug, Clone)]
pub struct OnePole {
    a: f64,
    y: f64,
}

impl OnePole {
    /// Low-pass with corner `fc` (Hz) at sample rate `fs`.
    pub fn new(fs: f64, fc: f64) -> Self {
        Self {
            a: exp(-TAU * fc / fs),
            y: 0.0,
        }
    }

    /// Filter one sample.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.y += (1.0 - self.a) * (x - self.y);
        self.y
    }
}

/// Ornstein-Uhlenbeck process (exact discretisation, starts stationary).
#[derive(Debug, Clone)]
pub struct Ou {
    a: f64,
    k: f64,
    x: f64,
}

impl Ou {
    /// Process with stationary standard deviation `sigma` and time constant
    /// `tau_s`, sampled every `dt_s`. The first value is drawn from the
    /// stationary distribution, so there is no warm-up transient.
    pub fn new(sigma: f64, tau_s: f64, dt_s: f64, rng: &mut Rng) -> Self {
        let a = exp(-dt_s / tau_s.max(1e-9));
        Self {
            a,
            k: sigma * sqrt((1.0 - a * a).max(0.0)),
            x: sigma * rng.gaussian(),
        }
    }

    /// Current value, then advance one step.
    #[inline]
    pub fn next(&mut self, rng: &mut Rng) -> f64 {
        let v = self.x;
        self.x = self.a * self.x + self.k * rng.gaussian();
        v
    }
}

/// Approximately pink (1/f) noise from octave-spaced first-order low-passes.
#[derive(Debug, Clone)]
pub struct PinkNoise {
    poles: Vec<(OnePole, f64)>,
}

impl PinkNoise {
    /// Pink noise covering roughly `f_lo .. fs/2`.
    pub fn new(fs: f64, f_lo: f64) -> Self {
        let mut poles = Vec::new();
        let mut fc = f_lo.max(0.1);
        while fc < 0.5 * fs {
            // Lorentzian DC level proportional to 1/fc gives 1/f in between.
            poles.push((OnePole::new(fs, fc), 1.0 / sqrt(fc)));
            fc *= 2.0;
        }
        // A one-pole low-pass of unit-variance white noise has DC gain 1, so
        // branch k contributes w_k^2 / (1 + (f/fc_k)^2) = (1/fc_k) / (1 + (f/fc_k)^2),
        // and the sum over octave-spaced fc_k behaves as 1/f in between.
        Self { poles }
    }

    /// Next sample (unnormalised; callers scale to a measured power).
    #[inline]
    pub fn next(&mut self, rng: &mut Rng) -> f64 {
        let mut acc = 0.0;
        for (p, w) in self.poles.iter_mut() {
            acc += *w * p.process(rng.gaussian());
        }
        acc
    }
}

/// Mean square of a buffer.
pub fn mean_square(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64
}

/// Scale a buffer to the given RMS (no-op on silence).
pub fn normalize_rms(x: &mut [f32], rms: f64) {
    let ms = mean_square(x);
    if ms > 0.0 {
        let g = rms / sqrt(ms);
        for v in x.iter_mut() {
            *v = (*v as f64 * g) as f32;
        }
    }
}

/// Band-limited fractional-delay interpolator (Kaiser-windowed sinc).
#[derive(Debug, Clone)]
pub struct FracDelay {
    /// Taps on each side of the interpolation point.
    half: usize,
    /// Number of tabulated phases in `[0, 1]`.
    phases: usize,
    /// `(phases + 1) * 2 * half` kernel values, row-major by phase.
    table: Vec<f64>,
}

/// Zeroth-order modified Bessel function of the first kind (power series).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

impl Default for FracDelay {
    fn default() -> Self {
        Self::new(16, 512, 8.0)
    }
}

impl FracDelay {
    /// Kernel with `half` taps per side, `phases` table rows and Kaiser `beta`.
    pub fn new(half: usize, phases: usize, beta: f64) -> Self {
        let taps = 2 * half;
        let mut table = vec![0.0; (phases + 1) * taps];
        let i0b = bessel_i0(beta);
        for p in 0..=phases {
            let mu = p as f64 / phases as f64;
            let row = &mut table[p * taps..(p + 1) * taps];
            for (j, v) in row.iter_mut().enumerate() {
                // Sample offset k runs from -(half-1) to +half; the kernel is
                // evaluated at t = k - mu (distance from the read point).
                let k = j as f64 - (half as f64 - 1.0);
                let t = k - mu;
                let sinc = if libm::fabs(t) < 1e-12 {
                    1.0
                } else {
                    sin(core::f64::consts::PI * t) / (core::f64::consts::PI * t)
                };
                let u = t / half as f64;
                let w = if libm::fabs(u) >= 1.0 {
                    0.0
                } else {
                    bessel_i0(beta * sqrt(1.0 - u * u)) / i0b
                };
                *v = sinc * w;
            }
            let s: f64 = row.iter().sum();
            for v in row.iter_mut() {
                *v /= s;
            }
        }
        Self {
            half,
            phases,
            table,
        }
    }

    /// Taps on each side; reads need this many valid samples around `x`.
    pub fn half(&self) -> usize {
        self.half
    }

    /// Value of the band-limited signal `buf` at fractional index `x`
    /// (samples outside the buffer count as zero).
    pub fn interp(&self, buf: &[f32], x: f64) -> f64 {
        let xf = floor(x);
        let i = xf as i64;
        let mu = x - xf;
        let pf = mu * self.phases as f64;
        let p = (floor(pf) as usize).min(self.phases - 1);
        let frac = pf - p as f64;
        let taps = 2 * self.half;
        let r0 = &self.table[p * taps..(p + 1) * taps];
        let r1 = &self.table[(p + 1) * taps..(p + 2) * taps];
        let start = i - (self.half as i64 - 1);
        let n = buf.len() as i64;
        let mut acc = 0.0;
        if start >= 0 && start + taps as i64 <= n {
            let s = &buf[start as usize..start as usize + taps];
            for j in 0..taps {
                let g = r0[j] + frac * (r1[j] - r0[j]);
                acc += g * s[j] as f64;
            }
        } else {
            for j in 0..taps {
                let idx = start + j as i64;
                if idx >= 0 && idx < n {
                    let g = r0[j] + frac * (r1[j] - r0[j]);
                    acc += g * buf[idx as usize] as f64;
                }
            }
        }
        acc
    }
}

/// Minimal complex number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

// Plain methods instead of operator traits keep call sites explicit and
// avoid importing `core::ops` everywhere.
#[allow(clippy::should_implement_trait)]
impl Complex {
    pub const ONE: Complex = Complex { re: 1.0, im: 0.0 };

    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }

    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    pub fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    pub fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }

    pub fn abs(self) -> f64 {
        sqrt(self.re * self.re + self.im * self.im)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::tone_amplitude;

    #[test]
    fn ou_has_requested_std() {
        let mut rng = Rng::new(3);
        let mut ou = Ou::new(0.05, 0.01, 1e-3, &mut rng);
        let n = 200_000;
        let xs: Vec<f64> = (0..n).map(|_| ou.next(&mut rng)).collect();
        let m = xs.iter().sum::<f64>() / n as f64;
        let sd = libm::sqrt(xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n as f64);
        assert!((sd - 0.05).abs() < 0.003, "sd {sd}");
    }

    #[test]
    fn pink_noise_falls_about_3db_per_octave() {
        let fs = 16_000.0;
        let mut rng = Rng::new(9);
        let mut p = PinkNoise::new(fs, 20.0);
        let x: Vec<f32> = (0..1 << 17).map(|_| p.next(&mut rng) as f32).collect();
        let band = |lo: f64, hi: f64| crate::analysis::band_power(&x, fs, lo, hi);
        // Equal-width bands one octave apart: pink power density halves.
        let p1 = band(400.0, 600.0) / 200.0;
        let p2 = band(800.0, 1200.0) / 400.0;
        let db = 10.0 * libm::log10(p1 / p2);
        assert!((db - 3.0).abs() < 1.0, "octave slope {db} dB");
    }

    #[test]
    fn frac_delay_is_flat_and_exact_on_tones() {
        let fs = 16_000.0;
        let fd = FracDelay::default();
        for &f in &[100.0, 1000.0, 5000.0, 6400.0] {
            let x: Vec<f32> = (0..4096)
                .map(|n| libm::sin(TAU * f * n as f64 / fs) as f32)
                .collect();
            // Read the signal half a sample late everywhere.
            let y: Vec<f32> = (64..4000)
                .map(|n| fd.interp(&x, n as f64 + 0.5) as f32)
                .collect();
            let want: Vec<f32> = (64..4000)
                .map(|n| libm::sin(TAU * f * (n as f64 + 0.5) / fs) as f32)
                .collect();
            let err = y
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 0.02, "{f} Hz: max error {err}");
            let a = tone_amplitude(&y, fs, f);
            assert!((20.0 * a.log10()).abs() < 0.1, "{f} Hz: gain {a}");
        }
    }

    #[test]
    fn rbj_bandpass_peaks_at_centre() {
        let fs = 16_000.0;
        let gain = |f: f64| {
            let mut bq = Biquad::bandpass(fs, 1000.0, 2.0);
            let y: Vec<f32> = (0..16_000)
                .map(|n| bq.process(libm::sin(TAU * f * n as f64 / fs)) as f32)
                .collect();
            tone_amplitude(&y[4000..], fs, f)
        };
        assert!((gain(1000.0) - 1.0).abs() < 0.01);
        assert!(gain(250.0) < 0.2 && gain(4000.0) < 0.2);
    }
}
