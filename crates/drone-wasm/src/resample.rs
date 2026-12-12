//! Streaming windowed-sinc resampler (browser rate, e.g. 44.1/48 kHz, to 16 kHz).
//!
//! The browser hands audio over in small blocks (128 samples per AudioWorklet
//! quantum), so the resampler keeps a short history and emits every output
//! sample whose full filter support has arrived. The kernel is a Blackman
//! windowed sinc whose cutoff sits at 95% of the lower Nyquist (7.6 kHz for a
//! 16 kHz output), so content above it is attenuated before decimation instead
//! of aliasing down. The transition band is kept narrow because the detector's
//! flatness and entropy features see the whole 0-8 kHz spectrum: a wide roll-off
//! would tilt broadband noise and raise its drone score.

use core::f64::consts::PI;

/// Half-width of the kernel in units of the *lower* rate's samples. Sixteen
/// zero-crossings per side costs ~100 MACs per output sample at 48 kHz in,
/// about 1.6 M multiply-adds per second: negligible in wasm.
const ZERO_CROSSINGS: f64 = 16.0;

/// Cutoff as a fraction of the lower Nyquist.
const CUTOFF: f64 = 0.95;

/// Streaming resampler from `in_rate` to `out_rate`.
#[derive(Debug, Clone)]
pub struct Resampler {
    /// Input samples per output sample.
    step: f64,
    /// Normalised cutoff relative to the input Nyquist, in `(0, 1]`.
    fc: f64,
    /// Kernel half-width in input samples.
    half: usize,
    /// Pending input (with `half` samples of history at the front).
    buf: Vec<f32>,
    /// Position of the next output sample, in input samples from `buf[0]`.
    pos: f64,
    /// Same rate in and out: pass through untouched.
    passthrough: bool,
}

impl Resampler {
    /// Create a resampler. Rates must be positive.
    pub fn new(in_rate: f64, out_rate: f64) -> Self {
        let in_rate = in_rate.max(1.0);
        let out_rate = out_rate.max(1.0);
        let step = in_rate / out_rate;
        let fc = CUTOFF * (out_rate / in_rate).min(1.0);
        let half = (ZERO_CROSSINGS / fc).ceil() as usize;
        Self {
            step,
            fc,
            half,
            buf: vec![0.0; half],
            pos: half as f64,
            passthrough: (in_rate - out_rate).abs() < 1e-6,
        }
    }

    /// Feed input samples; resampled output is appended to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.passthrough {
            out.extend_from_slice(input);
            return;
        }
        self.buf.extend_from_slice(input);
        let half = self.half as isize;
        while (self.pos.floor() as isize) + half < self.buf.len() as isize {
            let centre = self.pos.floor() as isize;
            let frac = self.pos - centre as f64;
            let mut acc = 0.0_f64;
            let mut norm = 0.0_f64;
            for k in (1 - half)..=half {
                let d = k as f64 - frac;
                let w = self.kernel(d);
                acc += w * self.buf[(centre + k) as usize] as f64;
                norm += w;
            }
            out.push(if norm.abs() > 1e-12 {
                (acc / norm) as f32
            } else {
                0.0
            });
            self.pos += self.step;
        }
        // Drop consumed input, keeping `half` samples of history.
        let keep_from = (self.pos.floor() as usize).saturating_sub(self.half);
        if keep_from > 0 {
            self.buf.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
    }

    /// Windowed-sinc tap at distance `d` input samples from the output instant.
    fn kernel(&self, d: f64) -> f64 {
        let half = self.half as f64;
        if d.abs() >= half {
            return 0.0;
        }
        let x = PI * self.fc * d;
        let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
        // Blackman window over [-half, half].
        let t = (d + half) / (2.0 * half);
        let win = 0.42 - 0.5 * (2.0 * PI * t).cos() + 0.08 * (4.0 * PI * t).cos();
        sinc * win
    }

    /// Clear history, as if just constructed.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.buf.resize(self.half, 0.0);
        self.pos = self.half as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f64, rate: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / rate).sin() as f32)
            .collect()
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    }

    #[test]
    fn output_length_tracks_rate_ratio_across_blocks() {
        let mut r = Resampler::new(48_000.0, 16_000.0);
        let input = tone(300.0, 48_000.0, 48_000);
        let mut out = Vec::new();
        for block in input.chunks(128) {
            r.process(block, &mut out);
        }
        // One second in => ~16000 out, minus the kernel's look-ahead.
        assert!((15_950..=16_000).contains(&out.len()), "len {}", out.len());
    }

    #[test]
    fn in_band_tone_survives_and_out_of_band_tone_is_rejected() {
        for in_rate in [44_100.0, 48_000.0] {
            let mut pass = Resampler::new(in_rate, 16_000.0);
            let mut stop = Resampler::new(in_rate, 16_000.0);
            let mut a = Vec::new();
            let mut b = Vec::new();
            pass.process(&tone(500.0, in_rate, 44_100), &mut a);
            stop.process(&tone(12_000.0, in_rate, 44_100), &mut b);
            let a_rms = rms(&a[200..]);
            let b_rms = rms(&b[200..]);
            assert!(
                (a_rms - core::f64::consts::FRAC_1_SQRT_2).abs() < 0.02,
                "pass rms {a_rms}"
            );
            assert!(b_rms < 0.01, "12 kHz should not alias in, rms {b_rms}");
        }
    }

    #[test]
    fn block_size_does_not_change_the_output() {
        let input = tone(700.0, 44_100.0, 10_000);
        let mut one = Resampler::new(44_100.0, 16_000.0);
        let mut many = Resampler::new(44_100.0, 16_000.0);
        let mut a = Vec::new();
        let mut b = Vec::new();
        one.process(&input, &mut a);
        for block in input.chunks(37) {
            many.process(block, &mut b);
        }
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6);
        }
    }

    #[test]
    fn same_rate_is_passthrough() {
        let mut r = Resampler::new(16_000.0, 16_000.0);
        let mut out = Vec::new();
        r.process(&[0.1, 0.2, 0.3], &mut out);
        assert_eq!(out, vec![0.1, 0.2, 0.3]);
    }
}
