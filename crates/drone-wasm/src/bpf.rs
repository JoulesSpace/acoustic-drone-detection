//! Per-frame blade-pass fundamental via the Harmonic Product Spectrum, plus a
//! short running median over frames.
//!
//! `drone-freq` has a stronger multi-cue estimator, but it is a host crate (it
//! depends on the std bench harness), so this is a self-contained take on its
//! HPS cue over a single [`drone_dsp::Spectrum`]: for each candidate `f` in
//! 50-400 Hz on a quarter-bin grid, sum the log-magnitude at `f, 2f, ..., 5f`
//! (floored 60 dB under the peak), take the best candidate, prefer its
//! sub-octave when that scores almost as well, and refine with a parabola. A
//! running median over the last frames removes the odd remaining slip.

use drone_dsp::{hz_to_bin, Spectrum, FRAME_SIZE, NUM_BINS};

/// Lower edge of the blade-pass search band, in Hz (as in `drone-freq`).
pub const F0_MIN_HZ: f32 = 50.0;
/// Upper edge of the blade-pass search band, in Hz.
pub const F0_MAX_HZ: f32 = 400.0;
/// Harmonics folded into the product.
const N_HARMONICS: usize = 5;
/// Candidate grid steps per FFT bin. At 15.6 Hz per bin, integer-bin HPS puts
/// the 5th harmonic of a 150 Hz tone two bins off; a finer grid fixes that.
const GRID: usize = 4;
/// Log-magnitude slack (sum over the product terms) within which the
/// sub-octave candidate wins: about one harmonic 20 dB weaker.
const OCTAVE_SLACK: f32 = 2.3;
/// Frames in the running median window (~0.5 s at a 32 ms hop).
pub const HISTORY: usize = 16;
/// Per-frame prominence below which the frame is treated as having no pitch.
const MIN_PROMINENCE: f32 = 0.35;
/// Grid points covering the search band, with one spare on each side.
const MAX_GRID: usize = NUM_BINS * GRID / N_HARMONICS + 2;

/// HPS fundamental for one spectrum: `(f0_hz, prominence in [0, 1])`.
pub fn hps_f0(spec: &Spectrum, sr: u32) -> Option<(f32, f32)> {
    let lo = hz_to_bin(F0_MIN_HZ, sr).max(1) * GRID;
    let hi = (hz_to_bin(F0_MAX_HZ, sr) * GRID).min((NUM_BINS - 2) * GRID / N_HARMONICS);
    if hi <= lo + 2 {
        return None;
    }
    // Floor the magnitudes 60 dB under the strongest in-range bin, so one
    // missing harmonic costs a bounded penalty instead of the log of the
    // noise floor.
    let top = spec[lo / GRID..=hi * N_HARMONICS / GRID + 1]
        .iter()
        .fold(0.0_f32, |a, &b| a.max(b));
    let floor = top * 1e-3 + 1e-9;
    // Magnitude at a fractional bin: the larger of its two neighbours, which
    // the Hann main lobe (+-2 bins) always covers.
    let at = |x: f32| {
        let i = x as usize;
        spec[i].max(spec[(i + 1).min(NUM_BINS - 1)])
    };

    let mut hps = [0.0_f32; MAX_GRID];
    for (g, slot) in hps.iter_mut().enumerate().take(hi + 2).skip(lo - 1) {
        let c = g as f32 / GRID as f32;
        let mut acc = 0.0;
        for h in 1..=N_HARMONICS {
            acc += (at(c * h as f32) + floor).ln();
        }
        *slot = acc;
    }
    let argmax = |a: usize, b: usize| (a..=b).fold(a, |m, g| if hps[g] > hps[m] { g } else { m });
    let mut best = argmax(lo, hi);
    // Octave check: HPS favours 2*f0 when the fundamental itself is weak,
    // because every product term at 2*f0 lands on a strong harmonic.
    if best / 2 > lo {
        let sub = argmax(best / 2 - 1, (best / 2 + 1).min(hi));
        if hps[sub] >= hps[best] - OCTAVE_SLACK {
            best = sub;
        }
    }
    // Prominence of the peak over the band mean, relative to the band spread.
    let band = &hps[lo..=hi];
    let mean = band.iter().sum::<f32>() / band.len() as f32;
    let spread = band
        .iter()
        .map(|v| (v - mean).abs())
        .fold(0.0_f32, f32::max)
        .max(1e-6);
    let prominence = ((hps[best] - mean) / spread).clamp(0.0, 1.0);

    let (a, b, c) = (hps[best - 1], hps[best], hps[best + 1]);
    let denom = a - 2.0 * b + c;
    let delta = if denom.abs() > 1e-12 {
        (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let bin = (best as f32 + delta) / GRID as f32;
    Some((bin * sr as f32 / FRAME_SIZE as f32, prominence))
}

/// Running median of recent per-frame estimates.
#[derive(Debug, Clone)]
pub struct BpfTracker {
    hist: [f32; HISTORY],
    len: usize,
    next: usize,
}

impl Default for BpfTracker {
    fn default() -> Self {
        Self {
            hist: [f32::NAN; HISTORY],
            len: 0,
            next: 0,
        }
    }
}

impl BpfTracker {
    /// Record one frame's estimate (`None` or a weak peak counts as no pitch).
    pub fn push(&mut self, est: Option<(f32, f32)>) {
        let v = match est {
            Some((f0, p)) if p >= MIN_PROMINENCE && f0.is_finite() => f0,
            _ => f32::NAN,
        };
        self.hist[self.next] = v;
        self.next = (self.next + 1) % HISTORY;
        self.len = (self.len + 1).min(HISTORY);
    }

    /// Median of the valid estimates once at least half the window has one,
    /// else `NaN`.
    pub fn estimate(&self) -> f32 {
        let mut vals = [0.0_f32; HISTORY];
        let mut n = 0;
        for &v in self.hist[..self.len].iter() {
            if v.is_finite() {
                vals[n] = v;
                n += 1;
            }
        }
        if n == 0 || n * 2 < HISTORY {
            return f32::NAN;
        }
        let vals = &mut vals[..n];
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[n / 2]
    }

    /// Forget all history.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use drone_dsp::{hann_in_place, magnitude_spectrum, Frame};

    const SR: u32 = 16_000;

    /// Harmonics 1..=8 at `1/h`, with the fundamental scaled by `fund_gain`.
    fn spectrum(f0: f32, fund_gain: f32) -> Spectrum {
        let mut frame: Frame = [0.0; FRAME_SIZE];
        for (i, s) in frame.iter_mut().enumerate() {
            let t = i as f32 / SR as f32;
            for h in 1..=8 {
                let g = if h == 1 { fund_gain } else { 1.0 / h as f32 };
                *s += g * (2.0 * core::f32::consts::PI * f0 * h as f32 * t).sin();
            }
        }
        hann_in_place(&mut frame);
        magnitude_spectrum(&mut frame)
    }

    #[test]
    fn finds_the_fundamental() {
        for f0 in [90.0_f32, 140.0, 190.0, 260.0] {
            let (est, p) = hps_f0(&spectrum(f0, 1.0), SR).unwrap();
            assert!((est - f0).abs() < 4.0, "f0 {f0} est {est}");
            assert!(p > 0.5, "prominence {p}");
        }
    }

    #[test]
    fn weak_fundamental_does_not_slip_an_octave_up() {
        // Fundamental 20 dB under the second harmonic: plain HPS says 300 Hz.
        let (est, _) = hps_f0(&spectrum(150.0, 0.05), SR).unwrap();
        assert!((est - 150.0).abs() < 8.0, "est {est}");
    }

    #[test]
    fn tracker_needs_half_a_window_and_takes_the_median() {
        let mut t = BpfTracker::default();
        for _ in 0..HISTORY / 2 - 1 {
            t.push(Some((200.0, 0.9)));
        }
        assert!(t.estimate().is_nan());
        t.push(Some((400.0, 0.9))); // one octave slip
        assert_eq!(t.estimate(), 200.0);
        for _ in 0..HISTORY {
            t.push(None);
        }
        assert!(t.estimate().is_nan());
    }
}
