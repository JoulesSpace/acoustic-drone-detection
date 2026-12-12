//! Mixing: ambient noise at a target SNR and a random microphone EQ.
//!
//! Ambient noise is generated (white or pink) or cut from a caller-supplied
//! background recording, **independently per microphone** (different noise
//! or a different random excerpt per channel), so it does not masquerade as
//! a coherent source broadside to the array. Real diffuse noise has a
//! frequency-dependent coherence between close mics that this ignores.
//!
//! The SNR is defined as the ratio of mean-square target signal to mean-square
//! ambient noise, both averaged over all microphones and the whole clip, and
//! measured **after** the microphone EQ (so the label describes what is in the
//! file).
//!
//! The optional microphone EQ ([`MicEq`]) is a random low shelf, high shelf
//! and one peaking band, the same for every channel (identical capsules), a
//! cheap stand-in for microphone frequency-response variation.

use alloc::vec::Vec;

use libm::{pow, sqrt};

use crate::dsp::{mean_square, Biquad, PinkNoise};
use crate::rng::Rng;

/// Ambient noise source.
#[derive(Debug, Clone, Copy)]
pub enum Ambient<'a> {
    White,
    Pink,
    /// A mono background recording at the clip's sample rate; each mic gets a
    /// random excerpt (looped if shorter than the clip).
    Recording(&'a [f32]),
}

/// Random microphone EQ.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct MicEq {
    pub low_shelf_hz: f64,
    pub low_shelf_db: f64,
    pub high_shelf_hz: f64,
    pub high_shelf_db: f64,
    pub peak_hz: f64,
    pub peak_db: f64,
    pub peak_q: f64,
}

impl MicEq {
    /// Random EQ within +-`max_db`.
    pub fn randomize(max_db: f64, seed: u64) -> Self {
        let mut r = Rng::stream(seed, 0xe9);
        Self {
            low_shelf_hz: r.log_uniform(80.0, 400.0),
            low_shelf_db: r.uniform(-max_db, max_db),
            high_shelf_hz: r.log_uniform(2000.0, 6000.0),
            high_shelf_db: r.uniform(-max_db, max_db),
            peak_hz: r.log_uniform(300.0, 5000.0),
            peak_db: r.uniform(-max_db, max_db),
            peak_q: r.uniform(0.5, 3.0),
        }
    }

    /// Apply to one channel in place.
    pub fn apply(&self, x: &mut [f32], fs: f64) {
        Biquad::low_shelf(fs, self.low_shelf_hz, self.low_shelf_db).run(x);
        Biquad::high_shelf(fs, self.high_shelf_hz.min(0.4 * fs), self.high_shelf_db).run(x);
        Biquad::peaking(fs, self.peak_hz.min(0.4 * fs), self.peak_q, self.peak_db).run(x);
    }
}

/// One ambient channel of `n` samples.
pub fn ambient_channel(amb: Ambient<'_>, n: usize, fs: f64, rng: &mut Rng) -> Vec<f32> {
    match amb {
        Ambient::White => (0..n).map(|_| rng.gaussian() as f32).collect(),
        Ambient::Pink => {
            let mut p = PinkNoise::new(fs, 10.0);
            (0..n).map(|_| p.next(rng) as f32).collect()
        }
        Ambient::Recording(rec) => {
            if rec.is_empty() {
                return alloc::vec![0.0; n];
            }
            let start = (rng.next_u64() % rec.len() as u64) as usize;
            (0..n).map(|i| rec[(start + i) % rec.len()]).collect()
        }
    }
}

/// Result of [`mix_at_snr`].
#[derive(Debug, Clone)]
pub struct Mixed {
    /// Signal plus scaled noise, per mic.
    pub audio: Vec<Vec<f32>>,
    /// The (EQ'd) target signal component, per mic.
    pub signal: Vec<Vec<f32>>,
    /// The (EQ'd, scaled) noise component, per mic.
    pub noise: Vec<Vec<f32>>,
    /// Achieved SNR (dB), from the components.
    pub snr_db: f64,
}

/// Add independent ambient noise to `signal` (one vector per mic) so that
/// the SNR after `eq` equals `snr_db`. If the signal is silent, the noise is
/// left at unit RMS and the SNR is `-inf`.
pub fn mix_at_snr(
    signal: &[Vec<f32>],
    ambient: Ambient<'_>,
    snr_db: f64,
    eq: Option<&MicEq>,
    fs: f64,
    seed: u64,
) -> Mixed {
    let n = signal.first().map_or(0, |s| s.len());
    let mut sig: Vec<Vec<f32>> = signal.to_vec();
    let mut noise: Vec<Vec<f32>> = (0..signal.len())
        .map(|m| {
            let mut r = Rng::stream(seed, 0xa3b + m as u64);
            ambient_channel(ambient, n, fs, &mut r)
        })
        .collect();
    if let Some(eq) = eq {
        for ch in sig.iter_mut().chain(noise.iter_mut()) {
            eq.apply(ch, fs);
        }
    }
    let ps = sig.iter().map(|c| mean_square(c)).sum::<f64>() / sig.len().max(1) as f64;
    let pn = noise.iter().map(|c| mean_square(c)).sum::<f64>() / noise.len().max(1) as f64;
    let g = if ps > 0.0 && pn > 0.0 {
        sqrt(ps / (pn * pow(10.0, snr_db / 10.0)))
    } else if pn > 0.0 {
        1.0 / sqrt(pn)
    } else {
        0.0
    };
    for ch in noise.iter_mut() {
        ch.iter_mut().for_each(|v| *v = (*v as f64 * g) as f32);
    }
    let pn2 = noise.iter().map(|c| mean_square(c)).sum::<f64>() / noise.len().max(1) as f64;
    let snr = if ps > 0.0 && pn2 > 0.0 {
        10.0 * libm::log10(ps / pn2)
    } else {
        f64::NEG_INFINITY
    };
    let audio = sig
        .iter()
        .zip(&noise)
        .map(|(s, w)| s.iter().zip(w).map(|(a, b)| a + b).collect())
        .collect();
    Mixed {
        audio,
        signal: sig,
        noise,
        snr_db: snr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(n: usize, f: f64, fs: f64) -> Vec<f32> {
        (0..n)
            .map(|i| libm::sin(2.0 * core::f64::consts::PI * f * i as f64 / fs) as f32)
            .collect()
    }

    #[test]
    fn mixing_hits_requested_snr_measured_from_the_output() {
        let fs = 16_000.0;
        let sig = alloc::vec![tone(32_000, 300.0, fs), tone(32_000, 300.0, fs)];
        let rec: Vec<f32> = (0..5000)
            .map(|i| libm::sin(i as f64 * 0.01) as f32 * 0.3)
            .collect();
        for (k, amb) in [Ambient::White, Ambient::Pink, Ambient::Recording(&rec)]
            .into_iter()
            .enumerate()
        {
            for &snr in &[-10.0, 0.0, 12.5] {
                let eq = MicEq::randomize(6.0, k as u64);
                let m = mix_at_snr(&sig, amb, snr, Some(&eq), fs, 42 + k as u64);
                // Re-measure from the mixture: noise = audio - signal.
                let (mut ps, mut pn) = (0.0, 0.0);
                for (a, s) in m.audio.iter().zip(&m.signal) {
                    ps += mean_square(s);
                    let resid: Vec<f32> = a.iter().zip(s).map(|(x, y)| x - y).collect();
                    pn += mean_square(&resid);
                }
                let got = 10.0 * libm::log10(ps / pn);
                assert!((got - snr).abs() < 0.5, "{k}: snr {got} vs {snr}");
            }
        }
    }

    #[test]
    fn noise_is_independent_per_mic() {
        let sig = alloc::vec![alloc::vec![0.0f32; 16_000]; 2];
        let m = mix_at_snr(&sig, Ambient::White, 0.0, None, 16_000.0, 1);
        let c: f64 = m.noise[0]
            .iter()
            .zip(&m.noise[1])
            .map(|(a, b)| (a * b) as f64)
            .sum::<f64>()
            / 16_000.0;
        assert!(c.abs() < 0.05, "correlation {c}");
    }
}
