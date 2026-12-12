//! Hard negatives: procedural non-drone sounds that share the drone's
//! surface features (harmonic stacks, steady low-frequency tones), so that a
//! detector which only learned "harmonic = drone" gets them wrong.
//!
//! - **Fan** (ceiling / industrial): a single rotor with 3-7 blades at a
//!   constant speed, almost no RPM wobble, plus weak mains hum. Built from the
//!   same [`RotorConfig`] machinery as the drone, so only the dynamics and
//!   rotor count differ.
//! - **Pump / motor hum**: mains-locked hum (twice mains and its harmonics)
//!   plus the shaft and impeller-vane tones of an induction motor running at
//!   `(1 - slip) * 60 * mains / pole_pairs` RPM.
//! - **Combustion engine** ([`EngineConfig`]): a four-stroke engine fires each
//!   cylinder once per two crank revolutions, so the firing frequency is
//!   `rpm / 60 * cylinders / 2`. The radiated sound is a stack of engine
//!   orders (multiples of `rpm / 120`), strongest at multiples of the firing
//!   order, with weaker half-orders from cylinder-to-cylinder variation, plus
//!   low-passed broadband exhaust noise pulsed at the firing rate. RPM follows
//!   an idle / rev profile (motorbike, car) or is governed (lawnmower,
//!   generator).
//! - **Wind on the microphone** ([`WindConfig`]): low-frequency turbulent
//!   rumble with gusts, generated at each microphone independently (wind
//!   noise is incoherent across separated capsules), not propagated.

use alloc::vec;
use alloc::vec::Vec;

use libm::{cos, exp, pow, sqrt};

use crate::dsp::{mean_square, normalize_rms, Biquad, Ou, PinkNoise};
use crate::rng::Rng;
use crate::scene::Vec3;
use crate::source::{hump, rpm_stats, Emitter, MainsHum, RenderedSource, RotorConfig};

const TAU: f64 = 2.0 * core::f64::consts::PI;

/// Ceiling or industrial fan.
pub fn fan(seed: u64) -> RotorConfig {
    let mut r = Rng::stream(seed, 0xfa4);
    let blades = r.int(3, 7) as u32;
    // Ceiling fans turn slowly, industrial and cooling fans fast: target a
    // blade-pass frequency in the same 30-350 Hz range as drones.
    let bpf = r.log_uniform(30.0, 350.0);
    RotorConfig {
        n_rotors: 1,
        blades,
        arm_m: 0.0,
        rpm: bpf * 60.0 / blades as f64,
        rotor_offsets: vec![0.0],
        manoeuvre_split: 0.0,
        common_wander_frac: 0.0,
        common_wander_tau_s: 5.0,
        wander_frac: r.uniform(0.0, 0.002),
        wander_tau_s: r.uniform(2.0, 10.0),
        jitter_frac: r.uniform(0.0, 0.0008),
        jitter_hz: r.uniform(2.0, 10.0),
        flat_harmonics: r.int(1, 3) as u32,
        plateau_db: r.uniform(-20.0, -8.0),
        rolloff_hz: r.uniform(800.0, 3000.0),
        rolloff_db_per_oct: r.uniform(12.0, 30.0),
        harmonic_jitter_db: r.uniform(0.5, 3.0),
        shaft_order_db: r.uniform(-30.0, -10.0),
        am_depth: r.uniform(0.0, 0.15),
        motor: None,
        broadband_db: r.uniform(-6.0, 6.0),
        broadband_lo_hz: r.uniform(200.0, 600.0),
        broadband_hi_hz: r.uniform(2000.0, 6000.0),
        bpf_mod_depth: r.uniform(0.0, 0.3),
        bpf_mod_peak_deg: 0.0,
        bpf_mod_width_deg: 90.0,
        mains: Some(MainsHum {
            mains_hz: if r.chance(0.5) { 50.0 } else { 60.0 },
            level_db: r.uniform(-30.0, -10.0),
            harmonics: 8,
        }),
    }
}

/// Pump or other induction-motor machine with strong mains hum.
pub fn pump(seed: u64) -> RotorConfig {
    let mut r = Rng::stream(seed, 0x9a3);
    let mains = if r.chance(0.5) { 50.0 } else { 60.0 };
    let pole_pairs = r.int(1, 2) as f64;
    let slip = r.uniform(0.01, 0.05);
    let rpm = (1.0 - slip) * 60.0 * mains / pole_pairs;
    RotorConfig {
        n_rotors: 1,
        blades: r.int(5, 7) as u32,
        arm_m: 0.0,
        rpm,
        rotor_offsets: vec![0.0],
        manoeuvre_split: 0.0,
        common_wander_frac: 0.0,
        common_wander_tau_s: 5.0,
        wander_frac: r.uniform(0.0, 0.001),
        wander_tau_s: 5.0,
        jitter_frac: r.uniform(0.0, 0.0005),
        jitter_hz: 5.0,
        flat_harmonics: r.int(1, 2) as u32,
        plateau_db: r.uniform(-20.0, -10.0),
        rolloff_hz: r.uniform(1000.0, 3000.0),
        rolloff_db_per_oct: r.uniform(12.0, 24.0),
        harmonic_jitter_db: r.uniform(0.5, 3.0),
        shaft_order_db: r.uniform(-15.0, -3.0),
        am_depth: r.uniform(0.0, 0.1),
        motor: None,
        broadband_db: r.uniform(-15.0, 0.0),
        broadband_lo_hz: r.uniform(200.0, 500.0),
        broadband_hi_hz: r.uniform(2000.0, 5000.0),
        bpf_mod_depth: 0.0,
        bpf_mod_peak_deg: 0.0,
        bpf_mod_width_deg: 90.0,
        mains: Some(MainsHum {
            mains_hz: mains,
            level_db: r.uniform(-3.0, 9.0),
            harmonics: 10,
        }),
    }
}

/// Kind of combustion engine (sets cylinders and RPM behaviour).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
#[cfg_attr(feature = "std", serde(rename_all = "snake_case"))]
pub enum EngineKind {
    Motorbike,
    Car,
    Lawnmower,
    Generator,
}

/// One rev event: RPM rises from idle to `peak_rpm` and back with
/// raised-cosine ramps.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct RevEvent {
    pub start_s: f64,
    pub rise_s: f64,
    pub hold_s: f64,
    pub fall_s: f64,
    pub peak_rpm: f64,
}

impl RevEvent {
    /// Fraction (0..1) of the way from idle to peak at time `t`.
    fn shape(&self, t: f64) -> f64 {
        let ramp = |x: f64| 0.5 - 0.5 * cos(core::f64::consts::PI * x.clamp(0.0, 1.0));
        let t = t - self.start_s;
        if t <= 0.0 {
            0.0
        } else if t < self.rise_s {
            ramp(t / self.rise_s)
        } else if t < self.rise_s + self.hold_s {
            1.0
        } else {
            1.0 - ramp((t - self.rise_s - self.hold_s) / self.fall_s.max(1e-3))
        }
    }
}

/// Four-stroke combustion engine.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct EngineConfig {
    pub kind: EngineKind,
    pub cylinders: u32,
    /// Idle (or governed) crank speed.
    pub idle_rpm: f64,
    /// Rev events (empty for governed engines).
    pub revs: Vec<RevEvent>,
    /// Slow RPM wander (fraction std) and its time constant.
    pub wander_frac: f64,
    pub wander_tau_s: f64,
    /// Level slope of the firing-order harmonics (dB per firing harmonic).
    pub firing_slope_db: f64,
    /// Level of non-firing engine orders relative to the firing order (dB).
    pub imbalance_db: f64,
    /// Exhaust broadband level relative to the tonal RMS (dB) and its
    /// low-pass corner.
    pub broadband_db: f64,
    pub broadband_hi_hz: f64,
}

impl EngineConfig {
    /// Firing frequency at crank speed `rpm`: `rpm / 60 * cylinders / 2`.
    pub fn firing_hz(&self, rpm: f64) -> f64 {
        rpm / 60.0 * self.cylinders as f64 / 2.0
    }

    /// Crank speed at time `t`.
    pub fn rpm_at(&self, t: f64) -> f64 {
        let mut rpm = self.idle_rpm;
        for e in &self.revs {
            rpm += (e.peak_rpm - self.idle_rpm) * e.shape(t);
        }
        rpm
    }

    /// Randomised engine of the given kind, with rev events placed inside a
    /// clip of `seconds`.
    pub fn randomize(kind: EngineKind, seconds: f64, seed: u64) -> Self {
        let mut r = Rng::stream(seed, 0xe41);
        let (cylinders, idle, peak_max, governed) = match kind {
            EngineKind::Motorbike => (
                [1u32, 2, 4][r.weighted(&[0.3, 0.5, 0.2])],
                r.uniform(1000.0, 1600.0),
                r.uniform(4000.0, 9000.0),
                false,
            ),
            EngineKind::Car => (
                [3u32, 4, 6][r.weighted(&[0.15, 0.7, 0.15])],
                r.uniform(650.0, 950.0),
                r.uniform(2000.0, 4500.0),
                false,
            ),
            EngineKind::Lawnmower => (1, r.uniform(2700.0, 3500.0), 0.0, true),
            EngineKind::Generator => {
                let rpm = if r.chance(0.5) { 3000.0 } else { 3600.0 };
                ([1u32, 2][r.weighted(&[0.6, 0.4])], rpm, 0.0, true)
            }
        };
        let mut revs = Vec::new();
        if !governed {
            let n = r.int(0, 2);
            for _ in 0..n {
                let rise = r.uniform(0.15, 0.8);
                revs.push(RevEvent {
                    start_s: r.uniform(-0.5, seconds),
                    rise_s: rise,
                    hold_s: r.uniform(0.0, 0.6),
                    fall_s: r.uniform(0.3, 1.2),
                    peak_rpm: r.uniform(idle * 1.5, peak_max.max(idle * 1.6)),
                });
            }
        }
        Self {
            kind,
            cylinders,
            idle_rpm: idle,
            revs,
            wander_frac: if governed {
                r.uniform(0.002, 0.01)
            } else {
                r.uniform(0.005, 0.03)
            },
            wander_tau_s: r.uniform(0.3, 2.0),
            firing_slope_db: r.uniform(-4.0, -1.0),
            imbalance_db: r.uniform(-20.0, -6.0),
            broadband_db: r.uniform(-12.0, 0.0),
            broadband_hi_hz: r.uniform(800.0, 3000.0),
        }
    }
}

/// Render a combustion engine as a single emitter (the exhaust).
pub fn render_engine(
    cfg: &EngineConfig,
    sample_rate: u32,
    t0: f64,
    n: usize,
    seed: u64,
) -> RenderedSource {
    let fs = sample_rate as f64;
    let dt = 1.0 / fs;
    let mut r = Rng::stream(seed, 0xe42);
    let mut wander = Ou::new(cfg.wander_frac, cfg.wander_tau_s, dt, &mut r);
    let track: Vec<f64> = (0..n)
        .map(|k| cfg.rpm_at(t0 + k as f64 * dt) * (1.0 + wander.next(&mut r)))
        .collect();
    let rpm_max = track.iter().copied().fold(1.0, f64::max);
    // Engine orders are multiples of the cycle frequency rpm/120.
    let n_orders = ((0.45 * fs / (rpm_max / 120.0)) as usize).clamp(1, 4000);
    let cyl = cfg.cylinders.max(1) as usize;
    let mut amp = vec![0.0; n_orders + 1];
    let mut cpsi = vec![0.0; n_orders + 1];
    let mut spsi = vec![0.0; n_orders + 1];
    for k in 1..=n_orders {
        let firing_h = k as f64 / cyl as f64;
        let mut db = cfg.firing_slope_db * (firing_h - 1.0).max(0.0);
        if k % cyl != 0 {
            db += cfg.imbalance_db;
        }
        db += 1.5 * r.gaussian();
        amp[k] = pow(10.0, db / 20.0);
        let psi = r.uniform(0.0, TAU);
        cpsi[k] = cos(psi);
        spsi[k] = libm::sin(psi);
    }
    let mut tonal = vec![0.0f32; n];
    let mut firing_env = vec![0.0f32; n];
    let mut phi = r.unit();
    for k in 0..n {
        let (c1, s1) = (cos(TAU * phi), libm::sin(TAU * phi));
        let (mut c, mut s) = (c1, s1);
        let mut acc = 0.0;
        for o in 1..=n_orders {
            acc += amp[o] * (c * cpsi[o] - s * spsi[o]);
            if o == cyl {
                // Pulse train envelope at the firing rate.
                firing_env[k] = (0.5 + 0.5 * c) as f32;
            }
            let c2 = c * c1 - s * s1;
            s = s * c1 + c * s1;
            c = c2;
        }
        tonal[k] = acc as f32;
        phi += track[k] / 120.0 * dt;
        phi -= libm::floor(phi);
    }
    let tonal_rms = sqrt(mean_square(&tonal));
    let mut rb = Rng::stream(seed, 0xe43);
    let mut pink = PinkNoise::new(fs, 20.0);
    let mut noise: Vec<f32> = (0..n).map(|_| pink.next(&mut rb) as f32).collect();
    hump(&mut noise, fs, 40.0, cfg.broadband_hi_hz);
    for (v, e) in noise.iter_mut().zip(&firing_env) {
        *v *= 0.3 + 1.4 * *e;
    }
    normalize_rms(&mut noise, tonal_rms * pow(10.0, cfg.broadband_db / 20.0));
    let signal = tonal.iter().zip(&noise).map(|(a, b)| a + b).collect();
    let mut out = RenderedSource {
        sample_rate,
        t0,
        emitters: vec![Emitter {
            offset: Vec3::ZERO,
            signal,
            am: None,
        }],
        stats: rpm_stats(&[track], cfg.cylinders as f64 / 120.0),
    };
    let ms = mean_square(&out.emitters[0].signal);
    if ms > 0.0 {
        let g = (1.0 / sqrt(ms)) as f32;
        out.emitters[0].signal.iter_mut().for_each(|v| *v *= g);
    }
    out
}

/// Wind noise on the microphone capsule.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct WindConfig {
    /// Low-pass corner of the rumble (Hz, 20-200).
    pub cutoff_hz: f64,
    /// Gust depth: standard deviation of the log-amplitude.
    pub gust_depth: f64,
    /// Gust time constant (s).
    pub gust_tau_s: f64,
}

impl WindConfig {
    pub fn randomize(seed: u64) -> Self {
        let mut r = Rng::stream(seed, 0x3149d);
        Self {
            cutoff_hz: r.log_uniform(20.0, 200.0),
            gust_depth: r.uniform(0.2, 1.0),
            gust_tau_s: r.uniform(0.2, 1.5),
        }
    }
}

/// Independent wind rumble per microphone, unit RMS per channel.
pub fn render_wind(
    cfg: &WindConfig,
    sample_rate: u32,
    n: usize,
    n_mics: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    let fs = sample_rate as f64;
    (0..n_mics)
        .map(|m| {
            let mut r = Rng::stream(seed, 0x3150 + m as u64);
            let mut pink = PinkNoise::new(fs, 2.0);
            let mut lp1 = Biquad::lowpass(fs, cfg.cutoff_hz, 0.707);
            let mut lp2 = Biquad::lowpass(fs, cfg.cutoff_hz * 1.5, 0.707);
            let mut hp = Biquad::highpass(fs, 5.0, 0.707);
            let mut gust = Ou::new(cfg.gust_depth, cfg.gust_tau_s, 1.0 / fs, &mut r);
            let mut x: Vec<f32> = (0..n)
                .map(|_| {
                    let v = hp.process(lp2.process(lp1.process(pink.next(&mut r))));
                    (v * exp(gust.next(&mut r))) as f32
                })
                .collect();
            normalize_rms(&mut x, 1.0);
            x
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{band_power, tone_amplitude, tone_peak};

    #[test]
    fn engine_peaks_at_the_firing_frequency() {
        for (cyl, rpm) in [(4u32, 1800.0), (2, 3000.0), (1, 3300.0)] {
            let cfg = EngineConfig {
                kind: EngineKind::Car,
                cylinders: cyl,
                idle_rpm: rpm,
                revs: Vec::new(),
                wander_frac: 0.0,
                wander_tau_s: 1.0,
                firing_slope_db: -3.0,
                imbalance_db: -12.0,
                broadband_db: -10.0,
                broadband_hi_hz: 1500.0,
            };
            let src = render_engine(&cfg, 16_000, 0.0, 32_000, 3);
            let fire = cfg.firing_hz(rpm);
            let x = &src.emitters[0].signal;
            // Search well below and above, excluding the next firing harmonic.
            let f = tone_peak(x, 16_000.0, 0.3 * fire, 1.5 * fire, 0.25);
            assert!((f - fire).abs() < 0.5, "{cyl} cyl {rpm} rpm: {f} vs {fire}");
            assert!((src.stats.fundamental_hz_mean - fire).abs() < 1e-6);
            // The half-order (cycle frequency) is much weaker than firing.
            if cyl > 1 {
                assert!(
                    tone_amplitude(x, 16_000.0, rpm / 120.0)
                        < 0.5 * tone_amplitude(x, 16_000.0, fire)
                );
            }
        }
    }

    #[test]
    fn rev_profile_raises_rpm_smoothly() {
        let cfg = EngineConfig {
            revs: vec![RevEvent {
                start_s: 0.2,
                rise_s: 0.5,
                hold_s: 0.3,
                fall_s: 0.5,
                peak_rpm: 5000.0,
            }],
            ..EngineConfig::randomize(EngineKind::Motorbike, 2.0, 1)
        };
        assert_eq!(cfg.rpm_at(0.0), cfg.idle_rpm);
        assert!((cfg.rpm_at(0.8) - 5000.0).abs() < 1e-9);
        assert!((cfg.rpm_at(0.45) - 0.5 * (5000.0 + cfg.idle_rpm)).abs() < 1e-6);
    }

    #[test]
    fn fan_is_steady_and_pump_has_mains_hum() {
        let f = fan(4);
        assert_eq!(f.n_rotors, 1);
        assert!(f.wander_frac <= 0.002 && f.jitter_frac <= 0.0008);
        let p = pump(5);
        let mains = p.mains.as_ref().unwrap().mains_hz;
        let src = crate::source::render_source(
            &crate::source::SourceKind::Rotor(p),
            16_000,
            0.0,
            32_000,
            5,
        );
        let x = &src.emitters[0].signal;
        // Twice mains is the leading hum component.
        assert!(tone_amplitude(x, 16_000.0, 2.0 * mains) > 0.05);
    }

    #[test]
    fn wind_is_low_frequency_and_independent_per_mic() {
        let cfg = WindConfig {
            cutoff_hz: 60.0,
            gust_depth: 0.5,
            gust_tau_s: 0.5,
        };
        let w = render_wind(&cfg, 16_000, 32_000, 2, 9);
        let lo = band_power(&w[0], 16_000.0, 0.0, 200.0);
        let hi = band_power(&w[0], 16_000.0, 1000.0, 8000.0);
        assert!(lo > 100.0 * hi, "lo {lo} hi {hi}");
        let c: f64 = w[0]
            .iter()
            .zip(&w[1])
            .map(|(a, b)| (a * b) as f64)
            .sum::<f64>()
            / 32_000.0;
        assert!(c.abs() < 0.2, "inter-mic correlation {c}");
    }
}
