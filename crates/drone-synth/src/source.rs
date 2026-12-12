//! Source models: what each emitter radiates, as a function of emission time.
//!
//! A [`RenderedSource`] is a set of [`Emitter`]s, each fixed in the source's
//! body frame (a multirotor has one per rotor), with a signal sampled on a
//! uniform emission-time grid starting at `t0`. The propagation stage reads
//! each emitter along its own retarded time, so rotors are summed coherently
//! with their own path delays.
//!
//! ## Multirotor model ([`RotorConfig`])
//!
//! Per rotor `i`, the shaft speed (RPM) is
//!
//! `rpm_i(t) = rpm * (1 + o_i) * (1 - s x_i / 2) * (1 + w_c(t) + w_i(t) + j_i(t))`
//!
//! with a fixed per-rotor offset `o_i` (a few percent, from rotor-to-rotor
//! thrust-coefficient spread), a front/rear manoeuvre split `s` (`x_i` the
//! rotor's body-frame front coordinate in `[-1, 1]`; rear rotors spin faster
//! when pitching forward, up to 20-25 % in forward flight), a shared slow
//! wander `w_c` and an independent per-rotor wander `w_i` (Ornstein-Uhlenbeck
//! processes), and an independent jitter `j_i` (pink noise, low-passed at
//! `jitter_hz`, scaled to `jitter_frac` standard deviation). Jitter size and
//! bandwidth are not published, so they are randomised and exposed.
//!
//! The shaft phase `phi_i` (cycles) is integrated from the instantaneous
//! frequency, so there are no clicks. The rotor radiates a bank of shaft
//! orders `cos(2 pi n phi_i + psi_n)`, `n = 1..N` below Nyquist, with random
//! phases. Orders that are multiples of the blade count are the blade-pass
//! harmonics: the first `flat_harmonics` (default 4) at roughly equal level,
//! later ones on a plateau `plateau_db` (7-13 dB) lower, rolling off above
//! `rolloff_hz` (around 6 kHz) at `rolloff_db_per_oct`. Other orders (blade
//! imbalance) are weak. Each rotor's profile gets its own small random level
//! deviation. The tonal part is amplitude-modulated at shaft rate.
//!
//! Motor electrical tones sit at shaft orders `k * pole_pairs`, weighted by
//! two fixed resonances (around 1.2 kHz and 4.5-5.5 kHz) and scaled with
//! thrust (`(rpm / rpm_nominal)^thrust_exponent`). PWM switching tones above
//! 15 kHz are ignored.
//!
//! Broadband blade noise is seeded pink noise band-limited to a hump
//! (default 0.6-6 kHz) at a level comparable to the tones. Its BPF-modulated
//! part `n(t) cos(2 pi BPF t)` is kept as a separate signal ([`AmComponent`]):
//! the propagation stage scales it by a depth `m(angle)` that peaks about 15
//! degrees below the rotor plane, giving `n (1 + m cos(2 pi BPF t))` at the
//! receiver.
//!
//! Levels are relative; every rendered source is normalised to unit RMS (sum
//! of emitters, co-located) at 1 m.

use alloc::vec;
use alloc::vec::Vec;

use libm::{cos, log2, pow, sin, sqrt};

use crate::dsp::{mean_square, Biquad, OnePole, Ou, PinkNoise};
use crate::negatives::{render_engine, EngineConfig};
use crate::rng::Rng;
use crate::scene::Vec3;

const TAU: f64 = 2.0 * core::f64::consts::PI;

/// Directional, BPF-modulated broadband part of an emitter.
#[derive(Debug, Clone)]
pub struct AmComponent {
    /// `n(t) cos(2 pi BPF t)` on the emitter's time grid.
    pub signal: Vec<f32>,
    /// Peak modulation depth `m`.
    pub depth: f64,
    /// Angle below the rotor plane at which the depth peaks (deg).
    pub peak_below_deg: f64,
    /// Gaussian width of the depth versus angle (deg).
    pub width_deg: f64,
}

impl AmComponent {
    /// Modulation depth for a ray leaving `below_deg` below the rotor plane.
    pub fn depth_at(&self, below_deg: f64) -> f64 {
        let u = (below_deg - self.peak_below_deg) / self.width_deg.max(1e-6);
        self.depth * libm::exp(-u * u)
    }
}

/// One radiating point fixed in the body frame.
#[derive(Debug, Clone)]
pub struct Emitter {
    /// Body-frame offset from the source centre (m, `+x` = front).
    pub offset: Vec3,
    /// Omnidirectional signal on the emission-time grid.
    pub signal: Vec<f32>,
    /// Optional directional BPF-modulated part.
    pub am: Option<AmComponent>,
}

/// Summary statistics of the rendered source, for labels.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct SourceStats {
    /// Mean, standard deviation, min and max of the shaft or crank speed (RPM)
    /// over all rotors and the clip.
    pub rpm_mean: f64,
    pub rpm_std: f64,
    pub rpm_min: f64,
    pub rpm_max: f64,
    /// Mean RPM per rotor.
    pub rpm_per_rotor: Vec<f64>,
    /// Mean fundamental of the class's defining tone (blade-pass frequency for
    /// rotors, firing frequency for engines, the tone for a test tone), Hz.
    pub fundamental_hz_mean: f64,
}

/// A rendered source.
#[derive(Debug, Clone)]
pub struct RenderedSource {
    pub sample_rate: u32,
    /// Emission time (s) of sample 0.
    pub t0: f64,
    pub emitters: Vec<Emitter>,
    pub stats: SourceStats,
}

impl RenderedSource {
    /// Number of samples on the emission grid.
    pub fn len(&self) -> usize {
        self.emitters.first().map_or(0, |e| e.signal.len())
    }

    /// True if there are no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Zero every sample emitted before time `t` (a source that switches on
    /// at `t`; used for start-up tests).
    pub fn silence_before(&mut self, t: f64) {
        let fs = self.sample_rate as f64;
        let k = (((t - self.t0) * fs).max(0.0) as usize).min(self.len());
        for e in self.emitters.iter_mut() {
            e.signal[..k].iter_mut().for_each(|v| *v = 0.0);
            if let Some(am) = e.am.as_mut() {
                am.signal[..k].iter_mut().for_each(|v| *v = 0.0);
            }
        }
    }

    fn normalise(&mut self) {
        let n = self.len();
        let mut sum = vec![0.0f32; n];
        for e in &self.emitters {
            for (s, v) in sum.iter_mut().zip(&e.signal) {
                *s += *v;
            }
        }
        let ms = mean_square(&sum);
        if ms > 0.0 {
            let g = (1.0 / sqrt(ms)) as f32;
            for e in self.emitters.iter_mut() {
                e.signal.iter_mut().for_each(|v| *v *= g);
                if let Some(am) = e.am.as_mut() {
                    am.signal.iter_mut().for_each(|v| *v *= g);
                }
            }
        }
    }
}

/// Motor electrical tones.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct MotorTones {
    /// Pole pairs of the brushless motor (7 is typical).
    pub pole_pairs: u32,
    /// Level relative to the rotor's tonal RMS (dB).
    pub level_db: f64,
    /// Lower structural resonance (Hz, around 1.2 kHz).
    pub res_lo_hz: f64,
    /// Upper structural resonance (Hz, around 4.5-5.5 kHz).
    pub res_hi_hz: f64,
    /// Resonance quality factor.
    pub res_q: f64,
    /// Gain scales as `(rpm / rpm_nominal)^thrust_exponent`.
    pub thrust_exponent: f64,
}

impl MotorTones {
    fn weight(&self, f: f64) -> f64 {
        let peak = |fr: f64| {
            let x = self.res_q * (f / fr - fr / f);
            1.0 / (1.0 + x * x)
        };
        0.05 + peak(self.res_lo_hz) + peak(self.res_hi_hz)
    }
}

/// Mains-locked hum (AC motors, transformers).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct MainsHum {
    /// Mains frequency (50 or 60 Hz).
    pub mains_hz: f64,
    /// Level relative to the rotor's tonal RMS (dB).
    pub level_db: f64,
    /// Number of mains harmonics (even ones, led by twice mains, dominate).
    pub harmonics: u32,
}

/// Rotating-blade machine: multirotor drone, fan or pump (see module docs).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct RotorConfig {
    /// Number of rotors (drones 2-8; fans and pumps 1).
    pub n_rotors: usize,
    /// Blades per rotor (drones 2-3; fans 3-7; pump impeller vanes 5-7).
    pub blades: u32,
    /// Distance of each rotor hub from the body centre (m).
    pub arm_m: f64,
    /// Nominal shaft speed (RPM).
    pub rpm: f64,
    /// Fixed fractional RPM offset per rotor (length `n_rotors`).
    pub rotor_offsets: Vec<f64>,
    /// Front/rear fractional RPM split (0 in hover, up to ~0.25 in fast
    /// forward flight; rear rotors faster).
    pub manoeuvre_split: f64,
    /// Shared slow RPM wander: standard deviation (fraction) and time constant.
    pub common_wander_frac: f64,
    pub common_wander_tau_s: f64,
    /// Independent per-rotor slow wander.
    pub wander_frac: f64,
    pub wander_tau_s: f64,
    /// Independent per-rotor jitter: low-passed pink noise, std (fraction)
    /// and corner frequency (Hz).
    pub jitter_frac: f64,
    pub jitter_hz: f64,
    /// Blade-pass harmonics at roughly equal level before the plateau.
    pub flat_harmonics: u32,
    /// Level of later blade-pass harmonics relative to the first (dB, < 0).
    pub plateau_db: f64,
    /// Roll-off corner and slope of the harmonic stack.
    pub rolloff_hz: f64,
    pub rolloff_db_per_oct: f64,
    /// Per-rotor random level deviation of each harmonic (dB std).
    pub harmonic_jitter_db: f64,
    /// Level of non-blade shaft orders (imbalance), dB re the first BPF harmonic.
    pub shaft_order_db: f64,
    /// Shaft-rate amplitude modulation depth of the tonal part.
    pub am_depth: f64,
    /// Motor electrical tones (none for AC fans and pumps).
    pub motor: Option<MotorTones>,
    /// Broadband blade noise level relative to the tonal RMS (dB).
    pub broadband_db: f64,
    /// Broadband hump band edges (Hz).
    pub broadband_lo_hz: f64,
    pub broadband_hi_hz: f64,
    /// Peak BPF modulation depth of the broadband noise, its angle below the
    /// rotor plane and angular width (deg).
    pub bpf_mod_depth: f64,
    pub bpf_mod_peak_deg: f64,
    pub bpf_mod_width_deg: f64,
    /// Mains hum (fans, pumps).
    pub mains: Option<MainsHum>,
}

impl Default for RotorConfig {
    /// A Phantom-class quadcopter in hover: 2-blade rotors at about 5400 RPM
    /// (BPF about 180 Hz).
    fn default() -> Self {
        Self {
            n_rotors: 4,
            blades: 2,
            arm_m: 0.175,
            rpm: 5400.0,
            rotor_offsets: vec![0.012, -0.018, 0.025, -0.008],
            manoeuvre_split: 0.0,
            common_wander_frac: 0.01,
            common_wander_tau_s: 2.0,
            wander_frac: 0.015,
            wander_tau_s: 1.5,
            jitter_frac: 0.004,
            jitter_hz: 15.0,
            flat_harmonics: 4,
            plateau_db: -10.0,
            rolloff_hz: 6000.0,
            rolloff_db_per_oct: 12.0,
            harmonic_jitter_db: 2.0,
            shaft_order_db: -20.0,
            am_depth: 0.1,
            motor: Some(MotorTones {
                pole_pairs: 7,
                level_db: -18.0,
                res_lo_hz: 1200.0,
                res_hi_hz: 5000.0,
                res_q: 4.0,
                thrust_exponent: 2.0,
            }),
            broadband_db: -3.0,
            broadband_lo_hz: 600.0,
            broadband_hi_hz: 6000.0,
            bpf_mod_depth: 0.6,
            bpf_mod_peak_deg: 15.0,
            bpf_mod_width_deg: 25.0,
            mains: None,
        }
    }
}

impl RotorConfig {
    /// Domain-randomised multirotor over a wide design space: 2-8 rotors,
    /// 2-3 blades, blade-pass fundamentals log-uniform in 50-400 Hz (small
    /// racing quads to large lifters), hover or forward flight.
    pub fn randomize(seed: u64) -> Self {
        let mut r = Rng::stream(seed, 0xd20e);
        let n_rotors = [2usize, 3, 4, 6, 8][r.weighted(&[0.05, 0.07, 0.6, 0.18, 0.1])];
        let blades = if r.chance(0.75) { 2 } else { 3 };
        let bpf = r.log_uniform(50.0, 400.0);
        let rpm = bpf * 60.0 / blades as f64;
        // Bigger (slower) drones have longer arms.
        let arm_m = (0.06 + 0.35 * (400.0 / bpf - 1.0) / 7.0) * r.uniform(0.8, 1.25);
        let spread = r.uniform(0.005, 0.04);
        let rotor_offsets = (0..n_rotors)
            .map(|_| (spread * r.gaussian()).clamp(-0.1, 0.1))
            .collect();
        let manoeuvre_split = if r.chance(0.5) {
            0.0
        } else {
            r.uniform(0.0, 0.25)
        };
        Self {
            n_rotors,
            blades,
            arm_m,
            rpm,
            rotor_offsets,
            manoeuvre_split,
            common_wander_frac: r.uniform(0.0, 0.03),
            common_wander_tau_s: r.uniform(0.5, 4.0),
            wander_frac: r.uniform(0.005, 0.04),
            wander_tau_s: r.uniform(0.5, 4.0),
            jitter_frac: r.uniform(0.001, 0.009),
            jitter_hz: r.uniform(5.0, 30.0),
            flat_harmonics: r.int(3, 5) as u32,
            plateau_db: r.uniform(-13.0, -7.0),
            rolloff_hz: r.uniform(3000.0, 7000.0),
            rolloff_db_per_oct: r.uniform(6.0, 24.0),
            harmonic_jitter_db: r.uniform(0.5, 3.5),
            shaft_order_db: r.uniform(-30.0, -12.0),
            am_depth: r.uniform(0.0, 0.25),
            motor: Some(MotorTones {
                pole_pairs: r.int(6, 14) as u32,
                level_db: r.uniform(-30.0, -10.0),
                res_lo_hz: r.uniform(1000.0, 1400.0),
                res_hi_hz: r.uniform(4500.0, 5500.0),
                res_q: r.uniform(2.0, 8.0),
                thrust_exponent: 2.0,
            }),
            broadband_db: r.uniform(-9.0, 3.0),
            broadband_lo_hz: r.uniform(400.0, 900.0),
            broadband_hi_hz: r.uniform(4000.0, 7000.0),
            bpf_mod_depth: r.uniform(0.2, 0.9),
            bpf_mod_peak_deg: r.uniform(5.0, 25.0),
            bpf_mod_width_deg: r.uniform(15.0, 40.0),
            mains: None,
        }
    }

    /// Mean blade-pass frequency implied by the nominal RPM and offsets (Hz).
    pub fn nominal_bpf_hz(&self) -> f64 {
        self.rpm / 60.0 * self.blades as f64
    }

    /// Body-frame hub positions (X layout, front = `+x`).
    pub fn rotor_positions(&self) -> Vec<Vec3> {
        let n = self.n_rotors.max(1);
        if n == 1 {
            return vec![Vec3::ZERO];
        }
        (0..n)
            .map(|i| {
                let a = TAU * (i as f64 + 0.5) / n as f64;
                Vec3::new(self.arm_m * cos(a), self.arm_m * sin(a), 0.0)
            })
            .collect()
    }
}

/// What to render.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum SourceKind {
    /// Rotating-blade machine (drone, fan, pump).
    Rotor(RotorConfig),
    /// Combustion engine.
    Engine(EngineConfig),
    /// Calibration: a pure tone of unit amplitude.
    Tone { freq_hz: f64 },
    /// Calibration: white Gaussian noise.
    WhiteNoise,
}

/// Render `n` emission samples starting at emission time `t0`.
pub fn render_source(
    kind: &SourceKind,
    sample_rate: u32,
    t0: f64,
    n: usize,
    seed: u64,
) -> RenderedSource {
    let fs = sample_rate as f64;
    match kind {
        SourceKind::Rotor(cfg) => render_rotor(cfg, sample_rate, t0, n, seed),
        SourceKind::Engine(cfg) => render_engine(cfg, sample_rate, t0, n, seed),
        SourceKind::Tone { freq_hz } => {
            let signal = (0..n)
                .map(|i| cos(TAU * freq_hz * (t0 + i as f64 / fs)) as f32)
                .collect();
            RenderedSource {
                sample_rate,
                t0,
                emitters: vec![Emitter {
                    offset: Vec3::ZERO,
                    signal,
                    am: None,
                }],
                stats: SourceStats {
                    fundamental_hz_mean: *freq_hz,
                    ..Default::default()
                },
            }
        }
        SourceKind::WhiteNoise => {
            let mut r = Rng::stream(seed, 0x0415e);
            let signal = (0..n).map(|_| r.gaussian() as f32).collect();
            RenderedSource {
                sample_rate,
                t0,
                emitters: vec![Emitter {
                    offset: Vec3::ZERO,
                    signal,
                    am: None,
                }],
                stats: SourceStats::default(),
            }
        }
    }
}

/// Summary statistics over a set of RPM tracks.
pub(crate) fn rpm_stats(tracks: &[Vec<f64>], fundamental_per_rpm: f64) -> SourceStats {
    let mut all = 0usize;
    let (mut s, mut s2) = (0.0, 0.0);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut per = Vec::with_capacity(tracks.len());
    for t in tracks {
        let m = t.iter().sum::<f64>() / t.len().max(1) as f64;
        per.push(m);
        for &v in t {
            s += v;
            s2 += v * v;
            lo = lo.min(v);
            hi = hi.max(v);
            all += 1;
        }
    }
    let mean = s / all.max(1) as f64;
    SourceStats {
        rpm_mean: mean,
        rpm_std: sqrt((s2 / all.max(1) as f64 - mean * mean).max(0.0)),
        rpm_min: lo,
        rpm_max: hi,
        rpm_per_rotor: per,
        fundamental_hz_mean: mean * fundamental_per_rpm,
    }
}

/// Band-limit `x` to `[lo, hi]` with two cascaded second-order high-passes
/// and low-passes (a 4th-order hump).
pub(crate) fn hump(x: &mut [f32], fs: f64, lo: f64, hi: f64) {
    let hi = hi.min(0.45 * fs);
    let lo = lo.min(0.5 * hi);
    for _ in 0..2 {
        Biquad::highpass(fs, lo, 0.707).run(x);
        Biquad::lowpass(fs, hi, 0.707).run(x);
    }
}

fn render_rotor(
    cfg: &RotorConfig,
    sample_rate: u32,
    t0: f64,
    n: usize,
    seed: u64,
) -> RenderedSource {
    let fs = sample_rate as f64;
    let dt = 1.0 / fs;
    let positions = cfg.rotor_positions();
    let nr = positions.len();

    // RPM tracks.
    let mut rc = Rng::stream(seed, 1);
    let mut common = Ou::new(cfg.common_wander_frac, cfg.common_wander_tau_s, dt, &mut rc);
    let common_track: Vec<f64> = (0..n).map(|_| common.next(&mut rc)).collect();
    let mut tracks: Vec<Vec<f64>> = Vec::with_capacity(nr);
    for (i, p) in positions.iter().enumerate() {
        let mut r = Rng::stream(seed, 10 + i as u64);
        let mut wander = Ou::new(cfg.wander_frac, cfg.wander_tau_s, dt, &mut r);
        let mut pink = PinkNoise::new(fs, 0.5);
        let mut lp = OnePole::new(fs, cfg.jitter_hz);
        let mut jit: Vec<f64> = (0..n).map(|_| lp.process(pink.next(&mut r))).collect();
        let jm = jit.iter().sum::<f64>() / n.max(1) as f64;
        let jsd = sqrt(jit.iter().map(|v| (v - jm) * (v - jm)).sum::<f64>() / n.max(1) as f64);
        for v in jit.iter_mut() {
            *v = if jsd > 0.0 {
                (*v - jm) / jsd * cfg.jitter_frac
            } else {
                0.0
            };
        }
        let off = cfg.rotor_offsets.get(i).copied().unwrap_or(0.0);
        let front = if cfg.arm_m > 0.0 {
            p.x / cfg.arm_m
        } else {
            0.0
        };
        let base = cfg.rpm * (1.0 + off) * (1.0 - 0.5 * cfg.manoeuvre_split * front);
        let track = (0..n)
            .map(|k| {
                let f = 1.0 + common_track[k] + wander.next(&mut r) + jit[k];
                (base * f).max(0.05 * cfg.rpm)
            })
            .collect();
        tracks.push(track);
    }

    let mut emitters = Vec::with_capacity(nr);
    for (i, p) in positions.iter().enumerate() {
        let track = &tracks[i];
        let mut r = Rng::stream(seed, 100 + i as u64);
        let rpm_mean = track.iter().sum::<f64>() / n.max(1) as f64;
        let rpm_max = track.iter().copied().fold(0.0, f64::max);
        let f_shaft_mean = rpm_mean / 60.0;
        let n_orders = ((0.45 * fs / (rpm_max / 60.0)) as usize).clamp(1, 4000);
        let blades = cfg.blades.max(1) as usize;

        // Static order amplitudes and phases.
        let mut amp = vec![0.0f64; n_orders + 1];
        let mut cpsi = vec![0.0f64; n_orders + 1];
        let mut spsi = vec![0.0f64; n_orders + 1];
        for k in 1..=n_orders {
            let f = k as f64 * f_shaft_mean;
            let mut db = if k % blades == 0 {
                let h = (k / blades) as u32;
                if h <= cfg.flat_harmonics {
                    0.0
                } else {
                    cfg.plateau_db
                }
            } else {
                cfg.shaft_order_db - 3.0 * log2(k as f64)
            };
            if f > cfg.rolloff_hz {
                db -= cfg.rolloff_db_per_oct * log2(f / cfg.rolloff_hz);
            }
            db += cfg.harmonic_jitter_db * r.gaussian();
            amp[k] = pow(10.0, db / 20.0);
            let psi = r.uniform(0.0, TAU);
            cpsi[k] = cos(psi);
            spsi[k] = sin(psi);
        }
        let motor_w: Vec<f64> = match &cfg.motor {
            Some(m) => (0..=n_orders)
                .map(|k| {
                    let pp = m.pole_pairs.max(1) as usize;
                    if k > 0 && k % pp == 0 {
                        m.weight(k as f64 * f_shaft_mean)
                    } else {
                        0.0
                    }
                })
                .collect(),
            None => vec![0.0; n_orders + 1],
        };
        let am_phase = r.uniform(0.0, TAU);

        let mut tonal = vec![0.0f32; n];
        let mut motor = vec![0.0f32; n];
        let mut bpf_cos = vec![0.0f32; n];
        let mut phi = r.unit(); // cycles
        for k in 0..n {
            let f_shaft = track[k] / 60.0;
            let (c1, s1) = (cos(TAU * phi), sin(TAU * phi));
            let (mut c, mut s) = (c1, s1);
            let (mut acc, mut macc) = (0.0, 0.0);
            for o in 1..=n_orders {
                let v = c * cpsi[o] - s * spsi[o];
                acc += amp[o] * v;
                macc += motor_w[o] * v;
                if o == blades {
                    bpf_cos[k] = c as f32;
                }
                let c2 = c * c1 - s * s1;
                s = s * c1 + c * s1;
                c = c2;
            }
            let am = 1.0 + cfg.am_depth * cos(TAU * phi + am_phase);
            tonal[k] = (acc * am) as f32;
            let thrust = match &cfg.motor {
                Some(m) => pow(track[k] / cfg.rpm.max(1.0), m.thrust_exponent),
                None => 0.0,
            };
            motor[k] = (macc * thrust) as f32;
            phi += f_shaft * dt;
            phi -= libm::floor(phi);
        }
        let tonal_rms = sqrt(mean_square(&tonal));

        // Broadband hump.
        let mut rb = Rng::stream(seed, 200 + i as u64);
        let mut pink = PinkNoise::new(fs, 20.0);
        let mut noise: Vec<f32> = (0..n).map(|_| pink.next(&mut rb) as f32).collect();
        hump(&mut noise, fs, cfg.broadband_lo_hz, cfg.broadband_hi_hz);
        crate::dsp::normalize_rms(&mut noise, tonal_rms * pow(10.0, cfg.broadband_db / 20.0));
        let am_sig: Vec<f32> = noise.iter().zip(&bpf_cos).map(|(a, b)| a * b).collect();

        if let Some(m) = &cfg.motor {
            crate::dsp::normalize_rms(&mut motor, tonal_rms * pow(10.0, m.level_db / 20.0));
        }
        let mut signal: Vec<f32> = (0..n).map(|k| tonal[k] + motor[k] + noise[k]).collect();

        if let Some(h) = &cfg.mains {
            let mut rm = Rng::stream(seed, 300 + i as u64);
            let mut hum = vec![0.0f32; n];
            let mut wob = Ou::new(0.0005, 5.0, dt, &mut rm);
            let phases: Vec<f64> = (0..h.harmonics).map(|_| rm.uniform(0.0, TAU)).collect();
            let mut ph = 0.0;
            for v in hum.iter_mut() {
                let mut acc = 0.0;
                for (j, p0) in phases.iter().enumerate() {
                    let k = j as f64 + 1.0;
                    if k * h.mains_hz >= 0.45 * fs {
                        break;
                    }
                    let lvl = if (j + 1) % 2 == 0 { 1.0 } else { 0.3 } / k;
                    acc += lvl * cos(TAU * k * ph + p0);
                }
                *v = acc as f32;
                ph += h.mains_hz * (1.0 + wob.next(&mut rm)) * dt;
                ph -= libm::floor(ph);
            }
            crate::dsp::normalize_rms(&mut hum, tonal_rms * pow(10.0, h.level_db / 20.0));
            for (s, v) in signal.iter_mut().zip(&hum) {
                *s += *v;
            }
        }

        emitters.push(Emitter {
            offset: *p,
            signal,
            am: Some(AmComponent {
                signal: am_sig,
                depth: cfg.bpf_mod_depth,
                peak_below_deg: cfg.bpf_mod_peak_deg,
                width_deg: cfg.bpf_mod_width_deg,
            }),
        });
    }
    let mut out = RenderedSource {
        sample_rate,
        t0,
        emitters,
        stats: rpm_stats(&tracks, cfg.blades as f64 / 60.0),
    };
    out.normalise();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{tone_amplitude, tone_peak};

    fn sum(src: &RenderedSource) -> Vec<f32> {
        let mut s = vec![0.0f32; src.len()];
        for e in &src.emitters {
            for (a, b) in s.iter_mut().zip(&e.signal) {
                *a += *b;
            }
        }
        s
    }

    #[test]
    fn steady_rotor_peaks_at_rpm_over_60_times_blades() {
        let cfg = RotorConfig {
            rotor_offsets: vec![0.0; 4],
            common_wander_frac: 0.0,
            wander_frac: 0.0,
            jitter_frac: 0.0,
            harmonic_jitter_db: 0.0,
            broadband_db: -20.0,
            ..Default::default()
        };
        let fs = 16_000.0;
        let src = render_source(&SourceKind::Rotor(cfg.clone()), 16_000, 0.0, 32_000, 4);
        let bpf = cfg.nominal_bpf_hz();
        let f = tone_peak(&sum(&src), fs, 0.6 * bpf, 1.4 * bpf, 0.5);
        assert!((f - bpf).abs() < 0.5, "peak {f} vs BPF {bpf}");
        assert!((src.stats.fundamental_hz_mean - bpf).abs() < 1e-6);
    }

    #[test]
    fn front_rear_split_creates_two_bpf_groups() {
        let cfg = RotorConfig {
            rotor_offsets: vec![0.0; 4],
            manoeuvre_split: 0.22,
            common_wander_frac: 0.0,
            wander_frac: 0.0,
            jitter_frac: 0.0,
            broadband_db: -30.0,
            ..Default::default()
        };
        let src = render_source(&SourceKind::Rotor(cfg.clone()), 16_000, 0.0, 32_000, 5);
        let bpf = cfg.nominal_bpf_hz();
        let x = sum(&src);
        let front = bpf * (1.0 - 0.5 * 0.22 * libm::cos(TAU / 8.0));
        let rear = bpf * (1.0 + 0.5 * 0.22 * libm::cos(TAU / 8.0));
        let mid = tone_amplitude(&x, 16_000.0, bpf);
        assert!(tone_amplitude(&x, 16_000.0, front) > 5.0 * mid);
        assert!(tone_amplitude(&x, 16_000.0, rear) > 5.0 * mid);
    }

    #[test]
    fn rpm_dynamics_have_the_requested_size() {
        let cfg = RotorConfig {
            rotor_offsets: vec![0.0; 4],
            common_wander_frac: 0.0,
            wander_frac: 0.0,
            jitter_frac: 0.005,
            ..Default::default()
        };
        let src = render_source(&SourceKind::Rotor(cfg.clone()), 16_000, 0.0, 16_000, 6);
        let rel = src.stats.rpm_std / src.stats.rpm_mean;
        assert!((rel - 0.005).abs() < 0.001, "jitter std {rel}");
    }

    #[test]
    fn no_clicks_phase_is_continuous() {
        // Strong RPM wander and jitter; a phase discontinuity would spray
        // energy above the highest synthesised order (0.45 fs). With the
        // phase integrated from the instantaneous frequency that band stays
        // empty.
        let cfg = RotorConfig {
            wander_frac: 0.05,
            jitter_frac: 0.01,
            broadband_db: -200.0,
            ..Default::default()
        };
        let fs = 16_000.0;
        let src = render_source(&SourceKind::Rotor(cfg), 16_000, 0.0, 32_000, 7);
        let x = &src.emitters[0].signal;
        let total = crate::dsp::mean_square(x);
        let top = crate::analysis::band_power(x, fs, 7500.0, 8000.0);
        assert!(
            10.0 * (top / total).log10() < -60.0,
            "top band {top} of {total}"
        );
    }
}
