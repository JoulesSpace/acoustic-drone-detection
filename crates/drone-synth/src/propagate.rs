//! Propagation stage: from emitted source signals to microphone signals.
//!
//! The stage sits behind the [`Propagator`] trait so the physics can be
//! refined without touching sources, mixing or labels. The provided
//! implementation, [`ImageSource`], is a variable-delay-line model in the
//! spirit of Damiano and van Waterschoot, "Pyroadacoustics: a road acoustics
//! simulator based on variable length delay lines" (DAFx20in22) and Damiano et
//! al., EURASIP J. Audio Speech Music Process. 2024 (complex ground
//! reflection), written from the equations, with these choices:
//!
//! 1. **Retarded time.** For every output sample `t` and every emitter, the
//!    emission time `tau` is solved from `t = tau + |p(tau) - m| / c` (Newton,
//!    warm-started), i.e. the source position at *emission* time is used.
//!    Doppler then follows exactly: a source with range rate `v_r` is heard at
//!    `f c / (c + v_r)`.
//! 2. **Fractional delay.** The emitted signal is read at `tau` with a
//!    band-limited Kaiser-windowed-sinc interpolator ([`FracDelay`], 32 taps).
//! 3. **Spreading.** Direct path `1/d1`; reflected path `1/(d2 + d3) = 1/R2`
//!    (a spherical wave from the image source). Distances are clamped at
//!    `min_distance_m`.
//! 4. **Air absorption** per ISO 9613-1 (reusing
//!    `drone_range::link_budget::Atmosphere`), applied as a linear-phase FIR
//!    designed by frequency sampling of `10^(-alpha(f) d / 20)`, redesigned
//!    every `block` samples from the path length and linearly cross-faded
//!    between block boundaries. The FIR's group delay is compensated (the
//!    delay line is read that much earlier), so direct and reflected paths keep
//!    their exact relative delay.
//! 5. **Ground** at `z = 0` by the image source, with the reflection factor of
//!    [`GroundModel`] (rigid, or the spherical-wave factor
//!    `Q = Rp + (1 - Rp) F(w)` with a Delany-Bazley impedance, angle- and
//!    range-dependent, `c` from the atmosphere) folded into the reflected
//!    path's FIR (Hann-windowed, group delay compensated). One read per path,
//!    so the ground filter is applied once on the whole image path.
//! 6. **Buffer sizing.** [`Propagator::emission_window`] sizes the emitted
//!    signal from the scene geometry (longest path over the clip plus
//!    interpolator and filter margins); every read is checked at run time and a
//!    read outside the buffer is an error, never a silent wrap.
//! 7. **Microphones** are omnidirectional points, each simulated
//!    independently and sample-synchronously; inter-mic delays come only from
//!    geometry.
//!
//! The rotor broadband BPF modulation ([`crate::source::AmComponent`]) is
//! weighted per path by the angle of the ray below the rotor plane.
//!
//! Not modelled: wind and temperature gradients (refraction), turbulence
//! (partial coherence of the reflection, which makes real ground dips
//! shallower), obstacles, diffraction, source and microphone directivity
//! beyond the BPF-modulation term.

use alloc::vec;
use alloc::vec::Vec;

use drone_range::link_budget::Atmosphere;
use libm::{asin, ceil, cos, pow, sin, sqrt};

use crate::dsp::{Complex, FracDelay};
use crate::ground::GroundModel;
use crate::scene::{solve_retarded, Scene};
use crate::source::RenderedSource;

const TAU: f64 = 2.0 * core::f64::consts::PI;

/// Speed of sound in air at `temp_c` degC: `331.3 sqrt(1 + T / 273.15)` m/s.
pub fn speed_of_sound(temp_c: f64) -> f64 {
    331.3 * sqrt(1.0 + temp_c / 273.15)
}

/// Physics switches and numerical settings of the propagation stage.
#[derive(Debug, Clone, PartialEq)]
pub struct PropagationConfig {
    /// Temperature, humidity and pressure (absorption and speed of sound).
    pub atmosphere: Atmosphere,
    /// Apply ISO 9613-1 air absorption.
    pub absorption: bool,
    /// Ground plane at `z = 0` (None = free field).
    pub ground: Option<GroundModel>,
    /// Include the direct path (switch off only to isolate the reflection).
    pub include_direct: bool,
    /// Absorption FIR length (odd).
    pub fir_len: usize,
    /// Reflected-path FIR length when the ground is frequency dependent (odd).
    pub ground_fir_len: usize,
    /// Filter redesign interval (samples).
    pub block: usize,
    /// Distances below this are clamped (m).
    pub min_distance_m: f64,
}

impl Default for PropagationConfig {
    fn default() -> Self {
        Self {
            atmosphere: Atmosphere::default(),
            absorption: true,
            ground: Some(GroundModel::Rigid),
            include_direct: true,
            fir_len: 63,
            ground_fir_len: 127,
            block: 64,
            min_distance_m: 0.5,
        }
    }
}

impl PropagationConfig {
    /// Speed of sound for this atmosphere.
    pub fn speed_of_sound(&self) -> f64 {
        speed_of_sound(self.atmosphere.temp_c)
    }
}

/// Emission-time window a source must be rendered on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionWindow {
    /// Emission time of the first sample (s, negative: pre-roll).
    pub t0: f64,
    /// Number of samples.
    pub n: usize,
}

/// Propagation failures.
#[derive(Debug, Clone, PartialEq)]
pub enum PropagationError {
    /// A read fell outside the emitted buffer (the buffer was sized for a
    /// different scene, or the source moved further than planned).
    BufferTooShort {
        mic: usize,
        emission_t_s: f64,
        buffer_start_s: f64,
        buffer_end_s: f64,
    },
    /// The source went below the ground plane.
    SourceBelowGround { t_s: f64, z_m: f64 },
    /// Source and propagation sample rates differ.
    SampleRate,
}

/// A propagation model: maps a rendered source and a scene to one signal per
/// microphone.
pub trait Propagator {
    /// The emission window a source must cover so that `n_out` output samples
    /// at `sample_rate` can be produced for `scene`.
    fn emission_window(&self, scene: &Scene, sample_rate: u32, n_out: usize) -> EmissionWindow;

    /// Propagate `src` to every microphone of `scene` (`n_out` samples each).
    fn propagate(
        &self,
        scene: &Scene,
        src: &RenderedSource,
        n_out: usize,
    ) -> Result<Vec<Vec<f32>>, PropagationError>;
}

/// Linear-phase FIR design by frequency sampling.
#[derive(Debug, Clone)]
pub struct FirDesigner {
    len: usize,
    cos_t: Vec<f64>,
    sin_t: Vec<f64>,
    window: Vec<f64>,
}

impl FirDesigner {
    /// Designer for odd length `len`.
    pub fn new(len: usize) -> Self {
        let len = len | 1;
        let d = (len - 1) as f64 / 2.0;
        Self {
            len,
            cos_t: (0..len).map(|i| cos(TAU * i as f64 / len as f64)).collect(),
            sin_t: (0..len).map(|i| sin(TAU * i as f64 / len as f64)).collect(),
            window: (0..len)
                .map(|k| 0.5 + 0.5 * cos(TAU * (k as f64 - d) / (len as f64 + 1.0)))
                .collect(),
        }
    }

    /// Filter length.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always false (length is at least 1).
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Group delay `(len - 1) / 2` samples.
    pub fn delay(&self) -> usize {
        (self.len - 1) / 2
    }

    /// Frequency of design bin `j` (`j = 0..=delay()`).
    pub fn bin_hz(&self, j: usize, fs: f64) -> f64 {
        j as f64 * fs / self.len as f64
    }

    /// Impulse response whose (delay-compensated) frequency response equals
    /// `bins[j]` at `bin_hz(j)` (`exp(+i w t)` convention). With `window` a
    /// Hann taper suppresses time aliasing of non-linear-phase responses.
    pub fn design(&self, bins: &[Complex], window: bool, h: &mut [f64]) {
        let l = self.len as i64;
        let d = self.delay() as i64;
        for (k, hk) in h.iter_mut().enumerate().take(self.len) {
            let m = k as i64 - d;
            let mut acc = bins[0].re;
            for (j, b) in bins.iter().enumerate().skip(1) {
                let idx = ((j as i64 * m).rem_euclid(l)) as usize;
                acc += 2.0 * (b.re * self.cos_t[idx] - b.im * self.sin_t[idx]);
            }
            *hk = acc / self.len as f64 * if window { self.window[k] } else { 1.0 };
        }
    }
}

/// Complex frequency response of FIR `h` at `f` (Hz), with the linear-phase
/// delay `(len - 1) / 2` removed.
pub fn fir_response(h: &[f64], f: f64, fs: f64) -> Complex {
    let d = (h.len() - 1) as f64 / 2.0;
    let mut acc = Complex::new(0.0, 0.0);
    for (k, &v) in h.iter().enumerate() {
        let w = TAU * f / fs * (k as f64 - d);
        acc = acc.add(Complex::new(v * cos(w), -v * sin(w)));
    }
    acc
}

/// The image-source variable-delay-line propagator (see module docs).
#[derive(Debug, Clone)]
pub struct ImageSource {
    pub config: PropagationConfig,
    interp: FracDelay,
}

impl ImageSource {
    pub fn new(config: PropagationConfig) -> Self {
        Self {
            config,
            interp: FracDelay::default(),
        }
    }

    fn path_fir_len(&self, image: bool) -> usize {
        match (image, self.config.ground) {
            (true, Some(g)) if !g.is_frequency_independent() => self.config.ground_fir_len | 1,
            _ => self.config.fir_len | 1,
        }
    }

    fn max_delay_taps(&self) -> usize {
        let mut d = (self.config.fir_len | 1) / 2;
        if self.config.ground.is_some() {
            d = d.max(self.path_fir_len(true) / 2);
        }
        d
    }

    /// Longest direct or image path from any point of the trajectory in
    /// `[t_lo, t_hi]` to any microphone, plus a margin for rotor arms.
    fn max_path(&self, scene: &Scene, t_lo: f64, t_hi: f64) -> f64 {
        let steps = (((t_hi - t_lo) / 0.01) as usize).clamp(2, 100_000);
        let mut best: f64 = 0.0;
        for i in 0..=steps {
            let t = t_lo + (t_hi - t_lo) * i as f64 / steps as f64;
            let p = scene.trajectory.position(t);
            for m in &scene.mics {
                best = best.max(p.sub(*m).norm());
                if self.config.ground.is_some() {
                    best = best.max(p.mirror_z().sub(*m).norm());
                }
            }
        }
        best + 2.0
    }
}

impl Default for ImageSource {
    fn default() -> Self {
        Self::new(PropagationConfig::default())
    }
}

struct PathPlan {
    image: bool,
    designer: FirDesigner,
    /// Absorption in dB/m at each design bin.
    alpha_db: Vec<f64>,
}

impl Propagator for ImageSource {
    fn emission_window(&self, scene: &Scene, sample_rate: u32, n_out: usize) -> EmissionWindow {
        let fs = sample_rate as f64;
        let c = self.config.speed_of_sound();
        let d = self.max_delay_taps() as f64;
        let margin = (self.interp.half() as f64 + 4.0) / fs;
        let t_first = -d / fs;
        let t_last = (n_out as f64 + d) / fs;
        let mut t0 = t_first - self.max_path(scene, t_first, t_last) / c - margin;
        for _ in 0..8 {
            let next = t_first - self.max_path(scene, t0, t_last) / c - margin;
            if libm::fabs(next - t0) < 1e-6 {
                t0 = next.min(t0);
                break;
            }
            t0 = next.min(t0);
        }
        let n = ceil((t_last + margin - t0) * fs) as usize + 1;
        EmissionWindow { t0, n }
    }

    fn propagate(
        &self,
        scene: &Scene,
        src: &RenderedSource,
        n_out: usize,
    ) -> Result<Vec<Vec<f32>>, PropagationError> {
        let fs = src.sample_rate as f64;
        let c = self.config.speed_of_sound();
        let len = src.len();
        let half = self.interp.half() as f64;
        let buf_end = src.t0 + (len as f64 - 1.0) / fs;
        let mut plans = Vec::new();
        for image in [false, true] {
            if (!image && !self.config.include_direct) || (image && self.config.ground.is_none()) {
                continue;
            }
            let designer = FirDesigner::new(self.path_fir_len(image));
            let alpha_db = (0..=designer.delay())
                .map(|j| {
                    if self.config.absorption {
                        self.config
                            .atmosphere
                            .alpha_db_per_m(designer.bin_hz(j, fs))
                    } else {
                        0.0
                    }
                })
                .collect();
            plans.push(PathPlan {
                image,
                designer,
                alpha_db,
            });
        }

        let mut out = vec![vec![0.0f32; n_out]; scene.mics.len()];
        for (mi, &mic) in scene.mics.iter().enumerate() {
            for plan in &plans {
                let dly = plan.designer.delay();
                let n_u = n_out + 2 * dly;
                let mut u = vec![0.0f64; n_u];
                for em in &src.emitters {
                    let state = |t: f64| {
                        let (p, v) = scene.emitter_state(em.offset, t);
                        if plan.image {
                            (p.mirror_z(), v.mirror_z())
                        } else {
                            (p, v)
                        }
                    };
                    let t_start = -(dly as f64) / fs;
                    let mut guess = t_start - state(t_start).0.sub(mic).norm() / c;
                    for (i, ui) in u.iter_mut().enumerate() {
                        let t = (i as f64 - dly as f64) / fs;
                        let (tau, r, _) = solve_retarded(state, mic, t, c, guess);
                        guess = tau + 1.0 / fs;
                        let x = (tau - src.t0) * fs;
                        if x < half || x > len as f64 - half - 1.0 {
                            return Err(PropagationError::BufferTooShort {
                                mic: mi,
                                emission_t_s: tau,
                                buffer_start_s: src.t0,
                                buffer_end_s: buf_end,
                            });
                        }
                        let p = state(tau).0;
                        if plan.image && p.z > 0.0 {
                            return Err(PropagationError::SourceBelowGround {
                                t_s: tau,
                                z_m: -p.z,
                            });
                        }
                        let mut v = self.interp.interp(&em.signal, x);
                        if let Some(am) = &em.am {
                            // Angle of the ray below the horizontal rotor plane.
                            // Image path: the state is mirrored (z = -z_s) and the
                            // real ray descends z_s + z_m over R2.
                            let drop = if plan.image { mic.z - p.z } else { p.z - mic.z };
                            let below = asin((drop / r).clamp(-1.0, 1.0)).to_degrees();
                            let m = am.depth_at(below);
                            if m > 1e-6 {
                                v += m * self.interp.interp(&am.signal, x);
                            }
                        }
                        *ui += v / r.max(self.config.min_distance_m);
                    }
                }

                let trivial = !self.config.absorption
                    && (!plan.image
                        || self
                            .config
                            .ground
                            .is_some_and(|g| g.is_frequency_independent()));
                let o = &mut out[mi];
                if trivial {
                    for (n, on) in o.iter_mut().enumerate() {
                        *on += u[n + dly] as f32;
                    }
                    continue;
                }

                // Per-block filters from the body-centre geometry.
                let block = self.config.block.max(1);
                let n_blocks = n_out.div_ceil(block) + 1;
                let l = plan.designer.len();
                let complex_ground = plan.image
                    && self
                        .config
                        .ground
                        .is_some_and(|g| !g.is_frequency_independent());
                let mut coeffs = vec![0.0f64; n_blocks * l];
                let mut bins = vec![Complex::ONE; dly + 1];
                let centre = |t: f64| {
                    let p = scene.trajectory.position(t);
                    let v = scene.trajectory.velocity(t);
                    if plan.image {
                        (p.mirror_z(), v.mirror_z())
                    } else {
                        (p, v)
                    }
                };
                let mut guess = -scene.trajectory.position(0.0).sub(mic).norm() / c;
                for b in 0..n_blocks {
                    let t = (b * block) as f64 / fs;
                    let (tau, r, _) = solve_retarded(centre, mic, t, c, guess);
                    guess = tau + block as f64 / fs;
                    let zs = -centre(tau).0.z; // true source height for the image path
                    for (j, bin) in bins.iter_mut().enumerate() {
                        let f = plan.designer.bin_hz(j, fs);
                        let a = pow(10.0, -plan.alpha_db[j] * r / 20.0);
                        *bin = Complex::new(a, 0.0);
                        if plan.image {
                            if let Some(g) = self.config.ground {
                                let cos_theta = ((zs + mic.z) / r).clamp(0.0, 1.0);
                                *bin = bin.mul(g.reflection_factor(f, cos_theta, r, c));
                            }
                        }
                    }
                    plan.designer
                        .design(&bins, complex_ground, &mut coeffs[b * l..(b + 1) * l]);
                }
                for (n, on) in o.iter_mut().enumerate() {
                    let b = n / block;
                    let frac = (n % block) as f64 / block as f64;
                    let h0 = &coeffs[b * l..(b + 1) * l];
                    let h1 = &coeffs[(b + 1) * l..(b + 2) * l];
                    let (mut y0, mut y1) = (0.0, 0.0);
                    // y[n] = sum_k h[k] u[n - k + 2 dly] (u index i = n_out_index + dly).
                    for k in 0..l {
                        let uv = u[n + 2 * dly - k];
                        y0 += h0[k] * uv;
                        y1 += h1[k] * uv;
                    }
                    *on += (y0 + frac * (y1 - y0)) as f32;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Trajectory, Vec3};
    use crate::source::{render_source, SourceKind};

    fn free_field() -> PropagationConfig {
        PropagationConfig {
            absorption: false,
            ground: None,
            ..Default::default()
        }
    }

    fn static_scene(src: Vec3, mics: &[Vec3]) -> Scene {
        Scene {
            mics: mics.to_vec(),
            trajectory: Trajectory::Static { pos: src },
            yaw_rad: 0.0,
        }
    }

    fn impulse_source(fs: u32, win: EmissionWindow, at_t: f64) -> RenderedSource {
        let mut src = render_source(&SourceKind::Tone { freq_hz: 0.0 }, fs, win.t0, win.n, 0);
        let k = ((at_t - win.t0) * fs as f64).round() as usize;
        for (i, v) in src.emitters[0].signal.iter_mut().enumerate() {
            *v = if i == k { 1.0 } else { 0.0 };
        }
        src
    }

    #[test]
    fn spec_1_static_delay_is_fractional_and_scaled() {
        // An impulse emitted at t = 0 from 10 m arrives at 10/c s with
        // amplitude 1/10; the band-limited pulse is centred at the fractional
        // position.
        let fs = 16_000;
        let prop = ImageSource::new(free_field());
        let scene = static_scene(Vec3::new(10.0, 0.0, 2.0), &[Vec3::new(0.0, 0.0, 2.0)]);
        let n = 2048;
        let win = prop.emission_window(&scene, fs, n);
        let src = impulse_source(fs, win, 0.0);
        let y = prop.propagate(&scene, &src, n).unwrap();
        let c = prop.config.speed_of_sound();
        let t_imp = ((0.0 - win.t0) * fs as f64).round() / fs as f64 + win.t0;
        let want = (t_imp + 10.0 / c) * fs as f64;
        // Fractional position from the phase slope at 500 Hz around the
        // coarse peak, and the area (DC gain = amplitude).
        let coarse = y[0]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0 as f64;
        let w = TAU * 500.0 / fs as f64;
        let (mut re, mut im, mut area) = (0.0, 0.0, 0.0);
        for (i, v) in y[0].iter().enumerate() {
            let a = w * (i as f64 - coarse);
            re += *v as f64 * cos(a);
            im -= *v as f64 * sin(a);
            area += *v as f64;
        }
        let centre = coarse - libm::atan2(im, re) / w;
        assert!((centre - want).abs() < 0.01, "centre {centre} want {want}");
        assert!((area - 0.1).abs() < 1e-3, "area {area}");
    }

    #[test]
    fn spec_8_reflected_spreading_is_one_over_r2() {
        // Rigid ground, low grazing angle: reflected / direct amplitude
        // = d1 / R2 (about 1), not d1 / (d2 d3).
        let fs = 16_000;
        let (hs, hm, d) = (2.0, 1.0, 40.0);
        let src_pos = Vec3::new(d, 0.0, hs);
        let mic = Vec3::new(0.0, 0.0, hm);
        let scene = static_scene(src_pos, &[mic]);
        let n = 8000;
        let rms = |include_direct: bool, ground: Option<GroundModel>| {
            let prop = ImageSource::new(PropagationConfig {
                absorption: false,
                ground,
                include_direct,
                ..Default::default()
            });
            let win = prop.emission_window(&scene, fs, n);
            let src = render_source(&SourceKind::Tone { freq_hz: 500.0 }, fs, win.t0, win.n, 1);
            let y = prop.propagate(&scene, &src, n).unwrap();
            libm::sqrt(crate::dsp::mean_square(&y[0][1000..]))
        };
        let direct = rms(true, None);
        let refl = rms(false, Some(GroundModel::Rigid));
        let r1 = src_pos.sub(mic).norm();
        let r2 = src_pos.mirror_z().sub(mic).norm();
        let ratio = refl / direct;
        assert!(
            (ratio - r1 / r2).abs() < 1e-3,
            "ratio {ratio} want {}",
            r1 / r2
        );
    }

    #[test]
    fn spec_10_buffer_too_short_is_an_error_not_a_wrap() {
        let fs = 48_000;
        let prop = ImageSource::new(free_field());
        let scene = static_scene(Vec3::new(500.0, 0.0, 50.0), &[Vec3::new(0.0, 0.0, 1.5)]);
        let n = 4800;
        let win = prop.emission_window(&scene, fs, n);
        // Planned window works (about 1.5 s of delay at 48 kHz).
        let src = render_source(&SourceKind::WhiteNoise, fs, win.t0, win.n, 2);
        assert!(prop.propagate(&scene, &src, n).is_ok());
        assert!(win.n as f64 / fs as f64 > 500.0 / prop.config.speed_of_sound());
        // A buffer sized for a nearer source is rejected.
        let short = render_source(&SourceKind::WhiteNoise, fs, -0.2, 20_000, 2);
        assert!(matches!(
            prop.propagate(&scene, &short, n),
            Err(PropagationError::BufferTooShort { .. })
        ));
    }

    #[test]
    fn spec_11_start_up_is_silent_until_first_arrival() {
        let fs = 16_000;
        let prop = ImageSource::new(free_field());
        let d = 34.0;
        let scene = static_scene(Vec3::new(d, 0.0, 1.0), &[Vec3::new(0.0, 0.0, 1.0)]);
        let n = 4000;
        let win = prop.emission_window(&scene, fs, n);
        let mut src = render_source(&SourceKind::Tone { freq_hz: 440.0 }, fs, win.t0, win.n, 0);
        src.silence_before(0.0);
        let y = prop.propagate(&scene, &src, n).unwrap();
        let arrival = (d * fs as f64 / prop.config.speed_of_sound()) as usize;
        let quiet = arrival - prop.interp.half() - 1;
        assert!(
            y[0][..quiet].iter().all(|v| *v == 0.0),
            "pre-arrival not silent"
        );
        assert_eq!(y[0][0], 0.0);
        assert!(y[0][arrival + 40..arrival + 80]
            .iter()
            .any(|v| v.abs() > 0.01));
    }

    #[test]
    fn spec_5_absorption_fir_matches_iso_9613() {
        // 20 degC, 1 atm, 50 % RH; FIR magnitude vs 10^(-alpha d / 20) on a
        // fine grid (not only the design bins).
        let atm = Atmosphere {
            temp_c: 20.0,
            rel_humidity_pct: 50.0,
            pressure_kpa: 101.325,
        };
        let fs = 16_000.0;
        let des = FirDesigner::new(63);
        for &d in &[10.0, 40.0, 80.0, 150.0, 300.0] {
            let bins: Vec<Complex> = (0..=des.delay())
                .map(|j| {
                    Complex::new(
                        pow(10.0, -atm.alpha_db_per_m(des.bin_hz(j, fs)) * d / 20.0),
                        0.0,
                    )
                })
                .collect();
            let mut h = vec![0.0; des.len()];
            des.design(&bins, false, &mut h);
            for i in 1..70 {
                let f = i as f64 * 100.0;
                let want = -atm.alpha_db_per_m(f) * d;
                let got = 20.0 * libm::log10(fir_response(&h, f, fs).abs());
                let tol = 0.3 + 0.03 * want.abs();
                assert!((got - want).abs() < tol, "d {d} f {f}: {got} vs {want}");
            }
        }
        // Spot values (ISO 9613-1, 20 degC, 50 % RH): about 4.7 dB/km at 1 kHz.
        let a1k = atm.alpha_db_per_m(1000.0) * 1000.0;
        assert!((a1k - 4.7).abs() < 0.3, "1 kHz {a1k} dB/km");
    }
}
