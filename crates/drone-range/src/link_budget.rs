//! Detection-range link budget: how far away can a drone be heard?
//!
//! This module answers "what is the maximum detection range, and what extends
//! it?" with a transparent, band-resolved **acoustic link budget**. It is a
//! *model*, not a measurement: every term below is a published physical law or
//! a cited / clearly-labelled parameter, and the host binary `range-study`
//! sweeps the uncertain ones instead of hiding them in a point estimate.
//!
//! ## The chain (per 1/3-octave band, 100 Hz .. 6.3 kHz)
//!
//! ```text
//! L_sig(r) = L_src(1 m) - 20 log10(r) - alpha(f) r + excess        [dB SPL]
//! L_noise  = ambient / G_diffuse(f)  (+)  (self + wind) / N          [dB SPL]
//! SNR(r)   = S_total(r) / (PSD_eq * 8 kHz)     [white-noise-equivalent, dB]
//! Pd(r)    = curve( SNR(r) + integration gain + band-selection gain )
//! ```
//!
//! 1. **Source level.** A-weighted sound power `L_WA` (the quantity on EU
//!    class C0-C4 drone labels, Regulation (EU) 2019/945, measured per
//!    EN ISO 3744), converted to the free-field SPL at 1 m by subtracting
//!    `10 log10(4 pi) = 11 dB`, then distributed over bands with an assumed
//!    generic multirotor spectrum shape ([`SOURCE_SHAPE_DB`]).
//! 2. **Spherical spreading**, `20 log10(r)` (6 dB per distance doubling; the
//!    decay Kloet et al. 2017 measured for a hovering multirotor).
//! 3. **Atmospheric absorption** per ISO 9613-1:1993 ([`Atmosphere`]), the
//!    full relaxation model with temperature, humidity and pressure.
//! 4. **Excess attenuation** (ground effect, refraction by wind / temperature
//!    gradients, turbulence, source directivity) as a single scalar in dB that
//!    the study sweeps as an uncertainty band rather than predicts.
//! 5. **Noise floor** = ambient (A-weighted level + an EN 1793-3 traffic-noise
//!    spectrum shape) + microphone self-noise (white, from the datasheet
//!    equivalent input noise) + wind-induced pseudo-noise on the capsule.
//! 6. **Array gain.** A delay-and-sum beam steered at the drone keeps the
//!    signal and divides spatially-uncorrelated noise (self-noise, wind) by
//!    `N` (`10 log10 N`), but divides *diffuse ambient* noise only by the
//!    array's diffuse-field directivity, computed here from the geometry via
//!    the 3-D diffuse coherence `sin(kd)/(kd)` ([`UlaArray::diffuse_gain`]).
//!    A small array (aperture much smaller than the wavelength) therefore
//!    gains almost nothing against low-frequency ambient noise: an honest,
//!    often-missed limit.
//! 7. **Detector.** The broadband SNR is mapped to a detection probability by
//!    a detector curve `Pd(SNR)` at a fixed false-alarm rate: either measured
//!    by `drone-bench --snr` (white-noise sweep) or a labelled reference
//!    assumption ([`logistic_pd`]).
//!
//! The SNR fed to the detector curve is **white-noise equivalent**
//! ([`white_equiv_snr`]): `drone-bench --snr` measures detectors against white
//! noise over 0-8 kHz, while real ambient noise is red and sits on the drone's
//! low harmonics. We convert the coloured scene into the white noise whose PSD
//! equals the noise PSD averaged where the drone's power is, so a measured
//! white-noise `Pd(SNR)` curve transfers. The plain broadband ratio is kept as
//! a diagnostic.
//!
//! Everything is `no_std` + `libm`, `f64`, allocation-free.

use libm::{exp, log10, pow, sin, sqrt};

/// Number of 1/3-octave bands modelled (100 Hz .. 6.3 kHz).
///
/// The upper edge of the 6.3 kHz band (~7.1 kHz) sits just under the 8 kHz
/// Nyquist of the project's 16 kHz pipeline; below 100 Hz detectors high-pass
/// anyway (wind and traffic rumble dominate there).
pub const N_BANDS: usize = 19;

/// Nominal 1/3-octave band centre frequencies (Hz), IEC 61260.
pub const BAND_CENTERS_HZ: [f64; N_BANDS] = [
    100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
    2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
];

/// Assumed generic small-multirotor source spectrum, **unweighted**, dB
/// relative per 1/3-octave band (only the shape matters; the level comes from
/// `L_WA`).
///
/// Shape: a blade-pass harmonic stack peaking around 160-500 Hz (a 2-blade
/// rotor at ~5000-7000 rpm has a blade-pass frequency of ~170-230 Hz), then a
/// roll-off of roughly 3 dB per octave to 2 kHz and ~6 dB per octave above,
/// where motor whine and broadband rotor noise remain. This is a modelling
/// assumption chosen to be qualitatively consistent with published multirotor
/// spectra (Kloet et al. 2017; Zawodny et al. 2016, NASA TM 20160010139); it
/// is not fitted to one airframe.
pub const SOURCE_SHAPE_DB: [f64; N_BANDS] = [
    -8.0, -5.0, -2.0, 0.0, -1.0, -2.0, -1.0, -2.0, -3.0, -4.0, -4.0, -5.0, -6.0, -7.0, -8.0, -10.0,
    -12.0, -14.0, -16.0,
];

/// Normalised traffic-noise spectrum, **A-weighted**, dB relative per band
/// (EN 1793-3:1997, the reference road-traffic spectrum; the 6.3 kHz value is
/// extrapolated). Used as the ambient-noise shape for every environment: in
/// most inhabited places distant traffic dominates the background spectrum.
/// Natural quiet sites (wind in foliage, birds, insects) have more energy
/// above 2 kHz; that is a known limitation of a single shape.
pub const AMBIENT_SHAPE_A_DB: [f64; N_BANDS] = [
    -20.0, -20.0, -18.0, -16.0, -15.0, -14.0, -13.0, -12.0, -11.0, -9.0, -8.0, -9.0, -10.0, -11.0,
    -13.0, -15.0, -16.0, -18.0, -20.0,
];

/// Free-field conversion from sound power to SPL at 1 m: `10 log10(4 pi)`.
pub const POWER_TO_SPL_1M_DB: f64 = 10.992_098_640_220_963;

/// Speed of sound used for array coherence (m/s, ~20 degC; same as `drone-doa`).
pub const SPEED_OF_SOUND: f64 = 343.0;

/// Noise bandwidth of the `drone-bench --snr` white noise: `0 .. fs/2` at the
/// project's 16 kHz sample rate.
pub const BENCH_BANDWIDTH_HZ: f64 = 8000.0;

/// Reference integration window (s) the detector curves are measured at
/// (`drone-bench --synth` clips are 1 s long).
pub const INTEGRATION_REF_S: f64 = 1.0;

/// A-weighted wind-induced noise on an **unscreened** small capsule at the
/// reference wind speed [`WIND_REF_MPS`], in dB(A), over the modelled bands.
///
/// Engineering assumption (order of magnitude): wind noise is turbulent
/// pressure on the capsule, scaling with dynamic pressure, so its level grows
/// as `40 log10(U)` (Strasberg 1988, JASA 83(2)); measured unscreened levels
/// at a few m/s are tens of dB above a quiet ambient. Treat as a parameter to
/// measure on site, not a prediction.
pub const WIND_REF_DBA: f64 = 65.0;

/// Reference wind speed for [`WIND_REF_DBA`], m/s.
pub const WIND_REF_MPS: f64 = 5.0;

/// Wind-noise spectral slope per 1/3-octave band (dB per band, unweighted):
/// -2 dB per third-octave = -6 dB per octave, i.e. wind noise is concentrated
/// at low frequencies.
pub const WIND_SLOPE_DB_PER_BAND: f64 = -2.0;

/// Width (Hz) of a 1/3-octave band centred at `fc`.
#[inline]
pub fn band_width_hz(fc: f64) -> f64 {
    // fc * (2^(1/6) - 2^(-1/6))
    fc * (pow(2.0, 1.0 / 6.0) - pow(2.0, -1.0 / 6.0))
}

/// IEC 61672-1 A-weighting at frequency `f` (Hz), in dB.
pub fn a_weight_db(f: f64) -> f64 {
    let f2 = f * f;
    let num = 12194.0f64 * 12194.0 * f2 * f2;
    let den = (f2 + 20.6 * 20.6)
        * sqrt((f2 + 107.7 * 107.7) * (f2 + 737.9 * 737.9))
        * (f2 + 12194.0 * 12194.0);
    20.0 * log10(num / den) + 2.0
}

/// dB -> linear power ratio.
#[inline]
pub fn db_to_pow(db: f64) -> f64 {
    pow(10.0, db / 10.0)
}

/// Linear power ratio -> dB (`-inf` for non-positive input).
#[inline]
pub fn pow_to_db(p: f64) -> f64 {
    if p > 0.0 {
        10.0 * log10(p)
    } else {
        f64::NEG_INFINITY
    }
}

/// Power-sum of band levels (dB) -> total level (dB).
pub fn sum_db(levels: &[f64]) -> f64 {
    pow_to_db(levels.iter().map(|&l| db_to_pow(l)).sum())
}

/// Scale a relative shape so that its total, after adding `weight_db`
/// (e.g. A-weighting) per band, equals `total_db`. Returns unweighted levels.
fn shape_to_levels(
    shape: &[f64; N_BANDS],
    weight: impl Fn(usize) -> f64,
    total_db: f64,
) -> [f64; N_BANDS] {
    let mut weighted = [0.0; N_BANDS];
    for (b, w) in weighted.iter_mut().enumerate() {
        *w = shape[b] + weight(b);
    }
    let norm = total_db - sum_db(&weighted);
    let mut out = [0.0; N_BANDS];
    for (b, o) in out.iter_mut().enumerate() {
        *o = shape[b] + norm;
    }
    out
}

/// Atmospheric state for ISO 9613-1 absorption.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atmosphere {
    /// Air temperature, degC.
    pub temp_c: f64,
    /// Relative humidity, percent (0..100).
    pub rel_humidity_pct: f64,
    /// Ambient pressure, kPa.
    pub pressure_kpa: f64,
}

impl Default for Atmosphere {
    /// 15 degC, 70 % RH, 101.325 kPa: a mild, moderately humid day.
    fn default() -> Self {
        Self {
            temp_c: 15.0,
            rel_humidity_pct: 70.0,
            pressure_kpa: 101.325,
        }
    }
}

impl Atmosphere {
    /// Pure-tone atmospheric absorption coefficient at `f_hz`, in dB/m,
    /// per ISO 9613-1:1993 equations (3)-(5) and Annex B (saturation pressure).
    pub fn alpha_db_per_m(&self, f_hz: f64) -> f64 {
        let t = self.temp_c + 273.15;
        let t0 = 293.15;
        let t01 = 273.16;
        let pa_pr = self.pressure_kpa / 101.325;
        let c = -6.8346 * pow(t01 / t, 1.261) + 4.6151;
        let psat_pr = pow(10.0, c);
        let h = self.rel_humidity_pct * psat_pr / pa_pr;
        let fr_o = pa_pr * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
        let fr_n = pa_pr
            * pow(t / t0, -0.5)
            * (9.0 + 280.0 * h * exp(-4.170 * (pow(t / t0, -1.0 / 3.0) - 1.0)));
        let f2 = f_hz * f_hz;
        8.686
            * f2
            * (1.84e-11 / pa_pr * pow(t / t0, 0.5)
                + pow(t / t0, -2.5)
                    * (0.01275 * exp(-2239.1 / t) / (fr_o + f2 / fr_o)
                        + 0.1068 * exp(-3352.0 / t) / (fr_n + f2 / fr_n)))
    }
}

/// The drone as a sound source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Source {
    /// A-weighted sound power level `L_WA`, dB re 1 pW.
    pub lwa_db: f64,
}

impl Source {
    /// Unweighted band SPL (dB re 20 uPa) at 1 m, free field.
    pub fn band_levels_1m(&self) -> [f64; N_BANDS] {
        let lpa_1m = self.lwa_db - POWER_TO_SPL_1M_DB;
        shape_to_levels(
            &SOURCE_SHAPE_DB,
            |b| a_weight_db(BAND_CENTERS_HZ[b]),
            lpa_1m,
        )
    }

    /// A-weighted SPL at 1 m (dB(A)).
    pub fn lpa_1m(&self) -> f64 {
        self.lwa_db - POWER_TO_SPL_1M_DB
    }
}

/// The acoustic environment at the sensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Environment {
    /// Ambient A-weighted equivalent level `L_Aeq` over the modelled bands, dB(A).
    pub ambient_laeq_db: f64,
    /// Wind speed at the microphone, m/s (drives wind pseudo-noise).
    pub wind_mps: f64,
}

impl Environment {
    /// Unweighted ambient band levels (dB SPL) at a single point.
    pub fn ambient_band_levels(&self) -> [f64; N_BANDS] {
        // AMBIENT_SHAPE_A_DB is A-weighted: unweight it first, then normalise.
        let mut unweighted = [0.0; N_BANDS];
        for (b, u) in unweighted.iter_mut().enumerate() {
            *u = AMBIENT_SHAPE_A_DB[b] - a_weight_db(BAND_CENTERS_HZ[b]);
        }
        shape_to_levels(
            &unweighted,
            |b| a_weight_db(BAND_CENTERS_HZ[b]),
            self.ambient_laeq_db,
        )
    }

    /// Unweighted wind-noise band levels (dB SPL) on one capsule after a
    /// windscreen giving `windscreen_db` of reduction. All `-inf` when calm.
    pub fn wind_band_levels(&self, windscreen_db: f64) -> [f64; N_BANDS] {
        if self.wind_mps <= 0.0 {
            return [f64::NEG_INFINITY; N_BANDS];
        }
        let total_a = WIND_REF_DBA + 40.0 * log10(self.wind_mps / WIND_REF_MPS) - windscreen_db;
        let mut shape = [0.0; N_BANDS];
        for (b, s) in shape.iter_mut().enumerate() {
            *s = WIND_SLOPE_DB_PER_BAND * b as f64;
        }
        shape_to_levels(&shape, |b| a_weight_db(BAND_CENTERS_HZ[b]), total_a)
    }
}

/// A single microphone capsule (the per-channel hardware).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Microphone {
    /// A-weighted equivalent self-noise, dB(A) SPL (datasheet: 94 dB - SNR
    /// for MEMS parts; "equivalent noise level" for measurement capsules).
    pub self_noise_dba: f64,
    /// Wind-noise reduction of the windscreen, dB (0 = bare capsule).
    pub windscreen_db: f64,
}

impl Microphone {
    /// Unweighted self-noise band levels, assuming a white spectrum whose
    /// A-weighted total over 20 Hz .. 20 kHz equals `self_noise_dba`.
    pub fn self_noise_band_levels(&self) -> [f64; N_BANDS] {
        // A-weighted equivalent bandwidth of white noise over 20 Hz..20 kHz,
        // integrated on a fine log grid.
        let mut a_bw = 0.0;
        let steps = 2000;
        let (lo, hi) = (log10(20.0), log10(20_000.0));
        for i in 0..steps {
            let x0 = lo + (hi - lo) * i as f64 / steps as f64;
            let x1 = lo + (hi - lo) * (i + 1) as f64 / steps as f64;
            let f0 = pow(10.0, x0);
            let f1 = pow(10.0, x1);
            let fm = sqrt(f0 * f1);
            a_bw += db_to_pow(a_weight_db(fm)) * (f1 - f0);
        }
        // PSD in dB re (20 uPa)^2/Hz.
        let psd_db = self.self_noise_dba - pow_to_db(a_bw);
        let mut out = [0.0; N_BANDS];
        for (b, o) in out.iter_mut().enumerate() {
            *o = psd_db + pow_to_db(band_width_hz(BAND_CENTERS_HZ[b]));
        }
        out
    }
}

/// A uniform linear array (ULA) of identical capsules, steered broadside at
/// the drone by delay-and-sum. `mics == 1` is a single microphone.
///
/// The geometry mirrors `drone_doa::UlaGeometry` (mic count + spacing) without
/// taking a dependency on that crate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UlaArray {
    /// Number of microphones (>= 1).
    pub mics: usize,
    /// Inter-mic spacing, metres (ignored for a single mic).
    pub spacing_m: f64,
}

impl UlaArray {
    /// A single microphone.
    pub const SINGLE: UlaArray = UlaArray {
        mics: 1,
        spacing_m: 0.0,
    };

    /// Gain (linear power ratio, >= ~1) against spatially **uncorrelated**
    /// noise (self-noise, wind on separated capsules): `N`.
    pub fn uncorrelated_gain(&self) -> f64 {
        self.mics.max(1) as f64
    }

    /// Gain (linear power ratio) against a **3-D diffuse** noise field at
    /// `f_hz` for a uniformly weighted, broadside-steered delay-and-sum beam:
    ///
    /// `G = N^2 / sum_{i,j} sinc(k d_ij)`, `sinc(x) = sin(x)/x`.
    ///
    /// Tends to 1 when the aperture is much smaller than a wavelength and to
    /// `N` when the mics are many wavelengths apart.
    pub fn diffuse_gain(&self, f_hz: f64) -> f64 {
        let n = self.mics.max(1);
        if n == 1 {
            return 1.0;
        }
        let k = 2.0 * core::f64::consts::PI * f_hz / SPEED_OF_SOUND;
        let mut denom = 0.0;
        for i in 0..n {
            for j in 0..n {
                let d = (i as f64 - j as f64).abs() * self.spacing_m;
                let x = k * d;
                denom += if x.abs() < 1e-9 { 1.0 } else { sin(x) / x };
            }
        }
        // Coherence matrix is positive semi-definite, but guard anyway.
        let nn = (n * n) as f64;
        if denom <= 0.0 {
            nn
        } else {
            (nn / denom).max(1.0)
        }
    }
}

/// One full sensing scenario: the drone, the air, the site and the hardware.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scenario {
    pub source: Source,
    pub atmosphere: Atmosphere,
    /// Excess attenuation (+) or gain (-) of the propagation path, dB, applied
    /// to the signal in every band: ground effect, refraction, turbulence,
    /// directivity. Swept as an uncertainty band by the study.
    pub excess_atten_db: f64,
    pub environment: Environment,
    pub microphone: Microphone,
    pub array: UlaArray,
    /// Signal gain from placement (dB, e.g. +6 for a boundary / ground-plate
    /// mic where direct and reflected waves add coherently).
    pub placement_signal_db: f64,
    /// Ambient gain from placement (dB, e.g. +3 for a boundary mic: diffuse
    /// noise adds incoherently; negative for a quieter, shielded site).
    pub placement_ambient_db: f64,
}

/// Per-range band-resolved SNR breakdown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnrBreakdown {
    /// Broadband SNR over all modelled bands (plain power ratio), dB.
    pub broadband_db: f64,
    /// White-noise-equivalent SNR ([`white_equiv_snr`]), dB: the value the
    /// detector curves are looked up at.
    pub white_equiv_db: f64,
    /// Equivalent-SNR gain of optimal spectral weighting, dB (>= 0).
    pub band_select_gain_db: f64,
    /// Received A-weighted signal level, dB(A).
    pub signal_dba: f64,
    /// Effective noise level after array processing, dB(A).
    pub noise_dba: f64,
}

impl Scenario {
    /// Received unweighted signal band levels at range `r_m` (dB SPL).
    pub fn signal_band_levels(&self, r_m: f64) -> [f64; N_BANDS] {
        let r = r_m.max(1.0);
        let src = self.source.band_levels_1m();
        let mut out = [0.0; N_BANDS];
        for (b, o) in out.iter_mut().enumerate() {
            let alpha = self.atmosphere.alpha_db_per_m(BAND_CENTERS_HZ[b]);
            *o = src[b] - 20.0 * log10(r) - alpha * r - self.excess_atten_db
                + self.placement_signal_db;
        }
        out
    }

    /// Effective noise band levels after array processing (dB SPL, unweighted).
    pub fn noise_band_levels(&self) -> [f64; N_BANDS] {
        let amb = self.environment.ambient_band_levels();
        let wind = self
            .environment
            .wind_band_levels(self.microphone.windscreen_db);
        let selfn = self.microphone.self_noise_band_levels();
        let g_unc = self.array.uncorrelated_gain();
        let mut out = [0.0; N_BANDS];
        for (b, o) in out.iter_mut().enumerate() {
            let g_diff = self.array.diffuse_gain(BAND_CENTERS_HZ[b]);
            let p = db_to_pow(amb[b] + self.placement_ambient_db) / g_diff
                + (db_to_pow(wind[b]) + db_to_pow(selfn[b])) / g_unc;
            *o = pow_to_db(p);
        }
        out
    }

    /// Band-resolved SNR at range `r_m`.
    pub fn snr(&self, r_m: f64) -> SnrBreakdown {
        let s = self.signal_band_levels(r_m);
        let n = self.noise_band_levels();
        let mut sp = [0.0; N_BANDS];
        let mut np = [0.0; N_BANDS];
        let (mut s_a, mut n_a) = (0.0, 0.0);
        for b in 0..N_BANDS {
            sp[b] = db_to_pow(s[b]);
            np[b] = db_to_pow(n[b]);
            let w = db_to_pow(a_weight_db(BAND_CENTERS_HZ[b]));
            s_a += sp[b] * w;
            n_a += np[b] * w;
        }
        let s_tot: f64 = sp.iter().sum();
        let n_tot: f64 = np.iter().sum();
        SnrBreakdown {
            broadband_db: pow_to_db(s_tot / n_tot),
            white_equiv_db: pow_to_db(white_equiv_snr(&sp, &np)),
            band_select_gain_db: band_select_gain_db(&sp, &np),
            signal_dba: pow_to_db(s_a),
            noise_dba: pow_to_db(n_a),
        }
    }
}

/// Signal-power-weighted mean noise PSD (power per Hz) over the bands.
fn signal_weighted_noise_psd(sig_pow: &[f64; N_BANDS], noise_pow: &[f64; N_BANDS]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for b in 0..N_BANDS {
        num += sig_pow[b] * noise_pow[b] / band_width_hz(BAND_CENTERS_HZ[b]);
        den += sig_pow[b];
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// White-noise-equivalent SNR (linear) of a coloured-noise scene.
///
/// `drone-bench --snr` measures `Pd` against **white** noise spread over
/// `0 .. fs/2` ([`BENCH_BANDWIDTH_HZ`]). A detector keyed to the drone's
/// spectral structure (harmonics, band energy) only "sees" the noise where the
/// drone's energy is, so we replace the coloured noise by the white noise whose
/// PSD equals the **signal-power-weighted mean** of the real noise PSD:
///
/// `SNR_weq = S_total / (PSD_eq * B_bench)`, `PSD_eq = sum_b S_b n_b / sum_b S_b`.
///
/// Red ambient noise sitting on top of the drone's low harmonics thus counts
/// fully, while quiet high bands do not dilute it. This is what makes a
/// measured white-noise `Pd(SNR)` curve transferable to a real site.
pub fn white_equiv_snr(sig_pow: &[f64; N_BANDS], noise_pow: &[f64; N_BANDS]) -> f64 {
    let psd = signal_weighted_noise_psd(sig_pow, noise_pow);
    let s: f64 = sig_pow.iter().sum();
    if psd <= 0.0 {
        f64::INFINITY
    } else {
        s / (psd * BENCH_BANDWIDTH_HZ)
    }
}

/// Equivalent-SNR gain (dB, >= 0) of **optimal spectral weighting** (listen
/// where the drone-to-noise ratio is best) over the signal-weighted baseline.
///
/// For a Gaussian signal in Gaussian noise the optimal (Eckart) detector's
/// deflection is `d^2 ~ T sum_b B_b (s_b / n_b)^2` (PSDs `s`, `n`). We express
/// it as an equivalent white PSD `n_opt = sqrt(sum B s^2 / sum B (s/n)^2)` and
/// report `10 log10(PSD_eq / n_opt)`. It is an idealised upper bound: the
/// detector must know the drone and noise spectra (adaptive whitening /
/// band selection around blade-pass harmonics approximates it).
pub fn band_select_gain_db(sig_pow: &[f64; N_BANDS], noise_pow: &[f64; N_BANDS]) -> f64 {
    let psd_eq = signal_weighted_noise_psd(sig_pow, noise_pow);
    let (mut a, mut b2) = (0.0, 0.0);
    for b in 0..N_BANDS {
        let bw = band_width_hz(BAND_CENTERS_HZ[b]);
        let s = sig_pow[b] / bw;
        let n = noise_pow[b] / bw;
        if n > 0.0 {
            a += bw * s * s;
            b2 += bw * (s / n) * (s / n);
        }
    }
    if a <= 0.0 || b2 <= 0.0 || psd_eq <= 0.0 {
        return 0.0;
    }
    let n_opt = sqrt(a / b2);
    (10.0 * log10(psd_eq / n_opt)).max(0.0)
}

/// Equivalent-SNR gain (dB) of integrating over `t_s` seconds instead of the
/// reference window [`INTEGRATION_REF_S`]: `5 log10(t / t_ref)`.
///
/// This is the incoherent (energy-detector) law `d ~ sqrt(B T)`: doubling the
/// window buys 1.5 dB. It assumes the drone stays put in range and the noise
/// stays stationary over the window, which is why the study caps `t`.
/// Coherent tracking of a stable blade-pass tone could gain more, but drone
/// rpm wanders constantly, so we do not count on it.
pub fn integration_gain_db(t_s: f64) -> f64 {
    if t_s <= 0.0 {
        return f64::NEG_INFINITY;
    }
    5.0 * log10(t_s / INTEGRATION_REF_S)
}

/// Reference detector curve: `Pd = ceiling / (1 + exp(-(snr - snr50) / width))`.
///
/// `snr50` is the SNR (dB) at which `Pd` reaches half the ceiling; `width_db`
/// sets the steepness; `ceiling` caps `Pd` at the detector's measured recall
/// on unseen drones (it never reaches 1 in honest evaluation).
pub fn logistic_pd(snr_db: f64, snr50_db: f64, width_db: f64, ceiling: f64) -> f64 {
    ceiling / (1.0 + exp(-(snr_db - snr50_db) / width_db.max(1e-6)))
}

/// Piecewise-linear `Pd(SNR)` through measured `(snr_db, pd)` points, which
/// must be sorted by `snr_db` ascending. Clamped flat outside the range.
pub fn interp_pd(points: &[(f64, f64)], snr_db: f64) -> f64 {
    match points.len() {
        0 => 0.0,
        1 => points[0].1,
        _ => {
            if snr_db <= points[0].0 {
                return points[0].1;
            }
            let last = points[points.len() - 1];
            if snr_db >= last.0 {
                return last.1;
            }
            for w in points.windows(2) {
                let (x0, y0) = w[0];
                let (x1, y1) = w[1];
                if snr_db >= x0 && snr_db <= x1 {
                    let t = if x1 > x0 {
                        (snr_db - x0) / (x1 - x0)
                    } else {
                        0.0
                    };
                    return y0 + t * (y1 - y0);
                }
            }
            last.1
        }
    }
}

/// Detection options layered on top of the physical SNR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectOptions {
    /// Integration window, seconds.
    pub integration_s: f64,
    /// Apply the best-band pre-filter gain.
    pub band_select: bool,
}

impl Default for DetectOptions {
    fn default() -> Self {
        Self {
            integration_s: INTEGRATION_REF_S,
            band_select: false,
        }
    }
}

/// Effective SNR (dB) fed to the detector curve at range `r_m`.
pub fn effective_snr_db(scn: &Scenario, opts: &DetectOptions, r_m: f64) -> f64 {
    let s = scn.snr(r_m);
    let mut e = s.white_equiv_db + integration_gain_db(opts.integration_s);
    if opts.band_select {
        e += s.band_select_gain_db;
    }
    e
}

/// Farthest range (m) in `[r_min, r_max]` at which `pd(effective SNR) >= pd_target`.
///
/// Scans a log-spaced grid from far to near (robust to a non-monotone
/// measured curve) and refines the crossing by bisection. Returns `None` if
/// the target is not met even at `r_min`, and `r_max` if it is met there.
pub fn detection_range_m<F: Fn(f64) -> f64>(
    scn: &Scenario,
    opts: &DetectOptions,
    pd: F,
    pd_target: f64,
    r_min: f64,
    r_max: f64,
) -> Option<f64> {
    let ok = |r: f64| pd(effective_snr_db(scn, opts, r)) >= pd_target;
    if ok(r_max) {
        return Some(r_max);
    }
    let steps = 400;
    let (lo, hi) = (log10(r_min), log10(r_max));
    let at = |i: usize| pow(10.0, lo + (hi - lo) * i as f64 / steps as f64);
    // Outermost grid point that meets the target.
    let mut found = None;
    for i in (0..steps).rev() {
        if ok(at(i)) {
            found = Some(i);
            break;
        }
    }
    let i = found?;
    let (mut a, mut b) = (at(i), at(i + 1)); // ok(a), !ok(b)
    for _ in 0..50 {
        let m = sqrt(a * b);
        if ok(m) {
            a = m;
        } else {
            b = m;
        }
    }
    Some(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn iso9613_matches_reference_table() {
        // ISO 9613-2 Table 2, 20 degC / 70 % RH, dB/km at octave centres.
        let atm = Atmosphere {
            temp_c: 20.0,
            rel_humidity_pct: 70.0,
            pressure_kpa: 101.325,
        };
        for &(f, want) in &[(500.0, 2.8), (1000.0, 5.0), (2000.0, 9.0), (4000.0, 22.9)] {
            let got = atm.alpha_db_per_m(f) * 1000.0;
            assert!(
                close(got, want, 0.06 * want + 0.1),
                "{f} Hz: {got} vs {want}"
            );
        }
        // 10 degC / 70 % RH row.
        let cold = Atmosphere {
            temp_c: 10.0,
            ..atm
        };
        for &(f, want) in &[(1000.0, 3.7), (2000.0, 9.7), (4000.0, 32.8)] {
            let got = cold.alpha_db_per_m(f) * 1000.0;
            assert!(
                close(got, want, 0.06 * want + 0.1),
                "{f} Hz: {got} vs {want}"
            );
        }
    }

    #[test]
    fn a_weighting_known_points() {
        assert!(close(a_weight_db(1000.0), 0.0, 0.05));
        assert!(close(a_weight_db(100.0), -19.1, 0.1));
        assert!(close(a_weight_db(4000.0), 1.0, 0.1));
    }

    #[test]
    fn source_and_ambient_levels_hit_their_a_weighted_totals() {
        let src = Source { lwa_db: 81.0 };
        let lv = src.band_levels_1m();
        let mut a = [0.0; N_BANDS];
        for b in 0..N_BANDS {
            a[b] = lv[b] + a_weight_db(BAND_CENTERS_HZ[b]);
        }
        assert!(close(sum_db(&a), 81.0 - POWER_TO_SPL_1M_DB, 1e-6));

        let env = Environment {
            ambient_laeq_db: 48.0,
            wind_mps: 0.0,
        };
        let amb = env.ambient_band_levels();
        for b in 0..N_BANDS {
            a[b] = amb[b] + a_weight_db(BAND_CENTERS_HZ[b]);
        }
        assert!(close(sum_db(&a), 48.0, 1e-6));
        assert!(env.wind_band_levels(0.0).iter().all(|l| l.is_infinite()));
    }

    #[test]
    fn self_noise_is_white_and_below_its_broadband_total() {
        let mic = Microphone {
            self_noise_dba: 33.0,
            windscreen_db: 0.0,
        };
        let lv = mic.self_noise_band_levels();
        // White: band level grows with band width, +1 dB per third-octave.
        assert!(close(lv[11] - lv[10], 10.0 * log10(1250.0 / 1000.0), 1e-9));
        // Our bands cover only part of 20 Hz-20 kHz, so their A-sum is lower.
        let mut a = [0.0; N_BANDS];
        for b in 0..N_BANDS {
            a[b] = lv[b] + a_weight_db(BAND_CENTERS_HZ[b]);
        }
        let s = sum_db(&a);
        assert!(s < 33.0 && s > 29.0, "{s}");
    }

    #[test]
    fn diffuse_gain_limits() {
        let tiny = UlaArray {
            mics: 8,
            spacing_m: 0.001,
        };
        assert!(tiny.diffuse_gain(200.0) < 1.01);
        let wide = UlaArray {
            mics: 8,
            spacing_m: 5.0,
        };
        assert!(close(
            pow_to_db(wide.diffuse_gain(4000.0)),
            pow_to_db(8.0),
            0.3
        ));
        // Half-wavelength spacing: sinc(k d) = sin(pi m)/(pi m) = 0 off-diagonal, gain = N.
        let half = UlaArray {
            mics: 4,
            spacing_m: SPEED_OF_SOUND / 1000.0 / 2.0,
        };
        assert!(close(half.diffuse_gain(1000.0), 4.0, 1e-6));
        assert_eq!(UlaArray::SINGLE.diffuse_gain(500.0), 1.0);
        assert_eq!(half.uncorrelated_gain(), 4.0);
    }

    fn base() -> Scenario {
        Scenario {
            source: Source { lwa_db: 81.0 },
            atmosphere: Atmosphere::default(),
            excess_atten_db: 0.0,
            environment: Environment {
                ambient_laeq_db: 48.0,
                wind_mps: 0.0,
            },
            microphone: Microphone {
                self_noise_dba: 33.0,
                windscreen_db: 0.0,
            },
            array: UlaArray::SINGLE,
            placement_signal_db: 0.0,
            placement_ambient_db: 0.0,
        }
    }

    #[test]
    fn snr_falls_at_least_6db_per_doubling() {
        let s = base();
        let mut prev = s.snr(10.0).broadband_db;
        let mut r = 20.0;
        while r < 2000.0 {
            let cur = s.snr(r).broadband_db;
            assert!(prev - cur >= 6.0 - 1e-9, "r {r}: {prev} -> {cur}");
            prev = cur;
            r *= 2.0;
        }
    }

    #[test]
    fn quieter_site_and_bigger_array_extend_range() {
        let pd = |snr: f64| logistic_pd(snr, -10.0, 3.0, 0.87);
        let o = DetectOptions::default();
        let r0 = detection_range_m(&base(), &o, pd, 0.5, 1.0, 20_000.0).unwrap();
        let mut quiet = base();
        quiet.environment.ambient_laeq_db = 35.0;
        let r_q = detection_range_m(&quiet, &o, pd, 0.5, 1.0, 20_000.0).unwrap();
        assert!(r_q > 2.0 * r0, "{r_q} vs {r0}");
        let mut arr = base();
        arr.array = UlaArray {
            mics: 8,
            spacing_m: 0.15,
        };
        let r_a = detection_range_m(&arr, &o, pd, 0.5, 1.0, 20_000.0).unwrap();
        assert!(r_a > r0);
        // Longer integration and band selection never hurt.
        let long = DetectOptions {
            integration_s: 4.0,
            band_select: true,
        };
        let r_l = detection_range_m(&base(), &long, pd, 0.5, 1.0, 20_000.0).unwrap();
        assert!(r_l >= r0);
    }

    #[test]
    fn range_solver_hits_the_crossing() {
        let s = base();
        let o = DetectOptions::default();
        let pd = |snr: f64| logistic_pd(snr, -10.0, 3.0, 0.87);
        let r = detection_range_m(&s, &o, pd, 0.5, 1.0, 20_000.0).unwrap();
        assert!(close(pd(effective_snr_db(&s, &o, r)), 0.5, 1e-3));
        // Impossible target.
        assert!(detection_range_m(&s, &o, pd, 0.95, 1.0, 20_000.0).is_none());
    }

    #[test]
    fn white_equiv_matches_broadband_under_white_noise() {
        // White noise: band power proportional to band width.
        let mut sp = [0.0; N_BANDS];
        let mut np = [0.0; N_BANDS];
        let mut bw_tot = 0.0;
        for b in 0..N_BANDS {
            let bw = band_width_hz(BAND_CENTERS_HZ[b]);
            bw_tot += bw;
            np[b] = 1e-3 * bw;
            sp[b] = 1.0 / (b as f64 + 1.0);
        }
        let s: f64 = sp.iter().sum();
        let n: f64 = np.iter().sum();
        let weq = white_equiv_snr(&sp, &np);
        let want = (s / n) * bw_tot / BENCH_BANDWIDTH_HZ;
        assert!(close(weq, want, 1e-9 * want));
        // Over a flat floor, optimal weighting gains nothing.
        assert!(close(band_select_gain_db(&sp, &np), 0.0, 1e-9));
        // Red noise piled on the drone's band hurts the white-equivalent SNR
        // more than the plain power ratio suggests.
        let mut red = np;
        red[0] *= 1000.0;
        let mut sig_low = [1e-9; N_BANDS];
        sig_low[0] = 1.0;
        let plain = 1.0 / red.iter().sum::<f64>();
        assert!(white_equiv_snr(&sig_low, &red) < plain);
        // ...and then listening away from the red noise helps.
        let mut sig_wide = sp;
        sig_wide[0] = 1.0;
        assert!(band_select_gain_db(&sig_wide, &red) > 0.0);
    }

    #[test]
    fn interp_and_gains() {
        let pts = [(-20.0, 0.1), (0.0, 0.5), (20.0, 0.9)];
        assert!(close(interp_pd(&pts, -30.0), 0.1, 1e-12));
        assert!(close(interp_pd(&pts, 10.0), 0.7, 1e-12));
        assert!(close(interp_pd(&pts, 99.0), 0.9, 1e-12));
        assert!(close(integration_gain_db(2.0), 1.505, 1e-3));
        let s = base().snr(100.0);
        assert!(s.band_select_gain_db >= 0.0);
        assert!(close(band_width_hz(1000.0), 231.6, 0.1));
    }
}
