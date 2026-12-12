//! Ground reflection: plane-wave and spherical-wave reflection factors for a
//! locally reacting ground with a Delany-Bazley impedance.
//!
//! All formulas here use the physics time convention `exp(-i w t)` (the one the
//! outdoor-sound literature writes them in); [`GroundModel::reflection_factor`]
//! returns the factor converted to the `exp(+i w t)` convention the FIR design
//! in [`crate::propagate`] uses (complex conjugate).
//!
//! - **Impedance** (Delany and Bazley 1970, one-parameter form with the
//!   effective flow resistivity `sigma` in kPa s m^-2):
//!   `Z(f) = 1 + 9.08 (f/sigma)^-0.75 + i 11.9 (f/sigma)^-0.73`
//!   (normalised by the air impedance `rho c`). The fit was made for
//!   `0.01 < rho f / sigma_SI < 1`; outside that range it is an extrapolation.
//! - **Plane-wave coefficient**, locally reacting surface, angle of incidence
//!   `theta` from the normal: `Rp = (Z cos(theta) - 1) / (Z cos(theta) + 1)`.
//! - **Spherical-wave reflection factor** (Weyl-van der Pol form, as used for
//!   vehicle pass-bys by Damiano et al., EURASIP J. Audio Speech Music
//!   Process. 2024): `Q = Rp + (1 - Rp) F(w)` with the
//!   boundary-loss factor `F(w) = 1 + i sqrt(pi) w W(w)`, `W` the Faddeeva
//!   function `W(z) = exp(-z^2) erfc(-i z)`, and the numerical distance
//!   `w^2 = i k R2 (1 + cos(theta)/Z - sqrt(1 - 1/Z^2) sin(theta))`
//!   (`k = 2 pi f / c`, `R2` the image-path length). The square-root branch is
//!   chosen to agree with the near-grazing form
//!   `w = sqrt(i k R2 / 2) (cos(theta) + 1/Z)`.

use libm::{exp, pow, sqrt};

use crate::dsp::Complex;

/// Effective flow resistivity of dense asphalt, kPa s m^-2 (hard ground class).
pub const SIGMA_ASPHALT_KPA: f64 = 20_000.0;

/// Effective flow resistivity of normal uncompacted ground / grass /
/// pasture, kPa s m^-2. A commonly quoted ground-class value; it varies a lot
/// with soil moisture and compaction and has **not** been verified against
/// our own measurements.
pub const SIGMA_GRASS_KPA: f64 = 200.0;

/// Ground plane at `z = 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
#[cfg_attr(feature = "std", serde(tag = "kind", rename_all = "snake_case"))]
pub enum GroundModel {
    /// Acoustically rigid ground: `Q = 1` at every frequency and angle.
    Rigid,
    /// Locally reacting ground with a Delany-Bazley impedance and the
    /// spherical-wave reflection factor.
    DelanyBazley {
        /// Effective flow resistivity, kPa s m^-2.
        sigma_kpa: f64,
    },
}

impl GroundModel {
    /// Asphalt preset (`sigma` = 20000 kPa s m^-2).
    pub fn asphalt() -> Self {
        GroundModel::DelanyBazley {
            sigma_kpa: SIGMA_ASPHALT_KPA,
        }
    }

    /// Grass preset (`sigma` = 200 kPa s m^-2; needs verification).
    pub fn grass() -> Self {
        GroundModel::DelanyBazley {
            sigma_kpa: SIGMA_GRASS_KPA,
        }
    }

    /// Short name for labels.
    pub fn name(&self) -> &'static str {
        match self {
            GroundModel::Rigid => "rigid",
            GroundModel::DelanyBazley { sigma_kpa } if *sigma_kpa >= 5000.0 => "asphalt",
            GroundModel::DelanyBazley { .. } => "soft",
        }
    }

    /// True if the factor is the same at every frequency (no filter needed).
    pub fn is_frequency_independent(&self) -> bool {
        matches!(self, GroundModel::Rigid)
    }

    /// Reflection factor at `f_hz` for incidence `cos_theta` (from the
    /// normal), image-path length `r2_m` and speed of sound `c`, in the
    /// `exp(+i w t)` convention.
    pub fn reflection_factor(&self, f_hz: f64, cos_theta: f64, r2_m: f64, c: f64) -> Complex {
        match self {
            GroundModel::Rigid => Complex::ONE,
            GroundModel::DelanyBazley { sigma_kpa } => {
                let q = spherical_q(f_hz, cos_theta, r2_m, c, *sigma_kpa);
                Complex::new(q.re, -q.im)
            }
        }
    }
}

/// Delany-Bazley normalised impedance (`exp(-i w t)` convention).
pub fn delany_bazley(f_hz: f64, sigma_kpa: f64) -> Complex {
    let x = (f_hz / sigma_kpa).max(1e-9);
    Complex::new(1.0 + 9.08 * pow(x, -0.75), 11.9 * pow(x, -0.73))
}

/// Plane-wave reflection coefficient of a locally reacting surface.
pub fn plane_wave_rp(z: Complex, cos_theta: f64) -> Complex {
    let zc = z.scale(cos_theta);
    zc.sub(Complex::ONE).div(zc.add(Complex::ONE))
}

/// Principal complex square root.
pub fn csqrt(z: Complex) -> Complex {
    let r = z.abs();
    let re = sqrt(((r + z.re) / 2.0).max(0.0));
    let im = sqrt(((r - z.re) / 2.0).max(0.0));
    Complex::new(re, if z.im < 0.0 { -im } else { im })
}

fn cexp(z: Complex) -> Complex {
    let e = exp(z.re);
    Complex::new(e * libm::cos(z.im), e * libm::sin(z.im))
}

/// Faddeeva function `W(z) = exp(-z^2) erfc(-i z)`.
///
/// For `|z| < 4`: the everywhere-convergent power series
/// `W(z) = sum_n (i z)^n / Gamma(n/2 + 1)`. For larger `|z|` in the upper
/// half plane: the Laplace continued fraction
/// `W(z) = (i / sqrt(pi)) / (z - (1/2) / (z - (2/2) / (z - (3/2) / ...)))`.
/// The lower half plane uses the reflection `W(z) = 2 exp(-z^2) - W(-z)`.
pub fn faddeeva(z: Complex) -> Complex {
    let sqrt_pi = sqrt(core::f64::consts::PI);
    if z.abs() < 4.0 {
        let iz = Complex::new(-z.im, z.re);
        let iz2 = iz.mul(iz);
        // Even and odd chains: t_n = t_{n-2} (iz)^2 / (n/2).
        let mut t_even = Complex::ONE;
        let mut t_odd = iz.scale(2.0 / sqrt_pi);
        let mut sum = t_even.add(t_odd);
        for n in 2..400usize {
            let half = n as f64 / 2.0;
            let term = if n % 2 == 0 {
                t_even = t_even.mul(iz2).scale(1.0 / half);
                t_even
            } else {
                t_odd = t_odd.mul(iz2).scale(1.0 / half);
                t_odd
            };
            sum = sum.add(term);
            if n > 8 && term.abs() < 1e-17 * sum.abs().max(1e-300) {
                break;
            }
        }
        return sum;
    }
    if z.im < 0.0 {
        let neg = Complex::new(-z.re, -z.im);
        let e = cexp(z.mul(z).scale(-1.0)).scale(2.0);
        return e.sub(faddeeva(neg));
    }
    // Fewer terms suffice far from the origin.
    let terms = if z.abs() > 10.0 { 80 } else { 400 };
    let mut d = z;
    for k in (1..=terms).rev() {
        d = z.sub(Complex::new(k as f64 / 2.0, 0.0).div(d));
    }
    Complex::new(0.0, 1.0 / sqrt_pi).div(d)
}

/// Boundary-loss factor `F(w) = 1 + i sqrt(pi) w W(w)`.
pub fn boundary_loss(w: Complex) -> Complex {
    let i_sqrt_pi = Complex::new(0.0, sqrt(core::f64::consts::PI));
    Complex::ONE.add(i_sqrt_pi.mul(w).mul(faddeeva(w)))
}

/// Spherical-wave reflection factor `Q` (`exp(-i w t)` convention).
pub fn spherical_q(f_hz: f64, cos_theta: f64, r2_m: f64, c: f64, sigma_kpa: f64) -> Complex {
    if f_hz <= 0.0 {
        return Complex::ONE;
    }
    let z = delany_bazley(f_hz, sigma_kpa);
    let beta = Complex::ONE.div(z);
    let cos_t = cos_theta.clamp(0.0, 1.0);
    let sin_t = sqrt((1.0 - cos_t * cos_t).max(0.0));
    let rp = plane_wave_rp(z, cos_t);
    let k = 2.0 * core::f64::consts::PI * f_hz / c;
    let ikr = Complex::new(0.0, k * r2_m);
    let root = csqrt(Complex::ONE.sub(beta.mul(beta)));
    let w2 = ikr.mul(Complex::ONE.add(beta.scale(cos_t)).sub(root.scale(sin_t)));
    let w_a = csqrt(ikr.scale(0.5)).mul(beta.add(Complex::new(cos_t, 0.0)));
    let mut w = csqrt(w2);
    if w.sub(w_a).abs() > w.add(w_a).abs() {
        w = Complex::new(-w.re, -w.im);
    }
    rp.add(Complex::ONE.sub(rp).mul(boundary_loss(w)))
}

/// Excess attenuation (dB, positive = gain over free field) of direct plus
/// reflected path for a pure tone: `20 log10 |1 + Q (R1/R2) e^{i k (R2 - R1)}|`.
pub fn excess_attenuation_db(
    ground: &GroundModel,
    f_hz: f64,
    r1: f64,
    r2: f64,
    cos_theta: f64,
    c: f64,
) -> f64 {
    let q = ground.reflection_factor(f_hz, cos_theta, r2, c);
    // exp(+i w t) convention: a delay of dt multiplies by exp(-i w dt).
    let k = 2.0 * core::f64::consts::PI * f_hz / c;
    let ph = Complex::new(libm::cos(k * (r2 - r1)), -libm::sin(k * (r2 - r1)));
    let total = Complex::ONE.add(q.mul(ph).scale(r1 / r2));
    20.0 * libm::log10(total.abs().max(1e-300))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Complex, re: f64, im: f64, tol: f64) -> bool {
        (a.re - re).abs() < tol && (a.im - im).abs() < tol
    }

    #[test]
    fn faddeeva_matches_reference_values() {
        // W(0) = 1; W(i) = e erfc(1); W(1) = e^-1 + i 2/sqrt(pi) D(1), D = Dawson.
        assert!(close(faddeeva(Complex::new(0.0, 0.0)), 1.0, 0.0, 1e-14));
        assert!(close(
            faddeeva(Complex::new(0.0, 1.0)),
            0.427_583_576_155_807,
            0.0,
            1e-12
        ));
        assert!(close(
            faddeeva(Complex::new(1.0, 0.0)),
            0.367_879_441_171_442,
            0.607_157_705_841_394,
            1e-12
        ));
        // Continued-fraction region: W(5i) = erfcx(5), W(5) ~ i 2/sqrt(pi) D(5).
        assert!(close(
            faddeeva(Complex::new(0.0, 5.0)),
            0.110_704_637_733_069,
            0.0,
            1e-10
        ));
        assert!(close(
            faddeeva(Complex::new(5.0, 0.0)),
            1.388e-11,
            0.115_245_962_4,
            2e-9
        ));
        // The two methods agree across the switch radius.
        let a = faddeeva(Complex::new(2.8, 2.8));
        let b = {
            let z = Complex::new(2.8, 2.8);
            let mut d = z;
            for k in (1..=2000).rev() {
                d = z.sub(Complex::new(k as f64 / 2.0, 0.0).div(d));
            }
            Complex::new(0.0, 1.0 / core::f64::consts::PI.sqrt()).div(d)
        };
        assert!(a.sub(b).abs() < 1e-9, "{a:?} vs {b:?}");
    }

    #[test]
    fn hard_ground_limit_is_a_perfect_mirror() {
        // sigma -> infinity: Q -> 1 at every angle and frequency.
        for &ct in &[0.01, 0.3, 0.9] {
            for &f in &[100.0, 1000.0, 4000.0] {
                let q = spherical_q(f, ct, 50.0, 340.0, 1e9);
                assert!(close(q, 1.0, 0.0, 2e-3), "f {f} ct {ct}: {q:?}");
            }
        }
    }

    #[test]
    fn grazing_soft_ground_rp_to_minus_one_but_q_near_one_at_low_frequency() {
        let ct = 0.002; // near grazing
        let z = delany_bazley(100.0, SIGMA_GRASS_KPA);
        let rp = plane_wave_rp(z, ct);
        assert!(rp.re < -0.9, "Rp {rp:?}");
        let q = spherical_q(30.0, ct, 100.0, 340.0, SIGMA_GRASS_KPA);
        assert!(q.re > 0.7, "Q at 30 Hz {q:?}");
    }

    #[test]
    fn grass_has_a_ground_effect_dip_at_mid_frequencies_asphalt_does_not() {
        // Source and receiver 1.5 m high, 50 m apart: the rigid-ground comb
        // notch sits at c / (2 dR) ~ 1.9 kHz. Grass pulls a dip down to a few
        // hundred Hz; asphalt behaves almost like rigid ground below 1 kHz.
        let (hs, hr, d) = (1.5, 1.5, 50.0);
        let r1 = sqrt(d * d + (hs - hr) * (hs - hr));
        let r2 = sqrt(d * d + (hs + hr) * (hs + hr));
        let ct = (hs + hr) / r2;
        let c = 340.0;
        let ea = |g: &GroundModel, f: f64| excess_attenuation_db(g, f, r1, r2, ct, c);
        let grass = GroundModel::grass();
        let asphalt = GroundModel::asphalt();
        // Low frequency: both near +6 dB (pressure doubling).
        assert!(ea(&grass, 30.0) > 4.0, "grass 30 Hz {}", ea(&grass, 30.0));
        assert!(ea(&asphalt, 30.0) > 5.5);
        let grass_min = (20..120)
            .map(|i| ea(&grass, i as f64 * 10.0))
            .fold(f64::INFINITY, f64::min);
        assert!(grass_min < -10.0, "grass dip {grass_min} dB");
        let asphalt_min = (20..100)
            .map(|i| ea(&asphalt, i as f64 * 10.0))
            .fold(f64::INFINITY, f64::min);
        // Even asphalt is not a perfect mirror this close to grazing, but it
        // stays far from the soft-ground dip.
        assert!(asphalt_min > 0.0, "asphalt below 1 kHz {asphalt_min} dB");
        assert!(asphalt_min > grass_min + 10.0);
    }
}
