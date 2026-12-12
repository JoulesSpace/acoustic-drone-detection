//! Scene geometry: positions, source trajectories, microphone arrays and the
//! retarded-time solve that links them.
//!
//! Coordinates are metres in a right-handed frame with the ground plane at
//! `z = 0` and `z` up. Azimuth is measured in the horizontal plane from `+x`
//! towards `+y`; elevation is positive above the horizontal through the array
//! centre.

use alloc::string::String;
use alloc::vec::Vec;

use libm::{atan2, cos, sin, sqrt};

use crate::rng::Rng;

const TAU: f64 = 2.0 * core::f64::consts::PI;

/// A point or vector in metres.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[allow(clippy::should_implement_trait)]
impl Vec3 {
    pub const ZERO: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    pub fn scale(self, k: f64) -> Self {
        Self::new(self.x * k, self.y * k, self.z * k)
    }

    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn norm(self) -> f64 {
        sqrt(self.dot(self))
    }

    /// Mirror image in the ground plane `z = 0`.
    pub fn mirror_z(self) -> Self {
        Self::new(self.x, self.y, -self.z)
    }

    /// Rotate about the vertical axis by `yaw` radians.
    pub fn rotate_z(self, yaw: f64) -> Self {
        let (s, c) = (sin(yaw), cos(yaw));
        Self::new(c * self.x - s * self.y, s * self.x + c * self.y, self.z)
    }
}

/// One sinusoidal component of a hover drift: `amp * sin(2 pi f t + phase)`
/// per axis.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct DriftTerm {
    pub amp: Vec3,
    pub freq_hz: f64,
    pub phase: f64,
}

/// Where the source is at (emission) time `t`, in seconds from clip start.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
#[cfg_attr(feature = "std", serde(tag = "kind", rename_all = "snake_case"))]
pub enum Trajectory {
    /// Fixed position.
    Static { pos: Vec3 },
    /// Straight line at constant velocity: `start + velocity * t`.
    Linear { start: Vec3, velocity: Vec3 },
    /// Hover around `centre` with a smooth drift made of a few slow sinusoids
    /// (evaluable in closed form at any time, with an analytic velocity).
    Hover { centre: Vec3, terms: Vec<DriftTerm> },
}

impl Trajectory {
    /// Straight-line flyby: closest point `closest`, unit-free `direction`
    /// (normalised internally), `speed_mps`, passing `closest` at `t_closest_s`.
    pub fn flyby(closest: Vec3, direction: Vec3, speed_mps: f64, t_closest_s: f64) -> Self {
        let d = direction.scale(1.0 / direction.norm().max(1e-12));
        let v = d.scale(speed_mps);
        Trajectory::Linear {
            start: closest.sub(v.scale(t_closest_s)),
            velocity: v,
        }
    }

    /// Hover at `centre` with a drift of roughly `drift_m` RMS per horizontal
    /// axis (a third of that vertically) and periods of 2-20 s.
    pub fn hover(centre: Vec3, drift_m: f64, seed: u64) -> Self {
        let mut rng = Rng::stream(seed, 0x40e1);
        let terms = (0..3)
            .map(|_| {
                let a = drift_m * 0.8;
                DriftTerm {
                    amp: Vec3::new(
                        rng.uniform(-a, a),
                        rng.uniform(-a, a),
                        rng.uniform(-a, a) / 3.0,
                    ),
                    freq_hz: rng.log_uniform(0.05, 0.5),
                    phase: rng.uniform(0.0, TAU),
                }
            })
            .collect();
        Trajectory::Hover { centre, terms }
    }

    /// Position at time `t` (s).
    pub fn position(&self, t: f64) -> Vec3 {
        match self {
            Trajectory::Static { pos } => *pos,
            Trajectory::Linear { start, velocity } => start.add(velocity.scale(t)),
            Trajectory::Hover { centre, terms } => {
                let mut p = *centre;
                for d in terms {
                    p = p.add(d.amp.scale(sin(TAU * d.freq_hz * t + d.phase)));
                }
                p
            }
        }
    }

    /// Velocity at time `t` (m/s).
    pub fn velocity(&self, t: f64) -> Vec3 {
        match self {
            Trajectory::Static { .. } => Vec3::ZERO,
            Trajectory::Linear { velocity, .. } => *velocity,
            Trajectory::Hover { terms, .. } => {
                let mut v = Vec3::ZERO;
                for d in terms {
                    let w = TAU * d.freq_hz;
                    v = v.add(d.amp.scale(w * cos(w * t + d.phase)));
                }
                v
            }
        }
    }
}

/// Microphone positions relative to the array centre.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct MicArray {
    /// Short description (`mono`, `ula:4:0.05`, ...), kept for the manifest.
    pub spec: String,
    /// Offsets from the array centre, metres.
    pub offsets: Vec<Vec3>,
}

impl MicArray {
    /// A single omnidirectional microphone.
    pub fn mono() -> Self {
        Self {
            spec: "mono".into(),
            offsets: alloc::vec![Vec3::ZERO],
        }
    }

    /// Uniform linear array of `n` mics spaced `d` metres along `x`, centred.
    pub fn ula(n: usize, d: f64) -> Self {
        let n = n.max(1);
        let c = (n as f64 - 1.0) / 2.0;
        Self {
            spec: alloc::format!("ula:{n}:{d}"),
            offsets: (0..n)
                .map(|i| Vec3::new((i as f64 - c) * d, 0.0, 0.0))
                .collect(),
        }
    }

    /// Uniform circular array of `n` mics on radius `r` in the horizontal plane.
    pub fn uca(n: usize, r: f64) -> Self {
        let n = n.max(1);
        Self {
            spec: alloc::format!("uca:{n}:{r}"),
            offsets: (0..n)
                .map(|i| {
                    let a = TAU * i as f64 / n as f64;
                    Vec3::new(r * cos(a), r * sin(a), 0.0)
                })
                .collect(),
        }
    }

    /// Parse `mono`, `ula:N:SPACING`, `uca:N:RADIUS` or an explicit list
    /// `x,y,z;x,y,z;...` (metres, relative to the array centre).
    pub fn parse(s: &str) -> Result<Self, String> {
        let s = s.trim();
        let num = |t: &str| -> Result<f64, String> {
            t.trim()
                .parse::<f64>()
                .map_err(|_| alloc::format!("bad number '{t}' in mic geometry"))
        };
        if s.eq_ignore_ascii_case("mono") {
            return Ok(Self::mono());
        }
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() == 3 && (parts[0] == "ula" || parts[0] == "uca") {
            let n = parts[1]
                .trim()
                .parse::<usize>()
                .map_err(|_| alloc::format!("bad mic count '{}'", parts[1]))?;
            if n == 0 || n > 64 {
                return Err("mic count must be 1..=64".into());
            }
            let d = num(parts[2])?;
            return Ok(if parts[0] == "ula" {
                Self::ula(n, d)
            } else {
                Self::uca(n, d)
            });
        }
        let mut offsets = Vec::new();
        for p in s.split(';').filter(|p| !p.trim().is_empty()) {
            let c: Vec<&str> = p.split(',').collect();
            if c.len() != 3 {
                return Err(alloc::format!("mic position '{p}' needs x,y,z"));
            }
            offsets.push(Vec3::new(num(c[0])?, num(c[1])?, num(c[2])?));
        }
        if offsets.is_empty() {
            return Err("empty mic geometry".into());
        }
        Ok(Self {
            spec: s.into(),
            offsets,
        })
    }
}

/// Everything geometric about one capture: microphones, source path and the
/// source's heading (body yaw, which places the rotors around the centre).
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// Absolute microphone positions (z > 0 above the ground plane).
    pub mics: Vec<Vec3>,
    /// Source (body centre) trajectory.
    pub trajectory: Trajectory,
    /// Body yaw in radians (body `+x` = front, rotated by this about `z`).
    pub yaw_rad: f64,
}

impl Scene {
    /// Place `array` with its centre at `centre`.
    pub fn new(array: &MicArray, centre: Vec3, trajectory: Trajectory, yaw_rad: f64) -> Self {
        Self {
            mics: array.offsets.iter().map(|o| centre.add(*o)).collect(),
            trajectory,
            yaw_rad,
        }
    }

    /// Mean of the microphone positions.
    pub fn array_centre(&self) -> Vec3 {
        let n = self.mics.len().max(1) as f64;
        self.mics
            .iter()
            .fold(Vec3::ZERO, |a, m| a.add(*m))
            .scale(1.0 / n)
    }

    /// World position and velocity at time `t` of a point fixed in the body
    /// frame at `offset` (yaw is constant, so the velocity is the body's).
    pub fn emitter_state(&self, offset: Vec3, t: f64) -> (Vec3, Vec3) {
        (
            self.trajectory
                .position(t)
                .add(offset.rotate_z(self.yaw_rad)),
            self.trajectory.velocity(t),
        )
    }
}

/// Solve the retarded-time equation `t = tau + |p(tau) - m| / c` for the
/// emission time `tau` of the sound that reaches `m` at reception time `t`.
///
/// Newton's method on `g(tau) = tau + R(tau)/c - t`, `g' = 1 + (dR/dtau)/c`,
/// started from `guess`. Because `|v| < c`, `g' > 0` and the iteration
/// converges in two or three steps from a warm start. `pos_vel` returns the
/// emitter position and velocity at a time. Returns `(tau, R(tau), dR/dtau)`.
pub fn solve_retarded<F: Fn(f64) -> (Vec3, Vec3)>(
    pos_vel: F,
    m: Vec3,
    t: f64,
    c: f64,
    guess: f64,
) -> (f64, f64, f64) {
    let mut tau = guess;
    for _ in 0..12 {
        let (p, v) = pos_vel(tau);
        let d = p.sub(m);
        let r = d.norm().max(1e-9);
        let rdot = d.dot(v) / r;
        let g = tau + r / c - t;
        let step = g / (1.0 + rdot / c);
        tau -= step;
        if libm::fabs(step) < 1e-13 {
            break;
        }
    }
    let (p, v) = pos_vel(tau);
    let d = p.sub(m);
    let r = d.norm().max(1e-9);
    (tau, r, d.dot(v) / r)
}

/// Geometry of the source as heard at the array centre at reception time `t`:
/// the *apparent* (retarded) position, which is what an acoustic localiser
/// measures.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct ApparentGeometry {
    /// Reception time (s).
    pub t_s: f64,
    /// Emission time of the sound arriving at `t_s`.
    pub emission_t_s: f64,
    /// Distance from the array centre to the source at emission time (m).
    pub distance_m: f64,
    /// Horizontal distance (m).
    pub horizontal_m: f64,
    /// Azimuth (deg, from +x towards +y).
    pub azimuth_deg: f64,
    /// Elevation above the array-centre horizontal (deg).
    pub elevation_deg: f64,
    /// Range rate dR/dtau at emission (m/s, positive = receding).
    pub radial_speed_mps: f64,
    /// Source height above ground at emission (m).
    pub source_height_m: f64,
    /// True (not retarded) source position at `t_s`.
    pub true_position: Vec3,
}

impl Scene {
    /// Apparent geometry at reception time `t` for speed of sound `c`.
    pub fn apparent_geometry(&self, t: f64, c: f64) -> ApparentGeometry {
        let centre = self.array_centre();
        let guess = t - self.trajectory.position(t).sub(centre).norm() / c;
        let (tau, r, rdot) = solve_retarded(
            |s| (self.trajectory.position(s), self.trajectory.velocity(s)),
            centre,
            t,
            c,
            guess,
        );
        let p = self.trajectory.position(tau);
        let d = p.sub(centre);
        let horiz = sqrt(d.x * d.x + d.y * d.y);
        ApparentGeometry {
            t_s: t,
            emission_t_s: tau,
            distance_m: r,
            horizontal_m: horiz,
            azimuth_deg: atan2(d.y, d.x).to_degrees(),
            elevation_deg: atan2(d.z, horiz).to_degrees(),
            radial_speed_mps: rdot,
            source_height_m: p.z,
            true_position: self.trajectory.position(t),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retarded_time_satisfies_its_equation() {
        let traj = Trajectory::flyby(
            Vec3::new(0.0, 30.0, 20.0),
            Vec3::new(1.0, 0.0, 0.0),
            40.0,
            1.0,
        );
        let m = Vec3::new(0.0, 0.0, 1.5);
        let c = 340.0;
        for &t in &[0.0, 0.7, 1.3, 2.0] {
            let (tau, r, _) = solve_retarded(|s| (traj.position(s), traj.velocity(s)), m, t, c, t);
            assert!((tau + r / c - t).abs() < 1e-12);
            assert!((traj.position(tau).sub(m).norm() - r).abs() < 1e-9);
        }
    }

    #[test]
    fn hover_velocity_is_the_derivative_of_position() {
        let traj = Trajectory::hover(Vec3::new(5.0, 5.0, 30.0), 2.0, 11);
        let h = 1e-5;
        for &t in &[0.1, 1.0, 3.3] {
            let num = traj
                .position(t + h)
                .sub(traj.position(t - h))
                .scale(0.5 / h);
            assert!(num.sub(traj.velocity(t)).norm() < 1e-6);
        }
    }

    #[test]
    fn mic_geometry_parses() {
        assert_eq!(MicArray::parse("mono").unwrap().offsets.len(), 1);
        let u = MicArray::parse("ula:4:0.1").unwrap();
        assert!((u.offsets[3].x - u.offsets[0].x - 0.3).abs() < 1e-12);
        let c = MicArray::parse("uca:6:0.2").unwrap();
        assert!((c.offsets[2].norm() - 0.2).abs() < 1e-12);
        let e = MicArray::parse("0,0,0; 0.5,0,0").unwrap();
        assert_eq!(e.offsets[1], Vec3::new(0.5, 0.0, 0.0));
        assert!(MicArray::parse("ula:x:1").is_err());
    }

    #[test]
    fn apparent_geometry_of_a_static_source() {
        let s = Scene::new(
            &MicArray::mono(),
            Vec3::new(0.0, 0.0, 1.0),
            Trajectory::Static {
                pos: Vec3::new(30.0, 30.0, 1.0 + 42.426_406_871_192_85),
            },
            0.0,
        );
        let g = s.apparent_geometry(1.0, 343.0);
        assert!((g.azimuth_deg - 45.0).abs() < 1e-9);
        assert!((g.elevation_deg - 45.0).abs() < 1e-6);
        assert!((g.distance_m - 60.0).abs() < 1e-6);
        assert!(g.radial_speed_mps.abs() < 1e-12);
    }
}
