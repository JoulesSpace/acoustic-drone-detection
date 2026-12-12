//! Clip generation: draw a class and a scene from a seed, render, propagate,
//! mix, and produce the audio with its exact label.
//!
//! Everything random in a clip is derived from its seed through independent
//! sub-streams, so the same seed (and configuration) gives bit-identical
//! audio and label, independent of any other clip.

use alloc::string::String;
use alloc::vec::Vec;

use drone_range::link_budget::Atmosphere;
use libm::{pow, sqrt};

use crate::dsp::mean_square;
use crate::ground::GroundModel;
use crate::mix::{mix_at_snr, Ambient, MicEq};
use crate::negatives::{self, render_wind, EngineConfig, EngineKind, WindConfig};
use crate::propagate::{ImageSource, PropagationConfig, PropagationError, Propagator};
use crate::rng::{derive_seed, Rng};
use crate::scene::{ApparentGeometry, MicArray, Scene, Trajectory, Vec3};
use crate::source::{render_source, RotorConfig, SourceKind, SourceStats};

const TAU: f64 = 2.0 * core::f64::consts::PI;

/// What a clip contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipClass {
    Drone,
    Fan,
    Pump,
    Motorbike,
    Car,
    Lawnmower,
    Generator,
    Wind,
    /// Background only.
    Ambient,
}

impl ClipClass {
    pub const ALL: [ClipClass; 9] = [
        ClipClass::Drone,
        ClipClass::Fan,
        ClipClass::Pump,
        ClipClass::Motorbike,
        ClipClass::Car,
        ClipClass::Lawnmower,
        ClipClass::Generator,
        ClipClass::Wind,
        ClipClass::Ambient,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            ClipClass::Drone => "drone",
            ClipClass::Fan => "fan",
            ClipClass::Pump => "pump",
            ClipClass::Motorbike => "motorbike",
            ClipClass::Car => "car",
            ClipClass::Lawnmower => "lawnmower",
            ClipClass::Generator => "generator",
            ClipClass::Wind => "wind",
            ClipClass::Ambient => "ambient",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == s.trim())
    }

    pub fn is_drone(&self) -> bool {
        matches!(self, ClipClass::Drone)
    }
}

/// Dataset-level settings shared by all clips.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorConfig {
    pub sample_rate: u32,
    pub seconds: f64,
    pub mics: MicArray,
    /// Height of the array centre above ground (m).
    pub array_height_m: f64,
    /// Classes to draw from.
    pub classes: Vec<ClipClass>,
    /// Probability of a drone clip when `Drone` and other classes are
    /// enabled; the rest are drawn uniformly from the other classes.
    pub drone_fraction: f64,
    /// SNR range (dB), uniform.
    pub snr_db: (f64, f64),
    /// Apply ISO 9613-1 air absorption.
    pub absorption: bool,
    /// Weights for no ground / rigid / asphalt / grass.
    pub ground_weights: [f64; 4],
    /// Probability and maximum gain of the random microphone EQ.
    pub mic_eq_prob: f64,
    pub mic_eq_max_db: f64,
    /// Random fractional pitch (RPM) scaling applied to every source.
    pub pitch_jitter_frac: f64,
    /// Output RMS level range (dBFS), uniform (peak limited to 0.99).
    pub level_dbfs: (f64, f64),
    /// Maximum drone distance from the array (m).
    pub max_distance_m: f64,
}

impl Default for GeneratorConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            seconds: 2.0,
            mics: MicArray::mono(),
            array_height_m: 1.5,
            classes: ClipClass::ALL.to_vec(),
            drone_fraction: 0.5,
            snr_db: (-5.0, 25.0),
            absorption: true,
            ground_weights: [0.15, 0.25, 0.3, 0.3],
            mic_eq_prob: 0.5,
            mic_eq_max_db: 6.0,
            pitch_jitter_frac: 0.05,
            level_dbfs: (-35.0, -15.0),
            max_distance_m: 300.0,
        }
    }
}

/// A named background recording at the generator's sample rate (mono).
#[derive(Debug, Clone)]
pub struct Background {
    pub name: String,
    pub samples: Vec<f32>,
}

/// Source parameters for the label.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
#[cfg_attr(feature = "std", serde(tag = "model", rename_all = "snake_case"))]
#[allow(clippy::large_enum_variant)]
pub enum SourceParams {
    Rotor(RotorConfig),
    Engine(EngineConfig),
}

/// Everything known about a clip.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize))]
pub struct ClipLabel {
    pub seed: u64,
    pub class: &'static str,
    pub is_drone: bool,
    pub sample_rate: u32,
    pub seconds: f64,
    pub n_mics: usize,
    pub mic_array: String,
    /// Absolute microphone positions (m).
    pub mic_positions: Vec<Vec3>,
    /// Seed of the source renderer (harmonic levels, phases, noise).
    pub source_seed: u64,
    pub source: Option<SourceParams>,
    pub source_stats: Option<SourceStats>,
    pub trajectory: Option<Trajectory>,
    pub yaw_deg: f64,
    /// Apparent (retarded) geometry at the clip centre, seen from the array
    /// centre: distance, azimuth, elevation, radial speed.
    pub at_centre: Option<ApparentGeometry>,
    pub ground: Option<GroundModel>,
    pub absorption: bool,
    pub temperature_c: f64,
    pub humidity_pct: f64,
    pub speed_of_sound_mps: f64,
    /// `white`, `pink` or `file:<name>`.
    pub ambient: String,
    /// Target-to-ambient SNR (dB) after the mic EQ (for negatives: the
    /// interferer-to-ambient ratio; `-inf` serialises as null for ambient-only).
    pub snr_db: f64,
    pub mic_eq: Option<MicEq>,
    pub wind: Option<WindConfig>,
    /// Output gain (dB) and resulting peak (linear).
    pub gain_db: f64,
    pub peak: f64,
}

/// A generated clip: one channel per microphone, in `[-1, 1]`.
#[derive(Debug, Clone)]
pub struct Clip {
    pub audio: Vec<Vec<f32>>,
    pub label: ClipLabel,
}

fn pick_class(cfg: &GeneratorConfig, r: &mut Rng) -> ClipClass {
    let others: Vec<ClipClass> = cfg
        .classes
        .iter()
        .copied()
        .filter(|c| !c.is_drone())
        .collect();
    let has_drone = cfg.classes.iter().any(|c| c.is_drone());
    if has_drone && (others.is_empty() || r.chance(cfg.drone_fraction)) {
        return ClipClass::Drone;
    }
    if others.is_empty() {
        return ClipClass::Ambient;
    }
    others[r.int(0, others.len() as i64 - 1) as usize]
}

fn horizontal_dir(r: &mut Rng) -> Vec3 {
    let a = r.uniform(0.0, TAU);
    Vec3::new(libm::cos(a), libm::sin(a), 0.0)
}

/// Generate the clip for `seed`.
pub fn generate_clip(
    cfg: &GeneratorConfig,
    seed: u64,
    backgrounds: &[Background],
) -> Result<Clip, PropagationError> {
    let fs = cfg.sample_rate as f64;
    let n = libm::round(cfg.seconds * fs) as usize;
    let mut r = Rng::stream(seed, 1);
    let class = pick_class(cfg, &mut r);
    let source_seed = derive_seed(seed, 2);

    let atmosphere = Atmosphere {
        temp_c: r.uniform(0.0, 30.0),
        rel_humidity_pct: r.uniform(30.0, 90.0),
        pressure_kpa: 101.325,
    };
    let ground = match r.weighted(&cfg.ground_weights) {
        0 => None,
        1 => Some(GroundModel::Rigid),
        2 => Some(GroundModel::asphalt()),
        _ => Some(GroundModel::grass()),
    };
    let pitch = 1.0 + r.uniform(-cfg.pitch_jitter_frac, cfg.pitch_jitter_frac);
    let centre = Vec3::new(0.0, 0.0, cfg.array_height_m);

    // Source and trajectory.
    let mut yaw = r.uniform(0.0, TAU);
    let mut source: Option<(SourceKind, Trajectory)> = None;
    match class {
        ClipClass::Drone => {
            let mut rc = RotorConfig::randomize(source_seed);
            rc.rpm *= pitch;
            let alt = r.uniform(3.0, 120.0);
            let maxh = sqrt((cfg.max_distance_m * cfg.max_distance_m - alt * alt).max(25.0));
            let traj = match r.weighted(&[0.25, 0.4, 0.35]) {
                0 => {
                    rc.manoeuvre_split = rc.manoeuvre_split.min(0.03);
                    let d = r.uniform(3.0, maxh.min(250.0));
                    Trajectory::Static {
                        pos: horizontal_dir(&mut r)
                            .scale(d)
                            .add(Vec3::new(0.0, 0.0, alt)),
                    }
                }
                1 => {
                    let speed = r.uniform(3.0, 25.0);
                    let dir = horizontal_dir(&mut r);
                    yaw = libm::atan2(dir.y, dir.x);
                    let off = r.uniform(0.0, (maxh * 0.6).min(150.0));
                    let side = Vec3::new(-dir.y, dir.x, 0.0).scale(off);
                    let t_c = r.uniform(-0.5 * cfg.seconds, 1.5 * cfg.seconds);
                    Trajectory::flyby(side.add(Vec3::new(0.0, 0.0, alt)), dir, speed, t_c)
                }
                _ => {
                    rc.manoeuvre_split = rc.manoeuvre_split.min(0.05);
                    let d = r.uniform(3.0, maxh.min(250.0));
                    Trajectory::hover(
                        horizontal_dir(&mut r)
                            .scale(d)
                            .add(Vec3::new(0.0, 0.0, alt)),
                        r.uniform(0.2, 3.0),
                        derive_seed(seed, 3),
                    )
                }
            };
            source = Some((SourceKind::Rotor(rc), traj));
        }
        ClipClass::Fan | ClipClass::Pump => {
            let mut rc = if class == ClipClass::Fan {
                negatives::fan(source_seed)
            } else {
                negatives::pump(source_seed)
            };
            rc.rpm *= pitch;
            let d = r.uniform(2.0, 40.0);
            let h = if class == ClipClass::Fan {
                r.uniform(0.5, 6.0)
            } else {
                r.uniform(0.3, 2.0)
            };
            let pos = horizontal_dir(&mut r).scale(d).add(Vec3::new(0.0, 0.0, h));
            source = Some((SourceKind::Rotor(rc), Trajectory::Static { pos }));
        }
        ClipClass::Motorbike | ClipClass::Car | ClipClass::Lawnmower | ClipClass::Generator => {
            let kind = match class {
                ClipClass::Motorbike => EngineKind::Motorbike,
                ClipClass::Car => EngineKind::Car,
                ClipClass::Lawnmower => EngineKind::Lawnmower,
                _ => EngineKind::Generator,
            };
            let mut ec = EngineConfig::randomize(kind, cfg.seconds, source_seed);
            ec.idle_rpm *= pitch;
            for e in ec.revs.iter_mut() {
                e.peak_rpm *= pitch;
            }
            let h = r.uniform(0.3, 0.8);
            let traj = match kind {
                EngineKind::Motorbike | EngineKind::Car if r.chance(0.7) => {
                    let speed = r.uniform(5.0, if kind == EngineKind::Car { 35.0 } else { 30.0 });
                    let dir = horizontal_dir(&mut r);
                    let side = Vec3::new(-dir.y, dir.x, 0.0).scale(r.uniform(5.0, 150.0));
                    let t_c = r.uniform(-0.5 * cfg.seconds, 1.5 * cfg.seconds);
                    Trajectory::flyby(side.add(Vec3::new(0.0, 0.0, h)), dir, speed, t_c)
                }
                EngineKind::Lawnmower => {
                    let start = horizontal_dir(&mut r)
                        .scale(r.uniform(5.0, 60.0))
                        .add(Vec3::new(0.0, 0.0, h));
                    Trajectory::Linear {
                        start,
                        velocity: horizontal_dir(&mut r).scale(r.uniform(0.5, 1.5)),
                    }
                }
                _ => Trajectory::Static {
                    pos: horizontal_dir(&mut r)
                        .scale(r.uniform(5.0, 100.0))
                        .add(Vec3::new(0.0, 0.0, h)),
                },
            };
            source = Some((SourceKind::Engine(ec), traj));
        }
        ClipClass::Wind | ClipClass::Ambient => {}
    }

    let prop = ImageSource::new(PropagationConfig {
        atmosphere,
        absorption: cfg.absorption,
        ground,
        ..Default::default()
    });
    let c = prop.config.speed_of_sound();
    let n_mics = cfg.mics.offsets.len();

    let mut wind = None;
    let mut label_source = None;
    let mut stats = None;
    let mut at_centre = None;
    let mut trajectory = None;
    let mut mic_positions: Vec<Vec3> = cfg.mics.offsets.iter().map(|o| centre.add(*o)).collect();
    let signal: Vec<Vec<f32>> = match source {
        Some((kind, traj)) => {
            let scene = Scene::new(&cfg.mics, centre, traj.clone(), yaw);
            mic_positions = scene.mics.clone();
            let win = prop.emission_window(&scene, cfg.sample_rate, n);
            let src = render_source(&kind, cfg.sample_rate, win.t0, win.n, source_seed);
            let out = prop.propagate(&scene, &src, n)?;
            label_source = Some(match kind {
                SourceKind::Rotor(rc) => SourceParams::Rotor(rc),
                SourceKind::Engine(ec) => SourceParams::Engine(ec),
                _ => unreachable!("clip classes only use rotor and engine sources"),
            });
            stats = Some(src.stats);
            at_centre = Some(scene.apparent_geometry(0.5 * cfg.seconds, c));
            trajectory = Some(traj);
            out
        }
        None if class == ClipClass::Wind => {
            let wc = WindConfig::randomize(source_seed);
            let w = render_wind(&wc, cfg.sample_rate, n, n_mics, source_seed);
            wind = Some(wc);
            w
        }
        None => alloc::vec![alloc::vec![0.0f32; n]; n_mics],
    };

    // Ambient and mixing.
    let (ambient, ambient_name) = if !backgrounds.is_empty() && r.chance(0.7) {
        let b = &backgrounds[r.int(0, backgrounds.len() as i64 - 1) as usize];
        (
            Ambient::Recording(&b.samples),
            alloc::format!("file:{}", b.name),
        )
    } else if r.chance(0.5) {
        (Ambient::White, String::from("white"))
    } else {
        (Ambient::Pink, String::from("pink"))
    };
    let snr = r.uniform(cfg.snr_db.0, cfg.snr_db.1);
    let eq = if r.chance(cfg.mic_eq_prob) {
        Some(MicEq::randomize(cfg.mic_eq_max_db, derive_seed(seed, 4)))
    } else {
        None
    };
    let mixed = mix_at_snr(&signal, ambient, snr, eq.as_ref(), fs, derive_seed(seed, 5));

    // Output level.
    let level = r.uniform(cfg.level_dbfs.0, cfg.level_dbfs.1);
    let ms = mixed.audio.iter().map(|c| mean_square(c)).sum::<f64>() / n_mics.max(1) as f64;
    let peak = mixed
        .audio
        .iter()
        .flat_map(|c| c.iter())
        .fold(0.0f64, |a, v| a.max(libm::fabs(*v as f64)));
    let mut g = if ms > 0.0 {
        pow(10.0, level / 20.0) / sqrt(ms)
    } else {
        1.0
    };
    if peak * g > 0.99 {
        g = 0.99 / peak;
    }
    let audio: Vec<Vec<f32>> = mixed
        .audio
        .iter()
        .map(|ch| ch.iter().map(|v| (*v as f64 * g) as f32).collect())
        .collect();

    let label = ClipLabel {
        seed,
        class: class.name(),
        is_drone: class.is_drone(),
        sample_rate: cfg.sample_rate,
        seconds: cfg.seconds,
        n_mics,
        mic_array: cfg.mics.spec.clone(),
        mic_positions,
        source_seed,
        source: label_source,
        source_stats: stats,
        trajectory,
        yaw_deg: yaw.to_degrees(),
        at_centre,
        ground,
        absorption: cfg.absorption,
        temperature_c: atmosphere.temp_c,
        humidity_pct: atmosphere.rel_humidity_pct,
        speed_of_sound_mps: c,
        ambient: ambient_name,
        snr_db: mixed.snr_db,
        mic_eq: eq,
        wind,
        gain_db: 20.0 * libm::log10(g.max(1e-300)),
        peak: peak * g,
    };
    Ok(Clip { audio, label })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_selection_respects_the_config() {
        let cfg = GeneratorConfig {
            classes: alloc::vec![ClipClass::Car],
            ..Default::default()
        };
        let mut r = Rng::new(1);
        assert!((0..20).all(|_| pick_class(&cfg, &mut r) == ClipClass::Car));
        let all = GeneratorConfig::default();
        let drones = (0..2000)
            .filter(|_| pick_class(&all, &mut r).is_drone())
            .count();
        assert!((800..1200).contains(&drones), "{drones}");
        assert_eq!(ClipClass::parse("lawnmower"), Some(ClipClass::Lawnmower));
    }
}
