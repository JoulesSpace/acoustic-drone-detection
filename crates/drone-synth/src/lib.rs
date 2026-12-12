//! Deterministic, seeded synthetic audio for multirotor drones and
//! confusable non-drone sounds, with exact labels.
//!
//! **What it is for.** Training-set augmentation and controlled stress tests
//! (sweeping distance, speed, SNR, ground, array geometry, rotor design with
//! every parameter known). **What it is not.** A substitute for real
//! recordings: the model is idealised and has **not been validated against
//! real recordings yet**. Keep real recordings as the test set and use this
//! for augmentation and for experiments where exact labels matter.
//!
//! ## Pipeline
//!
//! 1. **Source** ([`source`], [`negatives`]): emitters fixed in the source's
//!    body frame, rendered on an emission-time grid.
//!    - Multirotor: one emitter per rotor. Per-rotor RPM with fixed offsets, a
//!      front/rear manoeuvre split, slow shared and per-rotor wander, and
//!      low-passed pink jitter; phase integrated from instantaneous
//!      frequency; a bank of shaft orders with blade-pass harmonics (first few
//!      flat, then a plateau 7-13 dB lower, rolling off around 6 kHz),
//!      shaft-rate AM, motor electrical tones at `k * pole_pairs * f_shaft`
//!      shaped by structural resonances and rising with thrust, and a
//!      broadband 0.6-6 kHz hump whose BPF modulation depth depends on the
//!      angle below the rotor plane.
//!    - Hard negatives: fans and pumps (same rotor machinery, steady speed,
//!      mains hum), four-stroke engines (firing frequency
//!      `rpm / 60 * cylinders / 2`; motorbike, car, lawnmower, generator with
//!      idle / rev or governed profiles) and microphone wind noise.
//! 2. **Propagation** ([`propagate`], behind the [`propagate::Propagator`]
//!    trait): per-sample retarded-time solve (exact Doppler), band-limited
//!    fractional-delay reads, `1/r` spreading (`1/R2` on the image path),
//!    ISO 9613-1 air absorption as block-updated linear-phase FIRs with group
//!    delay compensated, ground reflection by an image source with a rigid or
//!    Delany-Bazley spherical-wave reflection factor ([`ground`]), arbitrary
//!    microphone arrays with exact inter-mic delays ([`scene`]).
//! 3. **Mixing** ([`mix`]): independent ambient noise per microphone (white,
//!    pink, or excerpts of user-supplied background recordings) at a target
//!    SNR measured after a random microphone EQ, then a random output level.
//! 4. **Labels** ([`clip`]): seed, class, all source parameters and RPM
//!    statistics, trajectory, apparent distance / azimuth / elevation /
//!    radial speed at the clip centre, ground, atmosphere, SNR, mic geometry.
//!    Same seed, same configuration: bit-identical audio and label.
//!
//! ## Limits (read before trusting a result)
//!
//! - Sources are idealised: no blade-vortex interaction, no rotor-rotor
//!   aerodynamic interaction, no airframe scattering or shielding, no
//!   directivity apart from the BPF-modulation term; the RPM dynamics are
//!   stochastic, not a flight-controller model.
//! - Propagation is a homogeneous still atmosphere over a flat infinite
//!   ground: no wind or temperature gradients, no turbulence (so ground
//!   interference dips are deeper than in real recordings), no obstacles.
//! - Ambient noise is spatially incoherent across mics; real diffuse noise is
//!   partially coherent at low frequencies on small arrays.
//! - The grass flow-resistivity preset is a commonly quoted value, not a
//!   measured one.
//!
//! The generator core is `no_std` + `alloc` with all float math in `libm`, like
//! the other DSP crates, so output is reproducible across hosts. The
//! `drone-synth` binary (WAV, JSONL, background folders) needs the default
//! `std` feature.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod analysis;
pub mod clip;
pub mod dsp;
pub mod ground;
pub mod mix;
pub mod negatives;
pub mod propagate;
pub mod rng;
pub mod scene;
pub mod source;

pub use clip::{generate_clip, Background, Clip, ClipClass, ClipLabel, GeneratorConfig};
pub use ground::GroundModel;
pub use propagate::{ImageSource, PropagationConfig, Propagator};
pub use scene::{MicArray, Scene, Trajectory, Vec3};
pub use source::{render_source, RotorConfig, SourceKind};
