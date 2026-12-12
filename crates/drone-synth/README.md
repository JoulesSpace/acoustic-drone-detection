# drone-synth

Deterministic, seeded synthetic audio for multirotor drones and confusable
non-drone sounds, propagated to a microphone array, with an exact JSON label
per clip.

**Use it for** training augmentation and controlled stress tests (distance,
speed, SNR, ground, array geometry, rotor design, all known exactly).
**Do not use it as** the headline test: the model is idealised and not yet
validated against real recordings. Real recordings stay the test set.

## Model in one screen

| Stage | What is modelled |
|---|---|
| Multirotor source | 2-8 rotors, 2-3 blades, one emitter per rotor at its own position. Per-rotor RPM = nominal x fixed offset x front/rear manoeuvre split x (1 + shared wander + per-rotor wander + low-passed pink jitter). Phase integrated from instantaneous frequency. Shaft-order bank: blade-pass harmonics flat for the first few, then a plateau 7-13 dB lower, roll-off around 6 kHz; weak imbalance orders; shaft-rate AM; motor tones at `k * pole_pairs * f_shaft` shaped by resonances near 1.2 kHz and 4.5-5.5 kHz and rising with thrust; broadband 0.6-6 kHz hump with BPF modulation whose depth peaks about 15 deg below the rotor plane. |
| Hard negatives | Fans (one steady rotor, mains hum), pumps (induction motor, strong mains hum), four-stroke engines (firing frequency `rpm/60 * cylinders/2`; motorbike, car, lawnmower, generator; idle/rev or governed), wind rumble on the mic (independent per mic). |
| Propagation | Retarded-time solve per sample (exact Doppler), 32-tap Kaiser-sinc fractional delay, `1/r` spreading (`1/R2` for the image path), ISO 9613-1 absorption (from `drone-range`) as block-updated linear-phase FIRs with group delay compensated, image-source ground reflection: rigid or Delany-Bazley spherical-wave factor (asphalt and grass presets). Buffer sized from geometry, reads checked at run time. |
| Mixing | Independent ambient noise per mic (white, pink or excerpts of your own background WAVs) at a target SNR measured after a random mic EQ; random output level, peak below 0.99. |
| Labels | Seed, class, all source parameters, RPM statistics, trajectory, apparent distance / azimuth / elevation / radial speed at clip centre, ground, atmosphere, SNR, EQ, mic positions. |

Same seed and settings give bit-identical audio and manifest (all math in
`libm`, no threads, no hash maps).

## CLI

```bash
# inside the dev container (see the repo README for the docker command)
cargo run --release --manifest-path crates/drone-synth/Cargo.toml -- \
  generate --n 1000 --seed 7 --out data/synth \
  --mics ula:4:0.05 --classes drone,car,motorbike,fan,pump,wind \
  --sr 16000 --seconds 2 [--background data/backgrounds] [--snr -5:25] [--format f32]
```

Writes `clip_NNNNNN.wav` (one channel per mic, 16-bit or f32) and
`manifest.jsonl`. Clip `i` uses seed `derive_seed(seed, i)`, so one clip can be
regenerated alone. Mic geometry: `mono`, `ula:N:SPACING`, `uca:N:RADIUS`, or
`x,y,z;x,y,z;...` relative to the array centre (1.5 m above ground).

## Library

```rust
use drone_synth::{generate_clip, GeneratorConfig, MicArray};
let cfg = GeneratorConfig { mics: MicArray::uca(6, 0.1), ..Default::default() };
let clip = generate_clip(&cfg, 42, &[]).unwrap(); // clip.audio, clip.label
```

Lower level: `render_source` + `ImageSource` (the `Propagator` trait) +
`mix::mix_at_snr` for custom scenes.

## Known limits

No refraction (wind / temperature gradients), no turbulence (ground dips are
deeper than in recordings), no obstacles, no airframe scattering, stochastic
rather than flight-controller RPM dynamics, spatially incoherent ambient noise,
grass flow resistivity not verified against measurements.

## References

- Damiano and van Waterschoot, "Pyroadacoustics: a road acoustics simulator
  based on variable length delay lines", DAFx20in22.
- Damiano et al., "A framework for the acoustic simulation of passing vehicles
  using variable length delay lines", EURASIP J. Audio Speech Music Process. 2024.
- ISO 9613-1:1993, attenuation of sound during propagation outdoors, part 1.
- Delany and Bazley, "Acoustical properties of fibrous absorbent materials",
  Applied Acoustics 3, 1970.
