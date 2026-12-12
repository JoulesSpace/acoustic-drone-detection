//! End-to-end physics checks of the generator: every test compares rendered
//! audio against a closed-form prediction.

use drone_range::link_budget::Atmosphere;
use drone_synth::analysis::{tone_amplitude, tone_peak, welch_psd, xcorr_lag};
use drone_synth::dsp::mean_square;
use drone_synth::propagate::EmissionWindow;
use drone_synth::{
    generate_clip, render_source, ClipClass, GeneratorConfig, GroundModel, ImageSource, MicArray,
    PropagationConfig, Propagator, RotorConfig, Scene, SourceKind, Trajectory, Vec3,
};

fn render(
    cfg: PropagationConfig,
    scene: &Scene,
    kind: &SourceKind,
    fs: u32,
    n: usize,
) -> (Vec<Vec<f32>>, ImageSource, EmissionWindow) {
    let prop = ImageSource::new(cfg);
    let win = prop.emission_window(scene, fs, n);
    let src = render_source(kind, fs, win.t0, win.n, 11);
    let y = prop.propagate(scene, &src, n).expect("propagation");
    (y, prop, win)
}

fn free_field(absorption: bool) -> PropagationConfig {
    PropagationConfig {
        absorption,
        ground: None,
        ..Default::default()
    }
}

fn one_mic(mic: Vec3, traj: Trajectory) -> Scene {
    Scene {
        mics: vec![mic],
        trajectory: traj,
        yaw_rad: 0.0,
    }
}

fn rms(x: &[f32]) -> f64 {
    mean_square(x).sqrt()
}

#[test]
fn determinism_same_seed_identical_different_seed_different() {
    let cfg = GeneratorConfig {
        seconds: 0.5,
        mics: MicArray::ula(3, 0.08),
        ..Default::default()
    };
    for seed in [1u64, 2, 77, 1234] {
        let a = generate_clip(&cfg, seed, &[]).unwrap();
        let b = generate_clip(&cfg, seed, &[]).unwrap();
        assert_eq!(a.audio, b.audio, "seed {seed}: audio differs");
        assert_eq!(a.label, b.label, "seed {seed}: label differs");
        assert_eq!(
            serde_json::to_string(&a.label).unwrap(),
            serde_json::to_string(&b.label).unwrap()
        );
        let c = generate_clip(&cfg, seed + 1000, &[]).unwrap();
        assert_ne!(
            a.audio, c.audio,
            "seed {seed}: different seeds gave the same audio"
        );
    }
}

#[test]
fn bpf_peak_through_the_full_chain() {
    // A steady quad hovering 20 m away: the strongest component near the
    // blade-pass frequency sits at rpm / 60 * blades.
    for (rpm, blades) in [(5400.0, 2u32), (3000.0, 3), (9000.0, 2)] {
        let rc = RotorConfig {
            rpm,
            blades,
            rotor_offsets: vec![0.0; 4],
            common_wander_frac: 0.0,
            wander_frac: 0.0,
            jitter_frac: 0.0,
            harmonic_jitter_db: 0.0,
            ..Default::default()
        };
        let scene = one_mic(
            Vec3::new(0.0, 0.0, 1.5),
            Trajectory::Static {
                pos: Vec3::new(12.0, 5.0, 15.0),
            },
        );
        let bpf = rc.nominal_bpf_hz();
        let (y, _, _) = render(
            PropagationConfig::default(),
            &scene,
            &SourceKind::Rotor(rc),
            16_000,
            32_000,
        );
        let f = tone_peak(&y[0], 16_000.0, 0.7 * bpf, 1.3 * bpf, 0.25);
        assert!(
            (f - bpf).abs() < 0.01 * bpf,
            "rpm {rpm} blades {blades}: peak {f} vs {bpf}"
        );
    }
}

#[test]
fn doppler_matches_moving_source_formula_at_emission_time() {
    // Pure radial motion (source on a line through the mic, same height),
    // so the range rate is constant: f = f0 c / (c + v_r).
    let fs = 16_000;
    let f0 = 1000.0;
    let v = 30.0;
    let mic = Vec3::new(0.0, 0.0, 10.0);
    let cases = [
        (Vec3::new(200.0, 0.0, 10.0), Vec3::new(-v, 0.0, 0.0), -v), // approaching
        (Vec3::new(20.0, 0.0, 10.0), Vec3::new(v, 0.0, 0.0), v),    // receding
    ];
    for (start, vel, v_r) in cases {
        let scene = one_mic(
            mic,
            Trajectory::Linear {
                start,
                velocity: vel,
            },
        );
        let (y, prop, _) = render(
            free_field(false),
            &scene,
            &SourceKind::Tone { freq_hz: f0 },
            fs,
            32_000,
        );
        let c = prop.config.speed_of_sound();
        let want = f0 * c / (c + v_r);
        let got = tone_peak(&y[0], fs as f64, want - 20.0, want + 20.0, 0.05);
        let rel = (got - want).abs() / want;
        assert!(rel < 1e-4, "v_r {v_r}: {got} vs {want} (rel {rel})");
        // A reception-time implementation would give f0 (1 - v_r / c).
        let wrong = f0 * (1.0 - v_r / c);
        assert!(
            (got - wrong).abs() > 1.0,
            "indistinguishable from the moving-observer form"
        );
    }
}

#[test]
fn interpolator_has_no_spurious_lines_under_time_varying_delay() {
    // 3 kHz tone, 5 m/s approach, fs = 8 kHz: energy outside the carrier
    // must be negligible.
    let fs = 8000;
    let scene = one_mic(
        Vec3::new(0.0, 0.0, 1.0),
        Trajectory::Linear {
            start: Vec3::new(60.0, 0.0, 1.0),
            velocity: Vec3::new(-5.0, 0.0, 0.0),
        },
    );
    let (y, prop, _) = render(
        free_field(false),
        &scene,
        &SourceKind::Tone { freq_hz: 3000.0 },
        fs,
        32_000,
    );
    let c = prop.config.speed_of_sound();
    let carrier = 3000.0 * c / (c - 5.0);
    let psd = welch_psd(&y[0], 4096);
    let df = fs as f64 / 4096.0;
    let (mut inside, mut outside) = (0.0, 0.0);
    for (k, p) in psd.iter().enumerate() {
        if (k as f64 * df - carrier).abs() < 20.0 {
            inside += p;
        } else {
            outside += p;
        }
    }
    let ratio_db = 10.0 * (outside / inside).log10();
    assert!(ratio_db < -60.0, "spurious-to-carrier {ratio_db} dB");
}

#[test]
fn passby_envelope_follows_inverse_distance_at_emission_time() {
    // 5 m/s pass-by with 3 m closest approach at t = 1 s.
    let fs = 16_000;
    let mic = Vec3::new(0.0, 0.0, 1.0);
    let traj = Trajectory::flyby(Vec3::new(0.0, 3.0, 1.0), Vec3::new(1.0, 0.0, 0.0), 5.0, 1.0);
    let scene = one_mic(mic, traj);
    let (y, prop, _) = render(
        free_field(false),
        &scene,
        &SourceKind::Tone { freq_hz: 500.0 },
        fs,
        32_000,
    );
    let c = prop.config.speed_of_sound();
    let w = 320; // 20 ms, an integer number of periods at ~500 Hz
    let mut best = (0.0, 0.0);
    for start in (0..32_000 - w).step_by(800) {
        let seg = &y[0][start..start + w];
        let amp = rms(seg) * std::f64::consts::SQRT_2;
        let t_mid = (start as f64 + w as f64 / 2.0) / fs as f64;
        let g = scene.apparent_geometry(t_mid, c);
        let want = 1.0 / g.distance_m;
        let err_db = 20.0 * (amp / want).log10();
        assert!(
            err_db.abs() < 0.2,
            "t {t_mid}: {amp} vs {want} ({err_db} dB)"
        );
        if amp > best.0 {
            best = (amp, t_mid);
        }
    }
    // Loudest at closest approach, delayed by the 3 m flight time.
    assert!(
        (best.1 - (1.0 + 3.0 / c)).abs() < 0.03,
        "peak at {}",
        best.1
    );
}

#[test]
fn spreading_is_minus_six_db_per_doubling_without_absorption() {
    let fs = 16_000;
    let mic = Vec3::new(0.0, 0.0, 1.5);
    let level = |d: f64| {
        let scene = one_mic(
            mic,
            Trajectory::Static {
                pos: Vec3::new(d * 0.6, d * 0.8, 1.5),
            },
        );
        let (y, _, _) = render(
            free_field(false),
            &scene,
            &SourceKind::Tone { freq_hz: 700.0 },
            fs,
            16_000,
        );
        rms(&y[0][2000..])
    };
    for d in [5.0, 25.0, 100.0] {
        let db = 20.0 * (level(2.0 * d) / level(d)).log10();
        assert!(
            (db + 6.0206).abs() < 0.02,
            "{d} m -> {} m: {db} dB",
            2.0 * d
        );
    }
}

#[test]
fn absorption_matches_the_link_budget_iso_9613_values() {
    let fs = 16_000;
    let atm = Atmosphere::default();
    let mic = Vec3::new(0.0, 0.0, 1.5);
    for (f, d) in [(4000.0, 300.0), (2000.0, 500.0), (6000.0, 120.0)] {
        let scene = one_mic(
            mic,
            Trajectory::Static {
                pos: Vec3::new(d, 0.0, 1.5),
            },
        );
        let kind = SourceKind::Tone { freq_hz: f };
        let (on, _, _) = render(free_field(true), &scene, &kind, fs, 16_000);
        let (off, _, _) = render(free_field(false), &scene, &kind, fs, 16_000);
        let got = 20.0
            * (tone_amplitude(&on[0], fs as f64, f) / tone_amplitude(&off[0], fs as f64, f))
                .log10();
        let want = -atm.alpha_db_per_m(f) * d;
        // Same number as drone-range's simulator transmission.
        let sim = drone_range::sim::AbsorptionModel::default().transmission(f as f32, d as f32);
        assert!((20.0 * (sim as f64).log10() - want).abs() < 0.01);
        assert!(
            (got - want).abs() < 0.25,
            "{f} Hz over {d} m: {got} vs {want} dB"
        );
    }
}

/// Smoothed Welch PSD in dB and its bin width.
fn psd_db(x: &[f32], fs: f64) -> (Vec<f64>, f64) {
    let nfft = 4096;
    let p = welch_psd(x, nfft);
    let sm: Vec<f64> = (0..p.len())
        .map(|k| {
            let lo = k.saturating_sub(1);
            let hi = (k + 1).min(p.len() - 1);
            let s: f64 = p[lo..=hi].iter().sum();
            10.0 * (s / (hi - lo + 1) as f64).log10()
        })
        .collect();
    (sm, fs / nfft as f64)
}

fn notch_in(psd: &[f64], df: f64, lo: f64, hi: f64) -> f64 {
    let (a, b) = ((lo / df) as usize, (hi / df) as usize);
    let k = (a..=b)
        .min_by(|&i, &j| psd[i].partial_cmp(&psd[j]).unwrap())
        .unwrap();
    k as f64 * df
}

#[test]
fn rigid_ground_comb_notch_at_half_wavelength_path_difference() {
    // White noise, source and mic 1 m high, 5 m apart: first notch where
    // R2 - R1 = lambda / 2. Toggling absorption must not move it (FIR group
    // delays are compensated on both paths).
    let fs = 16_000;
    let (h, x) = (1.0, 5.0);
    let mic = Vec3::new(0.0, 0.0, h);
    let scene = one_mic(
        mic,
        Trajectory::Static {
            pos: Vec3::new(x, 0.0, h),
        },
    );
    let r1: f64 = x;
    let r2 = (x * x + 4.0 * h * h).sqrt();
    let mut notches = Vec::new();
    for absorption in [false, true] {
        let cfg = PropagationConfig {
            absorption,
            ground: Some(GroundModel::Rigid),
            ..Default::default()
        };
        let (y, prop, _) = render(cfg, &scene, &SourceKind::WhiteNoise, fs, 16_000 * 6);
        let c = prop.config.speed_of_sound();
        let f1 = c / (2.0 * (r2 - r1));
        let (p, df) = psd_db(&y[0], fs as f64);
        let got1 = notch_in(&p, df, 0.6 * f1, 1.4 * f1);
        let got3 = notch_in(&p, df, 2.6 * f1, 3.4 * f1);
        assert!((got1 - f1).abs() < 2.5 * df, "first notch {got1} vs {f1}");
        assert!(
            (got3 - 3.0 * f1).abs() < 2.5 * df,
            "third-order notch {got3} vs {}",
            3.0 * f1
        );
        // The notch is deep: well below the neighbouring comb peak.
        let peak = p[((2.0 * f1) / df) as usize];
        assert!(peak - p[(got1 / df) as usize] > 12.0, "shallow notch");
        notches.push(got1);
    }
    assert!((notches[0] - notches[1]).abs() <= 1.0 * (fs as f64 / 4096.0));
}

#[test]
fn array_cross_correlation_lag_equals_geometric_delay() {
    let fs = 16_000;
    let a = Vec3::new(-0.25, 0.0, 1.5);
    let b = Vec3::new(0.25, 0.0, 1.5);
    for (az_deg, dist, height) in [
        (40.0f64, 50.0, 10.0),
        (-70.0, 20.0, 3.0),
        (100.0, 80.0, 30.0),
    ] {
        let az = az_deg.to_radians();
        let src = Vec3::new(dist * az.cos(), dist * az.sin(), height);
        let scene = Scene {
            mics: vec![a, b],
            trajectory: Trajectory::Static { pos: src },
            yaw_rad: 0.0,
        };
        let (y, prop, _) = render(
            free_field(true),
            &scene,
            &SourceKind::WhiteNoise,
            fs,
            32_000,
        );
        let c = prop.config.speed_of_sound();
        let want = (src.sub(b).norm() - src.sub(a).norm()) / c * fs as f64;
        let got = xcorr_lag(&y[0][1000..], &y[1][1000..], 40);
        assert!(
            (got - want).abs() < 0.1,
            "az {az_deg}: lag {got} vs {want} samples"
        );
    }
}

#[test]
fn no_nan_or_clipping_across_200_random_configs() {
    let arrays = [
        MicArray::mono(),
        MicArray::ula(4, 0.05),
        MicArray::uca(3, 0.1),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..200u64 {
        let cfg = GeneratorConfig {
            sample_rate: 8000,
            seconds: 0.5,
            mics: arrays[(i % 3) as usize].clone(),
            ..Default::default()
        };
        let clip = generate_clip(&cfg, 10_000 + i, &[]).unwrap();
        seen.insert(clip.label.class);
        assert_eq!(clip.audio.len(), cfg.mics.offsets.len());
        for ch in &clip.audio {
            assert_eq!(ch.len(), 4000);
            assert!(
                ch.iter().all(|v| v.is_finite()),
                "seed {i}: non-finite sample"
            );
            let peak = ch.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            assert!(peak <= 0.9901, "seed {i}: peak {peak}");
            assert!(rms(ch) > 1e-4, "seed {i}: silent channel");
        }
        if let Some(g) = clip.label.at_centre {
            assert!(g.distance_m.is_finite() && g.distance_m > 0.0);
            assert!(g.azimuth_deg.is_finite() && g.elevation_deg.is_finite());
        }
        if clip.label.class != "ambient" {
            assert!(clip.label.snr_db.is_finite());
        }
    }
    for c in ClipClass::ALL {
        assert!(seen.contains(c.name()), "class {} never drawn", c.name());
    }
}
