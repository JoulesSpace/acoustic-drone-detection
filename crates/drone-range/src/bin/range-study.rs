//! `range-study` - how far away can a drone be detected, and what extends it?
//!
//! Runs the [`drone_range::link_budget`] model over a grid of
//!
//! * **source cases** (pessimistic / nominal / optimistic: drone loudness +
//!   propagation excess attenuation, the main uncertainty),
//! * **environments** (quiet rural, suburban, urban, windy open field),
//! * **hardware tiers** (single MEMS mic, measurement mic, MEMS arrays incl. the
//!   `drone-doa` geometry, plus an idealised `10 log10 N` bound), and
//! * **detector curves** `Pd(SNR)`: two labelled reference assumptions, plus
//!   every measured curve found in `benchmarks/results/snr_*/<approach>.json`
//!   (written by `drone-bench --snr <dB> --out-dir benchmarks/results/snr_<dB>`
//!   and a `snr_clean` run without `--snr`). The true-positive rate is taken at
//!   a fixed false-positive rate from each run's raw `scores`.
//!
//! It then quantifies the range **levers** (array gain, integration, band
//! selection, mic quality, windscreens, placement, tiered cueing) as range
//! before / after, and writes everything as one JSON document (schema
//! `range-study/v1`, see `docs/detection-range.md`) for plotting.
//!
//! Honesty: this is a model. Measured inputs are the detector curves (and those
//! come from a white-noise SNR sweep, on synthetic or DADS clips); everything
//! else is physics plus cited or clearly-labelled parameters. Field recordings
//! at known distances (FIELD_PROTOCOL.md) are what would validate it.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};

use clap::Parser;
use serde::Serialize;

use drone_range::link_budget::{
    a_weight_db, detection_range_m, effective_snr_db, interp_pd, logistic_pd, Atmosphere,
    DetectOptions, Environment, Microphone, Scenario, Source, UlaArray, BAND_CENTERS_HZ, N_BANDS,
};

#[derive(Parser)]
#[command(
    name = "range-study",
    version,
    about = "Detection-range link budget: Pd vs distance per environment, hardware tier and detector"
)]
struct Cli {
    /// Directory holding `snr_<level>/` drone-bench result folders.
    #[arg(long, default_value = "benchmarks/results")]
    results_dir: PathBuf,
    /// Output JSON path.
    #[arg(long, default_value = "benchmarks/results/range_study.json")]
    out: PathBuf,
    /// Detection-probability target that defines "detection range".
    #[arg(long, default_value_t = 0.5)]
    pd_target: f64,
    /// False-positive rate of the strict (stand-alone alarm) operating point.
    #[arg(long, default_value_t = 0.05)]
    fpr_strict: f64,
    /// False-positive rate of the cueing (tier-0 wake-up) operating point.
    #[arg(long, default_value_t = 0.2)]
    fpr_cue: f64,
    /// Comma-separated measured approaches to include (empty = all found).
    #[arg(
        long,
        default_value = "hps,sentry,envelope_periodicity,mfcc_lr,feature_fusion"
    )]
    approaches: String,
    /// Air temperature, degC.
    #[arg(long, default_value_t = 15.0)]
    temp_c: f64,
    /// Relative humidity, percent.
    #[arg(long, default_value_t = 70.0)]
    rh: f64,
    /// Largest range considered, metres.
    #[arg(long, default_value_t = 5000.0)]
    r_max: f64,
}

// ---------------------------------------------------------------- scenarios --

#[derive(Serialize, Clone)]
struct SourceCase {
    name: &'static str,
    lwa_db: f64,
    excess_atten_db: f64,
    note: &'static str,
}

fn source_cases() -> Vec<SourceCase> {
    vec![
        SourceCase {
            name: "pessimistic",
            lwa_db: 75.0,
            excess_atten_db: 6.0,
            note:
                "sub-250 g mini class (no EU label; assumed ~6 dB below C1) with 6 dB excess loss \
                   (upwind refraction, turbulence, quiet side of the rotor directivity)",
        },
        SourceCase {
            name: "nominal",
            lwa_db: 81.0,
            excess_atten_db: 0.0,
            note:
                "EU class C1 label level (DJI Mavic 3 class: L_WA 81-83 dB on the EASA register; \
                   C1 limit 81 dB since 2024 under Reg. (EU) 2019/945), free field",
        },
        SourceCase {
            name: "optimistic",
            lwa_db: 88.0,
            excess_atten_db: -3.0,
            note: "Phantom / Inspire class (1.4-4 kg, louder than the C1 ceiling) heard downwind \
                   with a constructive ground reflection",
        },
    ]
}

#[derive(Serialize, Clone)]
struct EnvCase {
    name: &'static str,
    ambient_laeq_db: f64,
    wind_mps: f64,
    note: &'static str,
}

fn environments() -> Vec<EnvCase> {
    vec![
        EnvCase {
            name: "quiet_rural",
            ambient_laeq_db: 35.0,
            wind_mps: 0.0,
            note: "very quiet rural daytime, ~30-40 dB(A), calm (wind is studied separately)",
        },
        EnvCase {
            name: "suburban",
            ambient_laeq_db: 48.0,
            wind_mps: 0.0,
            note: "quiet-to-normal suburban residential daytime, ~45-52 dB(A), calm",
        },
        EnvCase {
            name: "urban",
            ambient_laeq_db: 60.0,
            wind_mps: 0.0,
            note: "urban residential near traffic, ~55-66 dB(A), calm",
        },
        EnvCase {
            name: "breezy_rural",
            ambient_laeq_db: 35.0,
            wind_mps: 3.0,
            note: "quiet rural site in a light breeze (3 m/s at the mic)",
        },
        EnvCase {
            name: "windy_open",
            ambient_laeq_db: 42.0,
            wind_mps: 8.0,
            note: "open field in a fresh breeze (8 m/s at the mic): wind on the capsule dominates",
        },
    ]
}

#[derive(Serialize, Clone)]
struct HwCase {
    name: &'static str,
    mics: usize,
    spacing_m: f64,
    self_noise_dba: f64,
    windscreen_db: f64,
    note: &'static str,
}

fn hardware() -> Vec<HwCase> {
    vec![
        HwCase {
            name: "mems_single",
            mics: 1,
            spacing_m: 0.0,
            self_noise_dba: 33.0,
            windscreen_db: 0.0,
            note: "one bare INMP441-class MEMS mic (SNR 61 dB(A) -> self-noise 94-61 = 33 dB(A))",
        },
        HwCase {
            name: "measurement_mic",
            mics: 1,
            spacing_m: 0.0,
            self_noise_dba: 18.0,
            windscreen_db: 12.0,
            note:
                "one low-noise condenser / class-1 measurement capsule (~15-20 dB(A)) with a foam \
                   windscreen (~10-15 dB wind reduction, assumed 12)",
        },
        HwCase {
            name: "mems_ula4_doa",
            mics: 4,
            spacing_m: 0.043,
            self_noise_dba: 33.0,
            windscreen_db: 0.0,
            note: "the drone-doa simulation geometry: 4 MEMS mics, 4.3 cm spacing (13 cm aperture)",
        },
        HwCase {
            name: "mems_ula8_doa",
            mics: 8,
            spacing_m: 0.043,
            self_noise_dba: 33.0,
            windscreen_db: 0.0,
            note: "drone-doa spacing extended to 8 mics (30 cm aperture)",
        },
        HwCase {
            name: "mems_ula8_15cm",
            mics: 8,
            spacing_m: 0.15,
            self_noise_dba: 33.0,
            windscreen_db: 0.0,
            note: "8 MEMS mics at 15 cm (1.05 m aperture; Ghouli 2026 used 15 cm spacing)",
        },
        HwCase {
            name: "mems_ula16_15cm",
            mics: 16,
            spacing_m: 0.15,
            self_noise_dba: 33.0,
            windscreen_db: 0.0,
            note: "16 MEMS mics at 15 cm (2.25 m aperture)",
        },
        HwCase {
            name: "mems_ula8_ideal",
            mics: 8,
            spacing_m: 10.0,
            self_noise_dba: 33.0,
            windscreen_db: 0.0,
            note: "IDEALISED bound: 8 mics with all noise uncorrelated, i.e. the textbook \
                   10 log10 N = 9 dB array gain. Not achievable against diffuse ambient noise \
                   with a compact array; shown to expose that assumption",
        },
    ]
}

fn scenario(src: &SourceCase, env: &EnvCase, hw: &HwCase, atm: Atmosphere) -> Scenario {
    Scenario {
        source: Source { lwa_db: src.lwa_db },
        atmosphere: atm,
        excess_atten_db: src.excess_atten_db,
        environment: Environment {
            ambient_laeq_db: env.ambient_laeq_db,
            wind_mps: env.wind_mps,
        },
        microphone: Microphone {
            self_noise_dba: hw.self_noise_dba,
            windscreen_db: hw.windscreen_db,
        },
        array: UlaArray {
            mics: hw.mics,
            spacing_m: hw.spacing_m,
        },
        placement_signal_db: 0.0,
        placement_ambient_db: 0.0,
    }
}

// ---------------------------------------------------------------- detectors --

#[derive(Serialize, Clone)]
struct Detector {
    name: String,
    /// `reference-assumption` or `measured:<results dir>`.
    source: String,
    /// False-positive rate this curve is evaluated at.
    fpr: f64,
    note: String,
    /// `Pd(SNR)` points, SNR in dB (broadband, drone-bench definition).
    points: Vec<CurvePoint>,
}

#[derive(Serialize, Clone, Copy)]
struct CurvePoint {
    snr_db: f64,
    pd: f64,
}

impl Detector {
    fn pd(&self, snr_db: f64) -> f64 {
        let pts: Vec<(f64, f64)> = self.points.iter().map(|p| (p.snr_db, p.pd)).collect();
        interp_pd(&pts, snr_db)
    }
}

/// Reference curves, sampled densely so they share the interpolation path.
fn reference_detectors(fpr_strict: f64, fpr_cue: f64) -> Vec<Detector> {
    let sample = |snr50: f64, width: f64, ceil: f64| -> Vec<CurvePoint> {
        (-60..=40)
            .map(|i| {
                let s = i as f64;
                CurvePoint {
                    snr_db: s,
                    pd: logistic_pd(s, snr50, width, ceil),
                }
            })
            .collect()
    };
    vec![
        Detector {
            name: "ref_strict".into(),
            source: "reference-assumption".into(),
            fpr: fpr_strict,
            note: "logistic in white-noise-equivalent SNR, half-ceiling at -8 dB (where the \
                   synthetic drone-bench sweep's detectors reach Pd 0.5 at 5 % FPR), width 3 dB, \
                   ceiling 0.72 = assumed recall ceiling of a stand-alone detector on unseen \
                   drone models at a calibrated threshold. Stand-alone alarm, low false-alarm \
                   budget."
                .into(),
            points: sample(-8.0, 3.0, 0.72),
        },
        Detector {
            name: "ref_cueing".into(),
            source: "reference-assumption".into(),
            fpr: fpr_cue,
            note: "logistic in white-noise-equivalent SNR, half-ceiling at -12 dB (synthetic \
                   sweep's detectors reach Pd 0.5 near -10..-15 dB at 20 % FPR; on DADS the \
                   learned/cepstral ones keep ROC-AUC > 0.95 at -10 dB), width 3 dB, ceiling \
                   0.87 = assumed recall ceiling of a recall-first ensemble on unseen drones. Tier-0 \
                   cue: higher false-alarm rate, confirmed by a second sensor."
                .into(),
            points: sample(-12.0, 3.0, 0.87),
        },
        Detector {
            name: "ref_tonal_bound".into(),
            source: "reference-assumption".into(),
            fpr: fpr_strict,
            note: "BOUND, not a detector we have: a near-ideal harmonic (blade-pass comb) \
                   detector. The strongest harmonic carries roughly a third to a half of the \
                   drone's power, so in a 16 Hz FFT bin it stands ~24-27 dB above the \
                   white-equivalent SNR; averaging the ~15 frames of a 1 s window needs only a \
                   few dB in-bin for Pd 0.5. Half-ceiling at -22 dB, width 3 dB, ceiling 0.95. \
                   Our best measured detector (hps) is ~7-10 dB short of this on synthetic data."
                .into(),
            points: sample(-22.0, 3.0, 0.95),
        },
    ]
}

/// TPR at a target FPR from raw `(score, label)` pairs: threshold just above
/// the `floor(fpr * n_neg)`-th highest negative score, so the realised FPR is
/// `<= fpr`.
fn tpr_at_fpr(scores: &[(f64, u8)], fpr: f64) -> Option<f64> {
    let mut neg: Vec<f64> = scores.iter().filter(|p| p.1 == 0).map(|p| p.0).collect();
    let pos: Vec<f64> = scores.iter().filter(|p| p.1 == 1).map(|p| p.0).collect();
    if neg.is_empty() || pos.is_empty() {
        return None;
    }
    neg.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let k = (fpr * neg.len() as f64).floor() as usize;
    if k >= neg.len() {
        return Some(1.0);
    }
    let thr = neg[k];
    let tp = pos.iter().filter(|&&s| s > thr).count();
    Some(tp as f64 / pos.len() as f64)
}

/// SNR (dB) the `snr_clean` run is placed at (same convention as
/// `benchmarks/robustness.py`).
const CLEAN_SNR_DB: f64 = 40.0;

/// One SNR level of one approach: `(snr_db, [(score, label)])`.
type SnrRun = (f64, Vec<(f64, u8)>);

/// Load measured `Pd(SNR)` curves from `results_dir/snr_*/<approach>.json`.
fn measured_detectors(
    results_dir: &Path,
    filter: &[String],
    fprs: &[(f64, &str)],
) -> Result<Vec<Detector>, Box<dyn Error>> {
    // approach -> list of (snr, scores)
    let mut runs: BTreeMap<String, Vec<SnrRun>> = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(results_dir) else {
        return Ok(Vec::new());
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(tag) = name.strip_prefix("snr_") else {
            continue;
        };
        if !e.path().is_dir() {
            continue;
        }
        let snr = if tag == "clean" {
            CLEAN_SNR_DB
        } else if let Ok(v) = tag.parse::<f64>() {
            v
        } else {
            continue;
        };
        for f in std::fs::read_dir(e.path())?.flatten() {
            let p = f.path();
            if p.extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            let Some(approach) = v.get("approach").and_then(|a| a.as_str()) else {
                continue;
            };
            if !filter.is_empty() && !filter.iter().any(|f| f == approach) {
                continue;
            }
            let Some(arr) = v.get("scores").and_then(|s| s.as_array()) else {
                continue;
            };
            let scores: Vec<(f64, u8)> = arr
                .iter()
                .filter_map(|o| {
                    let s = o.get("s")?.as_f64()?;
                    let y = o.get("y")?.as_u64()? as u8;
                    Some((s, y))
                })
                .collect();
            runs.entry(approach.to_string())
                .or_default()
                .push((snr, scores));
        }
    }
    let mut out = Vec::new();
    for (approach, mut levels) in runs {
        levels.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if levels.len() < 2 {
            continue;
        }
        for &(fpr, tag) in fprs {
            let points: Vec<CurvePoint> = levels
                .iter()
                .filter_map(|(snr, sc)| {
                    tpr_at_fpr(sc, fpr).map(|pd| CurvePoint { snr_db: *snr, pd })
                })
                .collect();
            out.push(Detector {
                name: format!("{approach}@{tag}"),
                source: format!("measured:{}", results_dir.display()),
                fpr,
                note: format!(
                    "TPR at FPR <= {fpr} from drone-bench white-noise SNR sweep ({} levels; \
                     snr_clean placed at {CLEAN_SNR_DB} dB). Synthetic or DADS clips: \
                     in-distribution, so optimistic for unseen drones.",
                    levels.len()
                ),
                points,
            });
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ outputs --

#[derive(Serialize)]
struct RangeTriple {
    pessimistic: Option<f64>,
    nominal: Option<f64>,
    optimistic: Option<f64>,
}

#[derive(Serialize)]
struct DistPoint {
    r_m: f64,
    snr_db_nominal: f64,
    pd_pessimistic: f64,
    pd_nominal: f64,
    pd_optimistic: f64,
}

#[derive(Serialize)]
struct Cell {
    environment: String,
    hardware: String,
    detector: String,
    integration_s: f64,
    band_select: bool,
    /// Farthest range with Pd >= pd_target per source case (null = never).
    range_m: RangeTriple,
    curve: Vec<DistPoint>,
}

#[derive(Serialize)]
struct LeverResult {
    environment: String,
    lever: String,
    description: String,
    /// Equivalent SNR change at the baseline's nominal range, dB (null when the
    /// lever changes the detector curve rather than the SNR).
    delta_snr_db: Option<f64>,
    range_before_m: Option<f64>,
    range_after_m: Option<f64>,
    range_factor: Option<f64>,
}

#[derive(Serialize)]
struct AtmosRow {
    label: &'static str,
    temp_c: f64,
    rel_humidity_pct: f64,
    environment: String,
    hardware: String,
    detector: String,
    range_nominal_m: Option<f64>,
}

#[derive(Serialize)]
struct BandRow {
    f_hz: f64,
    a_weight_db: f64,
    alpha_db_per_km: f64,
    source_1m_db: f64,
    signal_at_ref_db: f64,
    noise_by_env_db: BTreeMap<String, f64>,
}

#[derive(Serialize)]
struct LitRow {
    system: &'static str,
    range_m: &'static str,
    note: &'static str,
}

#[derive(Serialize)]
struct Params {
    pd_target: f64,
    fpr_strict: f64,
    fpr_cue: f64,
    atmosphere: AtmosOut,
    r_min_m: f64,
    r_max_m: f64,
    integration_ref_s: f64,
    band_budget_ref_range_m: f64,
}

#[derive(Serialize)]
struct AtmosOut {
    temp_c: f64,
    rel_humidity_pct: f64,
    pressure_kpa: f64,
}

#[derive(Serialize)]
struct Study {
    schema: &'static str,
    description: &'static str,
    assumptions: Vec<&'static str>,
    params: Params,
    source_cases: Vec<SourceCase>,
    environments: Vec<EnvCase>,
    hardware: Vec<HwCase>,
    detectors: Vec<Detector>,
    band_budget: Vec<BandRow>,
    cells: Vec<Cell>,
    levers: Vec<LeverResult>,
    atmosphere_sensitivity: Vec<AtmosRow>,
    literature: Vec<LitRow>,
}

const R_MIN: f64 = 1.0;
const BAND_REF_R: f64 = 100.0;

fn dist_grid(r_max: f64) -> Vec<f64> {
    let n = 60;
    let (lo, hi) = (5.0f64.log10(), r_max.log10());
    (0..n)
        .map(|i| 10f64.powf(lo + (hi - lo) * i as f64 / (n - 1) as f64))
        .map(|r| (r * 10.0).round() / 10.0)
        .collect()
}

fn round1(x: Option<f64>) -> Option<f64> {
    x.map(|v| (v * 10.0).round() / 10.0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    let atm = Atmosphere {
        temp_c: cli.temp_c,
        rel_humidity_pct: cli.rh,
        pressure_kpa: 101.325,
    };
    let srcs = source_cases();
    let envs = environments();
    let hws = hardware();

    let filter: Vec<String> = cli
        .approaches
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let mut detectors = reference_detectors(cli.fpr_strict, cli.fpr_cue);
    let measured = measured_detectors(
        &cli.results_dir,
        &filter,
        &[(cli.fpr_strict, "strict"), (cli.fpr_cue, "cue")],
    )?;
    println!(
        "detector curves: 3 reference + {} measured (from {})",
        measured.len(),
        cli.results_dir.display()
    );
    detectors.extend(measured);

    let base_opts = DetectOptions::default();
    let range_of = |scn: &Scenario, opts: &DetectOptions, det: &Detector| {
        detection_range_m(scn, opts, |s| det.pd(s), cli.pd_target, R_MIN, cli.r_max)
    };

    // ---- Cells: every environment x hardware x detector, 3 source cases. ----
    let grid = dist_grid(cli.r_max);
    let mut cells = Vec::new();
    for env in &envs {
        for hw in &hws {
            for det in &detectors {
                let scn: Vec<Scenario> = srcs.iter().map(|s| scenario(s, env, hw, atm)).collect();
                let rr: Vec<Option<f64>> = scn
                    .iter()
                    .map(|s| round1(range_of(s, &base_opts, det)))
                    .collect();
                let curve = grid
                    .iter()
                    .map(|&r| {
                        let e: Vec<f64> = scn
                            .iter()
                            .map(|s| effective_snr_db(s, &base_opts, r))
                            .collect();
                        DistPoint {
                            r_m: r,
                            snr_db_nominal: (e[1] * 100.0).round() / 100.0,
                            pd_pessimistic: det.pd(e[0]),
                            pd_nominal: det.pd(e[1]),
                            pd_optimistic: det.pd(e[2]),
                        }
                    })
                    .collect();
                cells.push(Cell {
                    environment: env.name.into(),
                    hardware: hw.name.into(),
                    detector: det.name.clone(),
                    integration_s: base_opts.integration_s,
                    band_select: false,
                    range_m: RangeTriple {
                        pessimistic: rr[0],
                        nominal: rr[1],
                        optimistic: rr[2],
                    },
                    curve,
                });
            }
        }
    }

    // ---- Summary print (reference detectors). ----
    println!(
        "\nDetection range (m) at Pd >= {} | nominal [pessimistic .. optimistic] | 1 s window",
        cli.pd_target
    );
    let fmt = |x: Option<f64>| x.map_or("-".to_string(), |v| format!("{v:.0}"));
    for det_name in ["ref_strict", "ref_cueing", "ref_tonal_bound"] {
        println!("\n  detector {det_name}");
        print!("  {:<18}", "hardware");
        for env in &envs {
            print!(" {:>22}", env.name);
        }
        println!();
        for hw in &hws {
            print!("  {:<18}", hw.name);
            for env in &envs {
                let c = cells
                    .iter()
                    .find(|c| {
                        c.environment == env.name && c.hardware == hw.name && c.detector == det_name
                    })
                    .expect("cell");
                print!(
                    " {:>22}",
                    format!(
                        "{} [{}..{}]",
                        fmt(c.range_m.nominal),
                        fmt(c.range_m.pessimistic),
                        fmt(c.range_m.optimistic)
                    )
                );
            }
            println!();
        }
    }

    // ---- Levers, relative to a single bare MEMS mic + strict detector. ----
    let nominal = &srcs[1];
    let det_strict = &detectors[0];
    let det_cue = &detectors[1];
    let det_bound = &detectors[2];
    let hw_of = |n: &str| hws.iter().find(|h| h.name == n).expect("hw").clone();
    let mut levers = Vec::new();
    for env in &envs {
        let base = scenario(nominal, env, &hw_of("mems_single"), atm);
        let r0 = range_of(&base, &base_opts, det_strict);
        let snr0 = r0.map(|r| effective_snr_db(&base, &base_opts, r));
        let mut push =
            |lever: &str, desc: &str, scn: Scenario, opts: DetectOptions, det: &Detector| {
                let r1 = range_of(&scn, &opts, det);
                let delta = if std::ptr::eq(det, det_strict) {
                    match (r0, snr0) {
                        (Some(r), Some(s0)) => {
                            Some(((effective_snr_db(&scn, &opts, r) - s0) * 100.0).round() / 100.0)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                levers.push(LeverResult {
                    environment: env.name.into(),
                    lever: lever.into(),
                    description: desc.into(),
                    delta_snr_db: delta,
                    range_before_m: round1(r0),
                    range_after_m: round1(r1),
                    range_factor: match (r0, r1) {
                        (Some(a), Some(b)) if a > 0.0 => Some((b / a * 100.0).round() / 100.0),
                        _ => None,
                    },
                });
            };
        for hw_name in [
            "mems_ula4_doa",
            "mems_ula8_doa",
            "mems_ula8_15cm",
            "mems_ula16_15cm",
            "mems_ula8_ideal",
        ] {
            let hw = hw_of(hw_name);
            push(
                &format!("array:{hw_name}"),
                hw.note,
                scenario(nominal, env, &hw, atm),
                base_opts,
                det_strict,
            );
        }
        for t in [4.0, 10.0] {
            push(
                &format!("integration:{t}s"),
                "longer detection window (energy-detector law, +5 log10(T / 1 s) dB); assumes the \
                 drone and the noise are stationary over the window",
                base,
                DetectOptions {
                    integration_s: t,
                    band_select: false,
                },
                det_strict,
            );
        }
        push(
            "band_select",
            "optimal spectral weighting: listen where the drone-to-noise ratio is best, e.g. \
             adaptive whitening / band selection around the blade-pass harmonics (idealised \
             Eckart bound: the spectra are known)",
            base,
            DetectOptions {
                integration_s: 1.0,
                band_select: true,
            },
            det_strict,
        );
        let mut m = base;
        m.microphone.self_noise_dba = 18.0;
        push(
            "mic:low_self_noise",
            "swap the 33 dB(A) MEMS capsule for an ~18 dB(A) low-noise condenser (no windscreen)",
            m,
            base_opts,
            det_strict,
        );
        for (name, db, desc) in [
            (
                "windscreen:foam",
                12.0,
                "foam windscreen (~10-15 dB wind-noise reduction, assumed 12)",
            ),
            (
                "windscreen:fur",
                25.0,
                "furry / basket windscreen (~20-30 dB, assumed 25)",
            ),
        ] {
            let mut w = base;
            w.microphone.windscreen_db = db;
            push(name, desc, w, base_opts, det_strict);
        }
        let mut b = base;
        b.placement_signal_db = 6.0;
        b.placement_ambient_db = 3.0;
        push(
            "placement:boundary",
            "mic flush on a hard ground plate: direct + reflected wave add coherently (+6 dB \
             signal), diffuse ambient adds incoherently (+3 dB)",
            b,
            base_opts,
            det_strict,
        );
        let mut q = base;
        q.placement_ambient_db = -6.0;
        q.environment.wind_mps = (env.wind_mps * 0.5).max(0.0);
        push(
            "placement:shielded_site",
            "site the sensor 6 dB quieter (away from roads / behind a building from the noise \
             source) and in the lee (half the wind speed)",
            q,
            base_opts,
            det_strict,
        );
        push(
            "cueing:tier0",
            "tiered cueing: run acoustics as a high-recall tier-0 wake-up at ~20 % FPR and let \
             a camera / radar confirm, instead of a stand-alone alarm at ~5 % FPR",
            base,
            base_opts,
            det_cue,
        );
        push(
            "detector:tonal_bound",
            "replace today's detector by a near-ideal blade-pass harmonic detector (the \
             ref_tonal_bound curve): the headroom left in the algorithm itself",
            base,
            base_opts,
            det_bound,
        );
        let mut all = scenario(nominal, env, &hw_of("mems_ula8_15cm"), atm);
        all.microphone.windscreen_db = 25.0;
        push(
            "combined",
            "8-mic 15 cm array + fur windscreens + 4 s window + band selection + tier-0 cueing",
            all,
            DetectOptions {
                integration_s: 4.0,
                band_select: true,
            },
            det_cue,
        );
    }

    println!("\nLevers (nominal drone, single bare MEMS mic, ref_strict baseline):");
    for l in &levers {
        println!(
            "  {:<12} {:<26} {:>7} m -> {:>7} m  (x{})",
            l.environment,
            l.lever,
            fmt(l.range_before_m),
            fmt(l.range_after_m),
            l.range_factor.map_or("-".into(), |f| format!("{f:.2}"))
        );
    }

    // ---- Atmosphere sensitivity. ----
    let mut atmos_rows = Vec::new();
    for (label, t, rh) in [
        ("nominal_15C_70pct", cli.temp_c, cli.rh),
        ("hot_dry_30C_20pct", 30.0, 20.0),
        ("cold_humid_0C_90pct", 0.0, 90.0),
        ("cold_dry_0C_30pct", 0.0, 30.0),
    ] {
        let a = Atmosphere {
            temp_c: t,
            rel_humidity_pct: rh,
            pressure_kpa: 101.325,
        };
        for env_name in ["quiet_rural", "suburban"] {
            let env = envs.iter().find(|e| e.name == env_name).expect("env");
            for hw_name in ["mems_single", "mems_ula16_15cm"] {
                let scn = scenario(nominal, env, &hw_of(hw_name), a);
                atmos_rows.push(AtmosRow {
                    label,
                    temp_c: t,
                    rel_humidity_pct: rh,
                    environment: env_name.into(),
                    hardware: hw_name.into(),
                    detector: det_cue.name.clone(),
                    range_nominal_m: round1(range_of(&scn, &base_opts, det_cue)),
                });
            }
        }
    }

    // ---- Band budget at a reference range (nominal source, single MEMS). ----
    let ref_scn = scenario(nominal, &envs[0], &hw_of("mems_single"), atm);
    let src_1m = ref_scn.source.band_levels_1m();
    let sig = ref_scn.signal_band_levels(BAND_REF_R);
    let noise_by_env: Vec<(String, [f64; N_BANDS])> = envs
        .iter()
        .map(|e| {
            (
                e.name.to_string(),
                scenario(nominal, e, &hw_of("mems_single"), atm).noise_band_levels(),
            )
        })
        .collect();
    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    let band_budget = (0..N_BANDS)
        .map(|b| BandRow {
            f_hz: BAND_CENTERS_HZ[b],
            a_weight_db: r2(a_weight_db(BAND_CENTERS_HZ[b])),
            alpha_db_per_km: r2(atm.alpha_db_per_m(BAND_CENTERS_HZ[b]) * 1000.0),
            source_1m_db: r2(src_1m[b]),
            signal_at_ref_db: r2(sig[b]),
            noise_by_env_db: noise_by_env
                .iter()
                .map(|(n, v)| (n.clone(), r2(v[b])))
                .collect(),
        })
        .collect();

    let study = Study {
        schema: "range-study/v1",
        description: "Acoustic detection-range link budget for small multirotor drones. MODEL, \
                      not measurement: only the detector Pd(SNR) curves are measured.",
        assumptions: vec![
            "Source: A-weighted sound power L_WA (EU 2019/945 label quantity) -> SPL at 1 m = L_WA - 11 dB, generic multirotor spectrum shape (link_budget::SOURCE_SHAPE_DB)",
            "Propagation: spherical spreading 20 log10(r) + ISO 9613-1 absorption per 1/3-octave band + one scalar excess attenuation (ground, refraction, turbulence, directivity) swept per source case",
            "Ambient noise: A-weighted L_Aeq per environment with the EN 1793-3 traffic spectrum shape; mic self-noise white from the datasheet; wind noise 65 dB(A) at 5 m/s on a bare capsule scaling 40 log10(U), -6 dB/octave",
            "Array: broadside delay-and-sum; uncorrelated noise / N; diffuse ambient / diffuse-field directivity (sinc coherence); signal assumed fully coherent (far field, beam steered at the drone)",
            "SNR: white-noise-equivalent over 100 Hz - 7 kHz (signal power / (signal-weighted mean noise PSD x 8 kHz)), so that Pd(SNR) curves measured by drone-bench --snr against WHITE noise transfer to red real-world noise",
            "Detection range = farthest distance with Pd >= pd_target at the detector's FPR; 1 s window unless noted",
        ],
        params: Params {
            pd_target: cli.pd_target,
            fpr_strict: cli.fpr_strict,
            fpr_cue: cli.fpr_cue,
            atmosphere: AtmosOut {
                temp_c: atm.temp_c,
                rel_humidity_pct: atm.rel_humidity_pct,
                pressure_kpa: atm.pressure_kpa,
            },
            r_min_m: R_MIN,
            r_max_m: cli.r_max,
            integration_ref_s: 1.0,
            band_budget_ref_range_m: BAND_REF_R,
        },
        source_cases: srcs.clone(),
        environments: envs.clone(),
        hardware: hws.clone(),
        detectors,
        band_budget,
        cells,
        levers,
        atmosphere_sensitivity: atmos_rows,
        literature: vec![
            LitRow { system: "Ghouli et al. 2026 (Acta Acustica), 8 INMP441 MEMS, 15 cm square", range_m: "50-60", note: "DJI Phantom, outdoor, measured" },
            LitRow { system: "Fraunhofer IDMT (2025), fielded acoustic sensor", range_m: "50-200", note: "vendor statement" },
            LitRow { system: "Squarehead Discovair G2+, 128-mic array", range_m: "90 / 120 / 180", note: "DJI Spark / Mavic Pro / S1000, vendor datasheet" },
            LitRow { system: "Kim et al. 2023 (ICAART), drone-to-drone", range_m: "20-60", note: "accuracy falls 78 % -> 61 % from 20 to 60 m; ego-noise" },
            LitRow { system: "Benyamin et al., 27 cm tetrahedral array", range_m: "600", note: "high outlier" },
            LitRow { system: "Acoustic C-UAS class (reviews)", range_m: "300-500 best case", note: "degrades hard in noise" },
        ],
    };

    if let Some(parent) = cli.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&cli.out, serde_json::to_string_pretty(&study)?)?;
    println!("\nwrote {}", cli.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tpr_at_fpr_basics() {
        // 4 negatives, 4 positives, perfectly separated.
        let s = [
            (0.1, 0),
            (0.2, 0),
            (0.3, 0),
            (0.4, 0),
            (0.6, 1),
            (0.7, 1),
            (0.8, 1),
            (0.9, 1),
        ];
        assert_eq!(tpr_at_fpr(&s, 0.0), Some(1.0));
        // Overlap: one positive below the top negative.
        let s = [
            (0.1, 0),
            (0.2, 0),
            (0.3, 0),
            (0.95, 0),
            (0.6, 1),
            (0.7, 1),
            (0.8, 1),
            (0.99, 1),
        ];
        assert_eq!(tpr_at_fpr(&s, 0.0), Some(0.25));
        assert_eq!(tpr_at_fpr(&s, 0.25), Some(1.0));
        assert_eq!(tpr_at_fpr(&[(0.5, 1)], 0.1), None);
    }

    #[test]
    fn reference_curves_are_monotone_and_capped() {
        for d in reference_detectors(0.05, 0.2) {
            let mut prev = -1.0;
            for p in &d.points {
                assert!(p.pd >= prev && p.pd <= 0.951);
                prev = p.pd;
            }
        }
    }

    #[test]
    fn grid_is_increasing() {
        let g = dist_grid(5000.0);
        assert!(g.windows(2).all(|w| w[1] > w[0]));
        assert!((g[0] - 5.0).abs() < 0.1 && (g[g.len() - 1] - 5000.0).abs() < 1.0);
    }
}
