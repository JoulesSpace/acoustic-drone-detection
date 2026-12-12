//! `heldoutdas` - held-out evaluation on DroneAudioSet, a source NOT in DADS.
//!
//! `xeval` and `heldout-local` pair local drone recordings with ESC-50
//! negatives; in both, at least one class lives inside
//! the DADS merge, so the ROC-AUC is optimistic. **DroneAudioSet** (`ahlab-drone-project`, HF, MIT)
//! is not part of DADS, and it provides BOTH classes from one recording setup:
//!
//! * positives: `drone-only` (rotor noise, no other source) and
//!   `drone-with-source` (rotor noise plus a played-back sound),
//! * negatives: `source-only` (the same played-back sounds, or room silence,
//!   with no drone).
//!
//! So here the ROC-AUC is held out on both sides. The subset is streamed by
//! `scripts/download_droneaudioset.py` (evenly spaced parquet shards, first mic
//! channel, 1 s windows) into `data/droneaudioset/labels.csv`.
//!
//! ## Honest framing (also written into the JSON)
//! * DroneAudioSet was recorded for drone-based search and rescue: the mics sit
//!   close to the drone (tens of cm) in indoor rooms. That is near-field,
//!   high drone SNR, which is easier than far-field counter-UAS detection in
//!   one respect (loud rotor) and harder in another (mic placement, ego-noise
//!   spectra and rooms unlike DADS). Read it as "a different domain", not as a
//!   field-range number. It has few airframes, so it does not replace a test
//!   on many different drone models (see `heldout-local`).
//! * Windows cut from one recording are correlated, so the bootstrap CIs
//!   resample whole recordings, not windows.
//!
//! ## Protocol (mirrors `heldout-local`)
//! 1. FIT every approach on the DADS fit split.
//! 2. Pick its best-F1 threshold on the DADS calibration slice (no test peeking).
//! 3. Score every DroneAudioSet window; report ROC-AUC, recall / F1 / FPR at the
//!    fixed 0.5 threshold and at the DADS-calibrated threshold, sub-AUCs for
//!    `drone-only` and `drone-with-source` vs `source-only`, and a per-factor
//!    breakdown (drone, mic, mic distance, throttle, room, loudness).

use std::collections::BTreeMap;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use serde::Serialize;

use drone_bench::approaches;
use drone_bench::dataset::{
    drop_test_duplicates, recording_groups, recording_key, Dataset, Sample,
};
use drone_bench::metrics::{best_f1, confusion, evaluate, roc_auc, ScoreLabel};
use drone_bench::rigor::{self, DatasetMeta, MetricCis, RunMeta};
use drone_bench::Approach;

#[derive(Parser)]
#[command(
    name = "heldoutdas",
    version,
    about = "Held-out eval on DroneAudioSet (both classes outside the DADS merge)"
)]
struct Cli {
    /// DADS dataset root containing `labels.csv` (the TRAIN source).
    #[arg(long, default_value = "data/dads")]
    dads: PathBuf,
    /// DADS manifest filename inside `--dads`.
    #[arg(long, default_value = "labels.csv")]
    dads_manifest: String,
    /// DroneAudioSet subset root (from scripts/download_droneaudioset.py).
    #[arg(long, default_value = "data/droneaudioset")]
    das: PathBuf,
    /// DroneAudioSet manifest filename inside `--das`.
    #[arg(long, default_value = "labels.csv")]
    das_manifest: String,
    /// Fraction of each DADS class used for fitting; the rest calibrates the
    /// best-F1 operating threshold.
    #[arg(long, default_value_t = 0.7)]
    train_frac: f32,
    /// Fixed decision threshold for the un-calibrated columns.
    #[arg(long, default_value_t = 0.5)]
    threshold: f32,
    /// RNG seed for the DADS fit/calibration split.
    #[arg(long, default_value_t = 1)]
    seed: u32,
    /// Bootstrap resamples for the 95% CIs (0 disables them).
    #[arg(long, default_value_t = rigor::DEFAULT_N_BOOT)]
    n_boot: usize,
    /// Bootstrap RNG seed (independent of `--seed`).
    #[arg(long, default_value_t = rigor::DEFAULT_BOOT_SEED)]
    boot_seed: u32,
    /// Output JSON path.
    #[arg(long, default_value = "benchmarks/results/heldoutdas.json")]
    out: PathBuf,
}

/// Recording-condition factors parsed from the window id (see the download
/// script's slug format), used for the per-factor breakdown.
const FACTOR_PREFIXES: &[(&str, &str)] = &[
    ("drone", "drone"),
    ("mic-dist-", "mic_distance"),
    ("throttle-", "throttle"),
    ("room", "room"),
    ("speaker-loudness-", "source_loudness"),
    ("mic1", "mic"),
    ("mic2", "mic"),
    ("mic3", "mic"),
];

/// `(factor, value)` pairs for one window id.
fn factors(id: &str) -> Vec<(&'static str, String)> {
    let key = recording_key(id);
    let slug = key.rsplit('/').next().unwrap_or(&key);
    let mut out = Vec::new();
    for tok in slug.split('_') {
        for &(prefix, factor) in FACTOR_PREFIXES {
            if tok.starts_with(prefix) {
                let value = if factor == "drone" {
                    tok.trim_end_matches("-only").to_string()
                } else {
                    tok.to_string()
                };
                out.push((factor, value));
                break;
            }
        }
    }
    if slug.ends_with("-silence") {
        out.push(("source_content", "silence".to_string()));
    } else if id.starts_with("source-only") || id.starts_with("drone-with-source") {
        out.push(("source_content", "sound".to_string()));
    }
    out
}

/// Subset config (`drone-only`, `drone-with-source`, `source-only`) of a window.
fn config_of(id: &str) -> &str {
    id.split('/').next().unwrap_or(id)
}

#[derive(Serialize)]
struct GroupRate {
    /// Factor value or subset config.
    value: String,
    label: u8,
    n: usize,
    /// Fraction called "drone" at the DADS-calibrated threshold (recall for
    /// positives, false-positive rate for negatives).
    rate_calibrated: f32,
    /// Same at the fixed threshold.
    rate_fixed: f32,
    mean_score: f32,
}

#[derive(Serialize)]
struct ApproachDas {
    approach: String,
    description: String,
    /// ROC-AUC over all windows (held out on both classes).
    roc_auc: f32,
    /// `drone-only` vs `source-only` ROC-AUC.
    roc_auc_drone_only: f32,
    /// `drone-with-source` vs `source-only` ROC-AUC.
    roc_auc_drone_with_source: f32,
    pr_auc: f32,
    recall_fixed: f32,
    precision_fixed: f32,
    f1_fixed: f32,
    fpr_fixed: f32,
    dads_calibrated_threshold: f32,
    dads_calib_f1: f32,
    recall_calibrated: f32,
    precision_calibrated: f32,
    f1_calibrated: f32,
    fpr_calibrated: f32,
    /// Best F1 over thresholds picked on the TEST scores (optimistic; shown only
    /// to separate ranking quality from calibration).
    f1_oracle_best: f32,
    brier: f32,
    /// Bootstrap 95% CIs at the fixed threshold, resampling whole recordings.
    #[serde(skip_serializing_if = "Option::is_none")]
    ci: Option<MetricCis>,
    /// Same at the DADS-calibrated threshold.
    #[serde(skip_serializing_if = "Option::is_none")]
    ci_calibrated: Option<MetricCis>,
    /// Per-window `(score, label, recording group)` on the held-out test, for
    /// the DET curve and recording-level bootstraps in the plots.
    scores: Vec<ScoreLabel>,
    per_config: Vec<GroupRate>,
    /// factor -> per-value rates.
    per_factor: BTreeMap<String, Vec<GroupRate>>,
    mean_infer_ms: f64,
}

#[derive(Serialize)]
struct DasReport {
    description: &'static str,
    framing: &'static str,
    fixed_threshold: f32,
    train_frac: f32,
    n_dads_fit: usize,
    n_dads_calib: usize,
    n_test: usize,
    n_test_pos: usize,
    n_test_neg: usize,
    n_test_recordings: usize,
    test_configs: BTreeMap<String, usize>,
    positives_held_out: bool,
    negatives_held_out: bool,
    /// DADS fit clips identical to a test clip / dropped with their groups.
    fit_duplicates_of_test: usize,
    fit_dropped_for_overlap: usize,
    /// Sorted by ROC-AUC descending.
    approaches: Vec<ApproachDas>,
    run_meta: RunMeta,
}

fn score_samples(approach: &dyn Approach, samples: &[Sample]) -> (Vec<(f32, u8)>, f64) {
    let mut scored = Vec::with_capacity(samples.len());
    let mut infer_secs = 0.0_f64;
    for s in samples {
        let t0 = Instant::now();
        let conf = approach.score(&s.samples, s.sample_rate).clamp(0.0, 1.0);
        infer_secs += t0.elapsed().as_secs_f64();
        scored.push((conf, s.label));
    }
    (scored, infer_secs)
}

fn rate_at(scored: &[(f32, u8)], threshold: f32) -> f32 {
    if scored.is_empty() {
        return 0.0;
    }
    scored.iter().filter(|&&(s, _)| s >= threshold).count() as f32 / scored.len() as f32
}

fn group_rate(value: String, label: u8, scored: &[(f32, u8)], cal: f32, fixed: f32) -> GroupRate {
    GroupRate {
        value,
        label,
        n: scored.len(),
        rate_calibrated: rate_at(scored, cal),
        rate_fixed: rate_at(scored, fixed),
        mean_score: scored.iter().map(|&(s, _)| s).sum::<f32>() / scored.len().max(1) as f32,
    }
}

/// AUC of one positive config against all negatives.
fn sub_auc(test: &[Sample], scored: &[(f32, u8)], pos_config: &str) -> f32 {
    let sub: Vec<(f32, u8)> = test
        .iter()
        .zip(scored)
        .filter(|(s, _)| s.label == 0 || config_of(&s.id) == pos_config)
        .map(|(_, &sl)| sl)
        .collect();
    roc_auc(&sub)
}

fn fpr(scored: &[(f32, u8)], threshold: f32) -> f32 {
    let (_tp, fp, _fn, tn) = confusion(scored, threshold);
    if fp + tn == 0 {
        0.0
    } else {
        fp as f32 / (fp + tn) as f32
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();

    let dads_manifest = cli.dads.join(&cli.dads_manifest);
    println!(
        "loading DADS (train source) from {}",
        dads_manifest.display()
    );
    rigor::guard_coverage(&cli.dads)?;
    let dads = Dataset::load_csv(&cli.dads, &dads_manifest)?;
    if dads.is_empty() {
        return Err("DADS dataset is empty".into());
    }
    let (fit, calib) = dads.group_split(cli.train_frac, cli.seed);
    println!(
        "DADS: {} clips ({} pos) -> {} fit / {} calibration",
        dads.len(),
        dads.n_pos(),
        fit.len(),
        calib.len()
    );

    let das_manifest = cli.das.join(&cli.das_manifest);
    println!(
        "loading DroneAudioSet (held-out test) from {}",
        das_manifest.display()
    );
    let test = Dataset::load_csv(&cli.das, &das_manifest)?.samples;
    if test.is_empty() {
        return Err("DroneAudioSet subset is empty (run scripts/download_droneaudioset.py)".into());
    }
    let groups = recording_groups(&test);
    let n_recordings = groups.iter().copied().max().map_or(0, |m| m + 1);
    let mut test_configs: BTreeMap<String, usize> = BTreeMap::new();
    for s in &test {
        *test_configs
            .entry(config_of(&s.id).to_string())
            .or_default() += 1;
    }
    let n_test_pos = test.iter().filter(|s| s.label == 1).count();
    println!(
        "held-out test: {} windows ({} drone / {} no-drone) from {} recordings: {:?}",
        test.len(),
        n_test_pos,
        test.len() - n_test_pos,
        n_recordings,
        test_configs
    );

    println!("\n=== Held-out DroneAudioSet: DADS-trained detectors, both classes unseen ===");
    println!(
        "{:<22} {:>8} {:>15} {:>8} {:>8} | {:>7} {:>7} {:>7} | {:>6}",
        "approach",
        "ROC-AUC",
        "95% CI",
        "AUCdo",
        "AUCdws",
        "Rec@cal",
        "FPR@cal",
        "F1@cal",
        "calThr"
    );
    println!("{}", "-".repeat(104));

    // Drop DADS training clips (and their recording groups) whose audio is
    // identical to a test clip: DADS merges other public sets (ESC-50 among them).
    let (fit, n_dup, n_dropped) = drop_test_duplicates(fit, &[&test]);
    println!(
        "dedup: {n_dup} DADS fit clips identical to or from the same recording as test clips; dropped {n_dropped} \
         (their whole recording groups)"
    );
    let fit_dedup = (n_dup, n_dropped);
    let registry: Vec<(String, String)> = approaches::all()
        .iter()
        .map(|a| (a.name().to_string(), a.description().to_string()))
        .collect();

    let mut results: Vec<ApproachDas> = Vec::new();
    for (name, description) in &registry {
        let mut approach = approaches::all()
            .into_iter()
            .find(|a| a.name() == name)
            .unwrap_or_else(|| panic!("unknown approach {name}"));
        approach.fit(&fit);

        let (calib_scored, _) = score_samples(approach.as_ref(), &calib);
        let (cal_thr, dads_calib_f1) = best_f1(&calib_scored);

        let (scored, infer_secs) = score_samples(approach.as_ref(), &test);
        let m_fixed = evaluate(&scored, cli.threshold);
        let m_cal = evaluate(&scored, cal_thr);

        let mut by_config: BTreeMap<String, Vec<(f32, u8)>> = BTreeMap::new();
        let mut by_factor: BTreeMap<(String, String, u8), Vec<(f32, u8)>> = BTreeMap::new();
        for (s, &sl) in test.iter().zip(&scored) {
            by_config
                .entry(config_of(&s.id).to_string())
                .or_default()
                .push(sl);
            for (f, v) in factors(&s.id) {
                by_factor
                    .entry((f.to_string(), v, s.label))
                    .or_default()
                    .push(sl);
            }
        }
        let per_config: Vec<GroupRate> = by_config
            .into_iter()
            .map(|(c, sls)| {
                let label = sls[0].1;
                group_rate(c, label, &sls, cal_thr, cli.threshold)
            })
            .collect();
        let mut per_factor: BTreeMap<String, Vec<GroupRate>> = BTreeMap::new();
        for ((f, v, label), sls) in by_factor {
            per_factor.entry(f).or_default().push(group_rate(
                v,
                label,
                &sls,
                cal_thr,
                cli.threshold,
            ));
        }

        let boot = |thr: f32| {
            (cli.n_boot > 0).then(|| {
                rigor::bootstrap_cis_grouped(
                    &scored,
                    &groups,
                    "recording",
                    thr,
                    cli.n_boot,
                    cli.boot_seed,
                )
            })
        };
        let ci = boot(cli.threshold);
        let ci_calibrated = boot(cal_thr);

        let r = ApproachDas {
            approach: name.clone(),
            description: description.clone(),
            roc_auc: m_fixed.roc_auc,
            roc_auc_drone_only: sub_auc(&test, &scored, "drone-only"),
            roc_auc_drone_with_source: sub_auc(&test, &scored, "drone-with-source"),
            pr_auc: m_fixed.pr_auc,
            recall_fixed: m_fixed.recall,
            precision_fixed: m_fixed.precision,
            f1_fixed: m_fixed.f1,
            fpr_fixed: fpr(&scored, cli.threshold),
            dads_calibrated_threshold: cal_thr,
            dads_calib_f1,
            recall_calibrated: m_cal.recall,
            precision_calibrated: m_cal.precision,
            f1_calibrated: m_cal.f1,
            fpr_calibrated: fpr(&scored, cal_thr),
            f1_oracle_best: m_fixed.f1_best,
            brier: m_fixed.brier,
            ci,
            ci_calibrated,
            scores: ScoreLabel::with_groups(&scored, &groups),
            per_config,
            per_factor,
            mean_infer_ms: infer_secs * 1000.0 / scored.len().max(1) as f64,
        };
        let ci_str =
            r.ci.as_ref()
                .map(|c| format!("[{:.3},{:.3}]", c.roc_auc.lo, c.roc_auc.hi))
                .unwrap_or_default();
        println!(
            "{:<22} {:>8.3} {:>15} {:>8.3} {:>8.3} | {:>7.3} {:>7.3} {:>7.3} | {:>6.3}",
            r.approach,
            r.roc_auc,
            ci_str,
            r.roc_auc_drone_only,
            r.roc_auc_drone_with_source,
            r.recall_calibrated,
            r.fpr_calibrated,
            r.f1_calibrated,
            r.dads_calibrated_threshold,
        );
        results.push(r);
    }

    results.sort_by(|a, b| {
        let key = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
        key(b.roc_auc).partial_cmp(&key(a.roc_auc)).unwrap()
    });

    println!(
        "\nAUCdo = drone-only vs source-only; AUCdws = drone-with-source vs source-only.\n\
         CIs resample whole recordings. Near-field indoor recordings: a different domain,\n\
         not a field-range number."
    );

    let report = DasReport {
        description: "Held-out eval on DroneAudioSet. FIT every approach on the DADS fit split, \
                      calibrate its threshold on a DADS slice, then TEST on DroneAudioSet windows: \
                      drone-only + drone-with-source (positives) vs source-only (negatives). \
                      Neither class is part of the DADS merge.",
        framing: "Both classes are held out (DroneAudioSet is not in DADS), so ROC-AUC here is \
                  a clean cross-source number. Caveats: near-field indoor recordings made for \
                  drone-based search and rescue (mics tens of cm from the drone), a capped \
                  subset of evenly spaced shards, first mic channel only, and CIs that resample \
                  whole recordings because windows of one recording are correlated.",
        fixed_threshold: cli.threshold,
        train_frac: cli.train_frac,
        n_dads_fit: fit.len(),
        n_dads_calib: calib.len(),
        n_test: test.len(),
        n_test_pos,
        n_test_neg: test.len() - n_test_pos,
        n_test_recordings: n_recordings,
        test_configs,
        positives_held_out: true,
        negatives_held_out: true,
        fit_duplicates_of_test: fit_dedup.0,
        fit_dropped_for_overlap: fit_dedup.1,
        approaches: results,
        run_meta: RunMeta::new(
            "heldoutdas",
            cli.seed,
            vec![
                DatasetMeta::from_samples("DADS", "train", &cli.dads, &fit, rigor::subsets::DADS),
                DatasetMeta::from_samples(
                    "DADS",
                    "calibration",
                    &cli.dads,
                    &calib,
                    rigor::subsets::DADS,
                ),
                DatasetMeta::from_samples(
                    "DroneAudioSet",
                    "test",
                    &cli.das,
                    &test,
                    rigor::subsets::DAS,
                ),
            ],
        ),
    };
    if let Some(parent) = cli.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&cli.out, serde_json::to_string_pretty(&report)?)?;
    println!("\nresults written to {}", cli.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_factors_from_slugs() {
        let f = factors(
            "drone-only/drone1-only_mic-dist-25cm_throttle-high_mic3_8array-up-File1__w03.wav",
        );
        assert!(f.contains(&("drone", "drone1".to_string())));
        assert!(f.contains(&("mic_distance", "mic-dist-25cm".to_string())));
        assert!(f.contains(&("throttle", "throttle-high".to_string())));
        assert!(f.contains(&("mic", "mic3".to_string())));
        let g = factors("source-only/speaker-loudness-60db_room2_speaker-dist-6m_mic-dist-50cm_mic1_soundskrit-silence__w00.wav");
        assert!(g.contains(&("room", "room2".to_string())));
        assert!(g.contains(&("source_content", "silence".to_string())));
        assert_eq!(config_of("source-only/x__w00.wav"), "source-only");
    }
}
