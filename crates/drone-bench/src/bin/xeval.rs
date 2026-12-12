//! `xeval` - leakage-honest CROSS-DATASET + HARD-NEGATIVE evaluation.
//!
//! Our in-distribution DADS numbers (~F1 1.0) are almost certainly inflated by
//! recording-level leakage: clips cut from the same recording land in both the
//! train and test split, so a detector can "recognize the recording" instead of
//! "recognizing a drone". This binary measures the two things that leakage can't
//! fake:
//!
//! * **Experiment A - cross-dataset detection.** FIT every approach on the DADS
//!   *train* split, then TEST on a separate corpus: a local folder of drone
//!   recordings (`--positives`) as the positives and ESC-50 confusable classes
//!   (or a local folder of non-drone recordings, `--negatives`) as the
//!   negatives. Different microphones, rooms, drones, and noise - so a high
//!   score here is generalization, not memorized recordings. We report ROC-AUC,
//!   fixed-threshold F1, and calibrated (best-threshold) F1, and compare against
//!   the in-distribution DADS split so the drop is visible and honest.
//!
//! * **Experiment B - hard-negative confusion.** At one fixed operating
//!   threshold, for the top detectors, report the false-positive rate (fraction
//!   of clips called "drone") per negative class (ESC-50 class or `--negatives`
//!   sub-folder). This exposes *which* sounds fool
//!   *which* methods: harmonic/rotor confounders (helicopter, airplane, engine,
//!   chainsaw) vs. broadband ones (wind, crackling_fire) vs. unrelated controls.
//!
//! ## Input
//! No test recordings ship with the repo and `--positives` has no default: point
//! it at any folder of drone recordings that are NOT in DADS (WAVs, searched
//! recursively, cut into 1 s windows). Without it the bin prints a note and
//! exits cleanly without writing a result. The public held-out test is
//! `heldoutdas` (DroneAudioSet, both classes outside DADS); DADS train clips
//! whose audio is identical to a test clip are dropped with their recording
//! groups, whatever the test folders are.
//!
//! Reuses the harness contract verbatim: `drone_bench::{approaches, dataset,
//! metrics, util, Approach}`. The only new audio plumbing is a resampler, since
//! ESC-50 is 44.1 kHz and the pipeline is tuned for 16 kHz.
//!
//! ## Resampling choice (documented, per the task)
//! ESC-50 clips are 44.1 kHz; DADS is 16 kHz. To make ESC-50
//! comparable we resample to 16 kHz with an **anti-aliased rational resampler**:
//! a single-pass linear interpolation at the target rate, preceded by a simple
//! moving-average (box) low-pass whose width tracks the decimation ratio
//! (`floor(src/dst) = 2` taps for 44.1→16 k). The box filter knocks down energy
//! above the 8 kHz Nyquist enough to avoid gross aliasing into the harmonic band
//! the detectors care about (drone blade-pass + harmonics live well below 4 kHz),
//! while staying dependency-free and fully deterministic. We deliberately avoid a
//! sharp windowed-sinc FIR: it is more correct but heavier, and the drone cues
//! are low-frequency, so the cheaper filter does not change the conclusions. This
//! is a benchmark front-end, not a production decimator - the trade is noted on
//! purpose.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Parser;
use serde::Serialize;

use drone_bench::approaches;
use drone_bench::dataset::{
    drop_test_duplicates, load_wav_folder, read_mono_wav, recording_groups, Dataset, FolderClip,
    Sample,
};
use drone_bench::metrics::evaluate;
use drone_bench::rigor::{self, DatasetMeta, MetricCis, RunMeta};
use drone_bench::Approach;

/// Target sample rate the 16 kHz-tuned pipeline expects.
const TARGET_SR: u32 = 16_000;

/// Window length (samples) local recordings are cut into: 1 s, the DADS clip
/// granularity the detectors were tuned around.
const WINDOW: usize = TARGET_SR as usize;

/// ESC-50 classes we treat as hard NEGATIVES. The first group is acoustically
/// confusable with rotor/engine drone audio (harmonic / mechanical), the second
/// is broadband, and a few unrelated controls are added at random by the loader.
const HARD_NEG_CLASSES: &[&str] = &[
    "airplane",
    "helicopter",
    "engine",
    "chainsaw",
    "wind",
    "crackling_fire",
];

/// A few extra ESC-50 classes pulled in as "random others" negatives so the
/// negative set isn't only the maximally-confusable classes (keeps the FPR
/// table honest about easy classes too). Deterministic, not actually random.
const EXTRA_NEG_CLASSES: &[&str] = &["rain", "sea_waves", "clapping", "dog"];

#[derive(Parser)]
#[command(
    name = "xeval",
    version,
    about = "Cross-dataset + hard-negative (leakage-honest) drone-detection eval"
)]
struct Cli {
    /// DADS dataset root containing `labels.csv` (the TRAIN source).
    #[arg(long, default_value = "data/dads")]
    dads: PathBuf,
    /// DADS manifest filename inside `--dads`.
    #[arg(long, default_value = "labels.csv")]
    dads_manifest: String,
    /// Folder of local drone recordings NOT in DADS (TEST positives; WAVs,
    /// searched recursively, cut into 1 s windows). No default: without it the
    /// bin skips cleanly.
    #[arg(long, value_name = "DIR")]
    positives: Option<PathBuf>,
    /// Optional folder of local non-drone recordings (TEST negatives; WAVs,
    /// searched recursively, one sub-folder per class for the FPR table).
    /// Replaces the ESC-50 negatives when given.
    #[arg(long, value_name = "DIR")]
    negatives: Option<PathBuf>,
    /// ESC-50 root containing `audio/` and `meta/esc50.csv` (TEST negatives
    /// unless `--negatives` is given).
    #[arg(long, default_value = "workspace/esc50")]
    esc50: PathBuf,
    /// Fraction of each DADS class used for training (the rest is the
    /// in-distribution comparison split).
    #[arg(long, default_value_t = 0.5)]
    train_frac: f32,
    /// Fixed decision threshold for headline confusion + the per-class FPR table.
    #[arg(long, default_value_t = 0.5)]
    threshold: f32,
    /// Cap on positive windows loaded (deterministic stride subsample).
    /// 0 = use all.
    #[arg(long, default_value_t = 600)]
    max_pos: usize,
    /// Cap on ESC-50 clips PER negative class loaded (ESC-50 has 40/class).
    #[arg(long, default_value_t = 40)]
    per_class: usize,
    /// RNG seed (DADS split only; everything else is deterministic by id sort).
    #[arg(long, default_value_t = 1)]
    seed: u32,
    /// Output JSON path.
    #[arg(long, default_value = "benchmarks/results/xeval.json")]
    out: PathBuf,
    /// How many top approaches (by cross-dataset ROC-AUC) to include in the
    /// per-confounder FPR table.
    #[arg(long, default_value_t = 4)]
    top: usize,
    /// Bootstrap resamples for the 95% CIs (0 disables them).
    #[arg(long, default_value_t = rigor::DEFAULT_N_BOOT)]
    n_boot: usize,
    /// Bootstrap RNG seed (independent of `--seed`).
    #[arg(long, default_value_t = rigor::DEFAULT_BOOT_SEED)]
    boot_seed: u32,
}

// ----------------------------------------------------------------------------
// Resampling (see module docs for the rationale).
// ----------------------------------------------------------------------------

/// Resample `x` from `src_sr` to `dst_sr` with anti-aliased linear interpolation.
/// When downsampling, a moving-average box low-pass of width `floor(src/dst)` is
/// applied first to suppress energy above the new Nyquist. Deterministic.
fn resample(x: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || x.is_empty() {
        return x.to_vec();
    }
    // Anti-alias only when downsampling.
    let filtered: Vec<f32> = if src_sr > dst_sr {
        let width = (src_sr / dst_sr).max(1) as usize;
        if width <= 1 {
            x.to_vec()
        } else {
            box_lowpass(x, width)
        }
    } else {
        x.to_vec()
    };
    // Linear interpolation onto the target grid.
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((x.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let i0 = pos.floor() as usize;
        let frac = (pos - i0 as f64) as f32;
        let a = filtered[i0.min(filtered.len() - 1)];
        let b = filtered[(i0 + 1).min(filtered.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Centered moving-average low-pass of the given odd-ish width (clamped at ends).
fn box_lowpass(x: &[f32], width: usize) -> Vec<f32> {
    let w = width.max(1);
    let half = w / 2;
    let mut out = vec![0.0_f32; x.len()];
    for (i, o) in out.iter_mut().enumerate() {
        let lo = i.saturating_sub(half);
        let hi = (i + half).min(x.len() - 1);
        let mut acc = 0.0_f32;
        for &v in &x[lo..=hi] {
            acc += v;
        }
        *o = acc / (hi - lo + 1) as f32;
    }
    out
}

// ----------------------------------------------------------------------------
// Dataset loading for the cross-dataset test set.
// ----------------------------------------------------------------------------

/// Load a local WAV folder as 1 s windows at 16 kHz (see `load_wav_folder`).
fn load_local(
    root: &Path,
    label: u8,
    prefix: &str,
    max: usize,
) -> Result<Vec<FolderClip>, Box<dyn Error>> {
    load_wav_folder(root, label, prefix, WINDOW, TARGET_SR, max, |x, sr| {
        resample(x, sr, TARGET_SR)
    })
}

/// Load ESC-50 clips for the chosen negative classes (hard + extra), resampled
/// to 16 kHz. `per_class` caps clips per class (ESC-50 has 40). Deterministic by
/// filename sort.
fn load_esc50_negatives(root: &Path, per_class: usize) -> Result<Vec<FolderClip>, Box<dyn Error>> {
    let meta = root.join("meta").join("esc50.csv");
    let text =
        std::fs::read_to_string(&meta).map_err(|e| format!("reading {}: {e}", meta.display()))?;
    let wanted: Vec<&str> = HARD_NEG_CLASSES
        .iter()
        .chain(EXTRA_NEG_CLASSES)
        .copied()
        .collect();

    // Collect (category -> sorted filenames) for the wanted classes.
    let mut by_class: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 {
            continue; // header: filename,fold,target,category,esc10,src_file,take
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 4 {
            continue;
        }
        let filename = cols[0].trim();
        let category = cols[3].trim();
        if wanted.contains(&category) {
            by_class
                .entry(category.to_string())
                .or_default()
                .push(filename.to_string());
        }
    }

    let audio_dir = root.join("audio");
    let mut out = Vec::new();
    for (category, mut files) in by_class {
        files.sort();
        for f in files
            .into_iter()
            .take(if per_class > 0 { per_class } else { usize::MAX })
        {
            let p = audio_dir.join(&f);
            let (audio, sr) = read_mono_wav(&p)?;
            let audio = resample(&audio, sr, TARGET_SR);
            out.push(FolderClip {
                sample: Sample {
                    id: format!("esc50/{category}/{f}"),
                    samples: audio,
                    sample_rate: TARGET_SR,
                    label: 0,
                },
                category: category.clone(),
            });
        }
    }
    Ok(out)
}

// ----------------------------------------------------------------------------
// Serializable results.
// ----------------------------------------------------------------------------

#[derive(Serialize)]
struct ApproachXEval {
    approach: String,
    description: String,
    /// Cross-dataset (DADS-train → local positives + negatives) metrics.
    cross_roc_auc: f32,
    cross_f1: f32,
    cross_f1_best: f32,
    cross_threshold_best: f32,
    cross_precision: f32,
    cross_recall: f32,
    cross_accuracy: f32,
    cross_brier: f32,
    /// In-distribution DADS held-out split, same fitted model - the inflated
    /// baseline we are being honest about.
    indist_roc_auc: f32,
    indist_f1: f32,
    indist_f1_best: f32,
    /// Drops (in-distribution minus cross-dataset). Positive = generalization gap.
    roc_auc_drop: f32,
    f1_best_drop: f32,
    mean_infer_ms: f64,
    /// Bootstrap 95% CIs on the cross-dataset test (schema v2).
    #[serde(skip_serializing_if = "Option::is_none")]
    cross_ci: Option<MetricCis>,
    /// Bootstrap 95% CIs on the in-distribution DADS split (schema v2).
    #[serde(skip_serializing_if = "Option::is_none")]
    indist_ci: Option<MetricCis>,
}

#[derive(Serialize)]
struct ClassFpr {
    category: String,
    n: usize,
    false_positives: usize,
    fpr: f32,
}

#[derive(Serialize)]
struct DetectorFpr {
    approach: String,
    /// Per-class FPR at the fixed threshold, ordered by FPR descending.
    per_class: Vec<ClassFpr>,
    /// Overall FPR across all negatives at the fixed threshold.
    overall_fpr: f32,
}

#[derive(Serialize)]
struct XEvalReport {
    description: &'static str,
    target_sample_rate: u32,
    threshold: f32,
    train_frac: f32,
    n_dads_train: usize,
    n_dads_indist_test: usize,
    n_cross_pos: usize,
    n_cross_neg: usize,
    /// `"esc50"` or `"local"` (from `--negatives`).
    negatives_source: &'static str,
    /// Negative classes in the test set (ESC-50 classes or local sub-folders).
    neg_classes: Vec<String>,
    resampling: &'static str,
    experiment_a_cross_dataset: Vec<ApproachXEval>,
    experiment_b_confusion: Vec<DetectorFpr>,
    /// DADS train clips identical to a test clip, and clips dropped with
    /// their recording groups (schema v2).
    train_duplicates_of_test: usize,
    train_dropped_for_overlap: usize,
    /// Run provenance (schema v2).
    run_meta: RunMeta,
}

// ----------------------------------------------------------------------------

fn instantiate(name: &str) -> Box<dyn Approach> {
    approaches::all()
        .into_iter()
        .find(|a| a.name() == name)
        .unwrap_or_else(|| panic!("unknown approach {name}"))
}

/// Score a slice of samples, returning `(score, label)` pairs and total infer secs.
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

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    let Some(positives) = cli.positives.clone() else {
        println!(
            "xeval skipped: no --positives <dir> given. Point it at a local folder of drone \
             recordings that are not in DADS (optionally --negatives <dir> for local non-drone \
             recordings; ESC-50 otherwise). The public held-out test is heldoutdas."
        );
        return Ok(());
    };

    // --- TRAIN source: DADS, split into train + an in-distribution test half. ---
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
    let (train, indist_test) = dads.group_split(cli.train_frac, cli.seed);
    println!(
        "DADS: {} clips ({} pos) -> {} train / {} in-distribution test",
        dads.len(),
        dads.n_pos(),
        train.len(),
        indist_test.len()
    );

    // --- TEST corpus: local positives + ESC-50 (or local) negatives. ---
    println!("loading local drone positives from {}", positives.display());
    let pos: Vec<Sample> = load_local(&positives, 1, "pos", cli.max_pos)?
        .into_iter()
        .map(|c| c.sample)
        .collect();
    let (esc, negatives_source, neg_root) = match &cli.negatives {
        Some(dir) => {
            println!("loading local negatives from {}", dir.display());
            (load_local(dir, 0, "neg", 0)?, "local", dir.clone())
        }
        None => {
            println!("loading ESC-50 negatives from {}", cli.esc50.display());
            (
                load_esc50_negatives(&cli.esc50, cli.per_class)?,
                "esc50",
                cli.esc50.clone(),
            )
        }
    };
    if pos.is_empty() || esc.is_empty() {
        return Err(
            "cross-dataset test set is empty (check --positives / --negatives / --esc50)".into(),
        );
    }
    let neg_classes: Vec<String> = esc
        .iter()
        .map(|c| c.category.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    // Flat negative samples for scoring, plus a category lookup for Exp. B.
    let neg: Vec<Sample> = esc.iter().map(|c| c.sample.clone()).collect();
    let mut cross_test: Vec<Sample> = Vec::with_capacity(pos.len() + neg.len());
    cross_test.extend(pos.iter().cloned());
    cross_test.extend(neg.iter().cloned());
    println!(
        "cross-dataset test: {} positive windows + {} negatives ({negatives_source}, {} classes)",
        pos.len(),
        neg.len(),
        neg_classes.len()
    );

    // Drop DADS training clips (and their recording groups) whose audio is
    // identical to a test clip: DADS merges other public sets (ESC-50 among
    // them), and a local folder may overlap it too.
    let (train, n_dup, n_dropped) = drop_test_duplicates(train, &[&cross_test]);
    println!(
        "dedup: {n_dup} DADS train clips identical to or from the same recording as test clips; dropped {n_dropped} \
         (their whole recording groups)"
    );
    let train_dedup = (n_dup, n_dropped);
    let registry: Vec<(String, String)> = approaches::all()
        .iter()
        .map(|a| (a.name().to_string(), a.description().to_string()))
        .collect();

    // ---- Experiment A: cross-dataset, with in-distribution comparison. ----
    println!("\n=== Experiment A: cross-dataset detection (DADS-train -> local test set) ===");
    println!(
        "{:<20} {:>9} {:>7} {:>7} | {:>9} {:>7} | {:>8} {:>8}",
        "approach", "xROC-AUC", "xF1", "xF1*", "idROC", "idF1*", "dAUC", "dF1*"
    );
    println!("{}", "-".repeat(86));

    let cross_groups = recording_groups(&cross_test);
    let indist_groups = recording_groups(&indist_test);
    let mut exp_a: Vec<ApproachXEval> = Vec::new();
    // Keep cross-dataset scores per approach for Experiment B.
    let mut cross_scores_by_approach: BTreeMap<String, Vec<(f32, u8)>> = BTreeMap::new();

    for (name, description) in &registry {
        let mut approach = instantiate(name);
        approach.fit(&train);

        // Cross-dataset test.
        let (cross_scored, infer_secs) = score_samples(approach.as_ref(), &cross_test);
        let cross_m = evaluate(&cross_scored, cli.threshold);
        // In-distribution test (same fitted model).
        let (indist_scored, _) = score_samples(approach.as_ref(), &indist_test);
        let indist_m = evaluate(&indist_scored, cli.threshold);

        let mean_infer_ms = infer_secs * 1000.0 / cross_scored.len().max(1) as f64;

        cross_scores_by_approach.insert(name.clone(), cross_scored.clone());

        let roc_auc_drop = indist_m.roc_auc - cross_m.roc_auc;
        let f1_best_drop = indist_m.f1_best - cross_m.f1_best;

        println!(
            "{:<20} {:>9.3} {:>7.3} {:>7.3} | {:>9.3} {:>7.3} | {:>8.3} {:>8.3}",
            name,
            cross_m.roc_auc,
            cross_m.f1,
            cross_m.f1_best,
            indist_m.roc_auc,
            indist_m.f1_best,
            roc_auc_drop,
            f1_best_drop,
        );

        exp_a.push(ApproachXEval {
            approach: name.clone(),
            description: description.clone(),
            cross_roc_auc: cross_m.roc_auc,
            cross_f1: cross_m.f1,
            cross_f1_best: cross_m.f1_best,
            cross_threshold_best: cross_m.threshold_best,
            cross_precision: cross_m.precision,
            cross_recall: cross_m.recall,
            cross_accuracy: cross_m.accuracy,
            cross_brier: cross_m.brier,
            indist_roc_auc: indist_m.roc_auc,
            indist_f1: indist_m.f1,
            indist_f1_best: indist_m.f1_best,
            roc_auc_drop,
            f1_best_drop,
            mean_infer_ms,
            cross_ci: (cli.n_boot > 0).then(|| {
                rigor::bootstrap_cis_grouped(
                    &cross_scored,
                    &cross_groups,
                    "recording (source file / ESC-50 src_file)",
                    cli.threshold,
                    cli.n_boot,
                    cli.boot_seed,
                )
            }),
            indist_ci: (cli.n_boot > 0).then(|| {
                rigor::bootstrap_cis_grouped(
                    &indist_scored,
                    &indist_groups,
                    "recording-group",
                    cli.threshold,
                    cli.n_boot,
                    cli.boot_seed,
                )
            }),
        });
    }

    // ---- Experiment B: per-confounder FPR for the top detectors. ----
    // Rank by cross-dataset ROC-AUC (NaN sorts last).
    let mut ranked: Vec<&ApproachXEval> = exp_a.iter().collect();
    ranked.sort_by(|a, b| {
        let av = if a.cross_roc_auc.is_nan() {
            f32::NEG_INFINITY
        } else {
            a.cross_roc_auc
        };
        let bv = if b.cross_roc_auc.is_nan() {
            f32::NEG_INFINITY
        } else {
            b.cross_roc_auc
        };
        bv.partial_cmp(&av).unwrap()
    });
    let top_names: Vec<String> = ranked
        .iter()
        .take(cli.top.max(1))
        .map(|a| a.approach.clone())
        .collect();

    // Build a per-detector, per-clip score map indexed the same way `neg` is
    // ordered, by re-scoring just the negatives (cheap, deterministic). We reuse
    // the cross-dataset run instead: negatives are the LAST `neg.len()` entries
    // of `cross_test`, so the tail of each approach's cross scores aligns 1:1.
    println!(
        "\n=== Experiment B: hard-negative confusion (FPR per negative class @ threshold {}) ===",
        cli.threshold
    );

    let n_pos = pos.len();
    let mut exp_b: Vec<DetectorFpr> = Vec::new();

    for name in &top_names {
        let scored = &cross_scores_by_approach[name];
        // Negative scores are the tail (after the positives).
        let neg_scores = &scored[n_pos..];
        debug_assert_eq!(neg_scores.len(), esc.len());

        // Aggregate FP / N per category.
        let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new(); // (fp, n)
        for (clip, &(s, _y)) in esc.iter().zip(neg_scores.iter()) {
            let e = counts.entry(clip.category.clone()).or_insert((0, 0));
            e.1 += 1;
            if s >= cli.threshold {
                e.0 += 1;
            }
        }
        let mut per_class: Vec<ClassFpr> = counts
            .into_iter()
            .map(|(category, (fp, n))| ClassFpr {
                category,
                n,
                false_positives: fp,
                fpr: if n > 0 { fp as f32 / n as f32 } else { 0.0 },
            })
            .collect();
        per_class.sort_by(|a, b| b.fpr.partial_cmp(&a.fpr).unwrap());

        let total_fp: usize = per_class.iter().map(|c| c.false_positives).sum();
        let total_n: usize = per_class.iter().map(|c| c.n).sum();
        let overall_fpr = if total_n > 0 {
            total_fp as f32 / total_n as f32
        } else {
            0.0
        };

        // Print a compact row: detector then "class=fpr" for the worst few.
        print!("{name:<20} overall FPR {overall_fpr:>5.3} | worst: ");
        for c in per_class.iter().take(6) {
            print!("{}={:.2} ", c.category, c.fpr);
        }
        println!();

        exp_b.push(DetectorFpr {
            approach: name.clone(),
            per_class,
            overall_fpr,
        });
    }

    // ---- Write JSON. ----
    let report = XEvalReport {
        description: "Leakage-honest cross-dataset (A) + hard-negative confusion (B) eval. \
                      FIT on DADS train; TEST on a local folder of drone recordings (pos) + \
                      ESC-50 confusable classes or a local non-drone folder (neg). \
                      In-distribution DADS metrics included for the honest drop.",
        target_sample_rate: TARGET_SR,
        threshold: cli.threshold,
        train_frac: cli.train_frac,
        n_dads_train: train.len(),
        n_dads_indist_test: indist_test.len(),
        n_cross_pos: pos.len(),
        n_cross_neg: neg.len(),
        negatives_source,
        neg_classes,
        resampling: "44.1k->16k: box low-pass (width floor(src/dst)) + linear interpolation",
        experiment_a_cross_dataset: exp_a,
        experiment_b_confusion: exp_b,
        train_duplicates_of_test: train_dedup.0,
        train_dropped_for_overlap: train_dedup.1,
        run_meta: RunMeta::new(
            "xeval",
            cli.seed,
            vec![
                DatasetMeta::from_samples("DADS", "train", &cli.dads, &train, rigor::subsets::DADS),
                DatasetMeta::from_samples(
                    "DADS",
                    "test (in-distribution)",
                    &cli.dads,
                    &indist_test,
                    rigor::subsets::DADS,
                ),
                DatasetMeta::from_samples(
                    "local positives",
                    "test (positives)",
                    &positives,
                    &pos,
                    rigor::subsets::LOCAL_POSITIVES,
                ),
                if negatives_source == "local" {
                    DatasetMeta::from_samples(
                        "local negatives",
                        "test (negatives)",
                        &neg_root,
                        &neg,
                        rigor::subsets::LOCAL_NEGATIVES,
                    )
                } else {
                    DatasetMeta::from_samples(
                        "ESC-50",
                        "test (negatives)",
                        &neg_root,
                        &neg,
                        rigor::subsets::ESC50,
                    )
                },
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
