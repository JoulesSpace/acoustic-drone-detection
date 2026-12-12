//! `drone-cnn` - the published-SOTA upstream baseline (a mel-spectrogram CNN),
//! benchmarked against our heuristic detectors on held-out tests.
//!
//! ## Why this exists
//! Upstream drone-audio papers (published CNNs at ~93-98%) report only IN-DISTRIBUTION accuracy - train and test drawn from the
//! same drones. This binary runs a faithful upstream-style CNN on data it never
//! saw, so its held-out numbers can sit next to our detectors' in the same
//! result files.
//!
//! ## What it does
//! 1. Trains a small mel-spectrogram CNN on DADS (the upstream representative).
//! 2. IN-DISTRIBUTION sanity: evaluates on a held-out DADS split - it should
//!    reach the published ~0.9+ ROC-AUC/F1 ballpark, confirming it is faithful.
//! 3. With `--das <dir>`: the `heldoutdas` protocol (DroneAudioSet, held out on
//!    both classes): ROC-AUC, recall and false-alarm rate at 0.5 and at the
//!    DADS-calibrated threshold.
//! 4. With `--models-dir <dir>`: the `heldout-local` protocol on local drone
//!    recordings (one sub-folder per drone model) + ESC-50 negatives: recall per
//!    model, recall at 0.5 / calibrated, indicative ROC-AUC.
//! 5. Writes `benchmarks/results/cnn.json`.
//!
//! The verdict compares the CNN only with itself (in-distribution vs held out);
//! the side-by-side with our detectors is drawn from the result JSON files.

mod data;
mod mel;
mod model;
mod train;

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use serde::Serialize;

use candle_core::Device;
use drone_bench::dataset::{Dataset, Sample};
use drone_bench::metrics::{best_f1, evaluate};
use drone_bench::rigor::{self, DatasetMeta, RunMeta};

use data::{load_esc50_negatives, load_model_dirs, neg_classes, TARGET_SR};
use mel::{MelBank, MelImage, Standardizer};
use model::DroneCnn;
use train::{predict, train, TrainCfg};

#[derive(Parser)]
#[command(
    name = "drone-cnn",
    version,
    about = "Mel-spectrogram CNN (upstream-SOTA baseline) on in-distribution and held-out tests"
)]
struct Cli {
    /// DADS dataset root containing `labels.csv` (the TRAIN source).
    #[arg(long, default_value = "data/dads")]
    dads: PathBuf,
    /// DADS manifest filename inside `--dads`.
    #[arg(long, default_value = "labels.csv")]
    dads_manifest: String,
    /// DroneAudioSet folder with `labels.csv` (from
    /// `scripts/download_droneaudioset.py`): runs the `heldoutdas` protocol.
    #[arg(long, value_name = "DIR")]
    das: Option<PathBuf>,
    /// Optional local drone recordings NOT in DADS, one sub-folder per drone
    /// model (`<dir>/<model>/*.wav`): runs the `heldout-local` protocol.
    #[arg(long, value_name = "DIR")]
    models_dir: Option<PathBuf>,
    /// ESC-50 root (negatives for `--models-dir`; NOT held out - in DADS).
    #[arg(long, default_value = "workspace/esc50")]
    esc50: PathBuf,
    /// Fraction of DADS used for the train+val pool; the rest is in-dist test.
    #[arg(long, default_value_t = 0.7)]
    train_frac: f32,
    /// Fraction of the train pool held out as the validation/calibration slice.
    #[arg(long, default_value_t = 0.2)]
    val_frac: f32,
    /// Fixed decision threshold for the un-calibrated recall column.
    #[arg(long, default_value_t = 0.5)]
    threshold: f32,
    /// Cap on ESC-50 clips PER negative class loaded.
    #[arg(long, default_value_t = 40)]
    per_class: usize,
    /// Master RNG seed (model init + batch shuffles + DADS split).
    #[arg(long, default_value_t = 1)]
    seed: u32,
    /// Training epochs (early stopping usually halts sooner).
    #[arg(long, default_value_t = 60)]
    epochs: usize,
    /// Print per-epoch training progress.
    #[arg(long, default_value_t = false)]
    verbose: bool,
    /// Output JSON path.
    #[arg(long, default_value = "benchmarks/results/cnn.json")]
    out: PathBuf,
}

// ---------------------------------------------------------------------------
// Serializable report.
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct InDistMetrics {
    n_test: usize,
    n_pos: usize,
    n_neg: usize,
    roc_auc: f32,
    pr_auc: f32,
    f1_fixed: f32,
    f1_best: f32,
    threshold_best: f32,
    accuracy_fixed: f32,
    precision_fixed: f32,
    recall_fixed: f32,
    brier: f32,
}

#[derive(Serialize)]
struct ModelRecall {
    model: String,
    n: usize,
    recall_fixed: f32,
    recall_calibrated: f32,
}

/// `heldout-local` protocol: local drone models (held out) + ESC-50 (in DADS).
#[derive(Serialize)]
struct LocalMetrics {
    n_pos_clips: usize,
    n_pos_models: usize,
    n_neg_clips: usize,
    /// HEADLINE: recall (TPR) on the local unseen drone models.
    recall_unseen_fixed: f32,
    recall_unseen_calibrated: f32,
    /// DADS best-F1 threshold used for the calibrated column.
    dads_calibrated_threshold: f32,
    dads_calib_f1: f32,
    /// INDICATIVE (negatives in DADS): full-ROC metrics on the mixed test set.
    roc_auc: f32,
    f1_fixed: f32,
    f1_best: f32,
    threshold_best: f32,
    precision_fixed: f32,
    accuracy_fixed: f32,
    brier: f32,
    per_model: Vec<ModelRecall>,
}

/// `heldoutdas` protocol: DroneAudioSet, held out on both classes.
#[derive(Serialize)]
struct DasMetrics {
    n_test: usize,
    n_test_pos: usize,
    n_test_neg: usize,
    roc_auc: f32,
    pr_auc: f32,
    recall_fixed: f32,
    fpr_fixed: f32,
    f1_fixed: f32,
    dads_calibrated_threshold: f32,
    recall_calibrated: f32,
    fpr_calibrated: f32,
    f1_calibrated: f32,
    brier: f32,
}

#[derive(Serialize)]
struct TrainSummary {
    epochs_run: usize,
    best_epoch: usize,
    best_val_loss: f32,
    final_train_loss: f32,
    n_train: usize,
    n_val: usize,
    /// Device the CNN trained on (`cpu`, or `cuda:0` with the `cuda` feature).
    device: String,
    /// Wall time of the training loop alone (s), for the CPU vs GPU comparison.
    train_secs: f64,
}

#[derive(Serialize)]
struct CnnReport {
    description: &'static str,
    framing: &'static str,
    model: &'static str,
    backend: &'static str,
    n_mels: usize,
    n_frames: usize,
    target_sample_rate: u32,
    seed: u32,
    resampling: &'static str,
    neg_confusable_classes: Vec<String>,
    neg_control_classes: Vec<String>,
    training: TrainSummary,
    in_distribution: InDistMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    heldoutdas: Option<DasMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    heldout_local: Option<LocalMetrics>,
    verdict: String,
    /// Provenance, including the DADS exclusion counts (see drone-bench `rigor`).
    run_meta: RunMeta,
}

// ---------------------------------------------------------------------------

/// Build standardized mel images for a set of samples (resampled to 16 kHz if
/// needed). Returns `(images, labels f32)`.
fn featurize(bank: &MelBank, samples: &[Sample]) -> (Vec<MelImage>, Vec<f32>) {
    let mut imgs = Vec::with_capacity(samples.len());
    let mut labels = Vec::with_capacity(samples.len());
    for s in samples {
        let audio = if s.sample_rate == TARGET_SR {
            s.samples.clone()
        } else {
            data::resample(&s.samples, s.sample_rate, TARGET_SR)
        };
        imgs.push(bank.log_mel_image(&audio));
        labels.push(s.label as f32);
    }
    (imgs, labels)
}

/// Recall (TPR) over positives only, at a given threshold.
fn recall_at(scores: &[f32], labels: &[f32], threshold: f32) -> f32 {
    let mut tp = 0usize;
    let mut pos = 0usize;
    for (&s, &y) in scores.iter().zip(labels) {
        if y > 0.5 {
            pos += 1;
            if s >= threshold {
                tp += 1;
            }
        }
    }
    if pos == 0 {
        0.0
    } else {
        tp as f32 / pos as f32
    }
}

/// Fraction of negatives scored at or above `threshold`.
fn fpr_at(scored: &[(f32, u8)], threshold: f32) -> f32 {
    let neg: Vec<f32> = scored.iter().filter(|p| p.1 == 0).map(|p| p.0).collect();
    if neg.is_empty() {
        return 0.0;
    }
    neg.iter().filter(|&&s| s >= threshold).count() as f32 / neg.len() as f32
}

/// Featurize, standardize and score a sample set with the trained CNN.
fn score_set(
    cnn: &DroneCnn,
    bank: &MelBank,
    std: &Standardizer,
    samples: &[Sample],
) -> Result<Vec<f32>, Box<dyn Error>> {
    let (mut imgs, _) = featurize(bank, samples);
    for im in imgs.iter_mut() {
        std.apply(im);
    }
    Ok(predict(cnn, &imgs)?)
}

/// CPU by default; with the `cuda` feature, the first CUDA device if it opens.
fn pick_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        match Device::new_cuda(0) {
            Ok(d) => return d,
            Err(e) => eprintln!("cuda feature on but no CUDA device ({e}); using CPU"),
        }
    }
    Device::Cpu
}

fn device_name(device: &Device) -> String {
    match device {
        Device::Cpu => "cpu".to_string(),
        Device::Cuda(_) => "cuda:0".to_string(),
        Device::Metal(_) => "metal".to_string(),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    let device = pick_device();
    let t_start = Instant::now();

    // --- DADS: train+val pool (train_frac) and in-distribution test (rest). ---
    let dads_manifest = cli.dads.join(&cli.dads_manifest);
    println!(
        "loading DADS (train source) from {}",
        dads_manifest.display()
    );
    let dads = Dataset::load_csv(&cli.dads, &dads_manifest)?;
    if dads.is_empty() {
        return Err("DADS dataset is empty".into());
    }
    let dads_meta = DatasetMeta::from_samples(
        "DADS",
        "train+test",
        &cli.dads,
        &dads.samples,
        rigor::subsets::DADS,
    );
    let (pool, dads_test) = dads.group_split(cli.train_frac, cli.seed);
    // Split the pool again into train / val (the val slice doubles as the
    // threshold-calibration slice - calibration only, never the in-dist test).
    let pool_ds = Dataset { samples: pool };
    let (train_samples, val_samples) =
        pool_ds.group_split(1.0 - cli.val_frac, cli.seed.wrapping_add(7));
    println!(
        "DADS: {} clips ({} pos) -> {} train / {} val(calib) / {} in-dist test",
        dads.len(),
        dads.n_pos(),
        train_samples.len(),
        val_samples.len(),
        dads_test.len()
    );

    // --- Mel front-end: fit the filterbank, featurize, standardize on TRAIN. ---
    let bank = MelBank::new(TARGET_SR);
    let (mut train_imgs, train_labels) = featurize(&bank, &train_samples);
    let (mut val_imgs, val_labels) = featurize(&bank, &val_samples);
    let (mut test_imgs, test_labels) = featurize(&bank, &dads_test);

    let std = Standardizer::fit(&train_imgs);
    for im in train_imgs.iter_mut() {
        std.apply(im);
    }
    for im in val_imgs.iter_mut() {
        std.apply(im);
    }
    for im in test_imgs.iter_mut() {
        std.apply(im);
    }

    // --- Build + train the CNN (deterministic init from the seed). ---
    println!(
        "\nbuilding mel-spectrogram CNN (candle-core/candle-nn, {}, seed {})",
        device_name(&device),
        cli.seed
    );
    let cnn = DroneCnn::new(cli.seed as u64, &device)?;
    let cfg = TrainCfg {
        epochs: cli.epochs,
        seed: cli.seed as u64,
        ..Default::default()
    };
    println!("training (BCE + AdamW, early stop on val) ...");
    let t_train = Instant::now();
    let tr = train(
        &cnn,
        &train_imgs,
        &train_labels,
        &val_imgs,
        &val_labels,
        &cfg,
        cli.verbose,
    )?;
    let train_secs = t_train.elapsed().as_secs_f64();
    println!(
        "  done: {} epochs run, best @ {} (val_loss {:.4}), final train_loss {:.4}, {:.1}s",
        tr.epochs_run, tr.best_epoch, tr.best_val_loss, tr.final_train_loss, train_secs
    );

    // --- DADS threshold calibration: best-F1 on the val slice (no test peek). ---
    let val_scores = predict(&cnn, &val_imgs)?;
    let val_scored: Vec<(f32, u8)> = val_scores
        .iter()
        .zip(val_labels.iter())
        .map(|(&s, &y)| (s, (y > 0.5) as u8))
        .collect();
    let (dads_thr, dads_calib_f1) = best_f1(&val_scored);

    // ============================= IN-DISTRIBUTION ==========================
    let test_scores = predict(&cnn, &test_imgs)?;
    let test_scored: Vec<(f32, u8)> = test_scores
        .iter()
        .zip(test_labels.iter())
        .map(|(&s, &y)| (s, (y > 0.5) as u8))
        .collect();
    let m = evaluate(&test_scored, cli.threshold);
    let n_pos = test_labels.iter().filter(|&&y| y > 0.5).count();
    let in_dist = InDistMetrics {
        n_test: test_scored.len(),
        n_pos,
        n_neg: test_scored.len() - n_pos,
        roc_auc: m.roc_auc,
        pr_auc: m.pr_auc,
        f1_fixed: m.f1,
        f1_best: m.f1_best,
        threshold_best: m.threshold_best,
        accuracy_fixed: m.accuracy,
        precision_fixed: m.precision,
        recall_fixed: m.recall,
        brier: m.brier,
    };

    // ====================== HELD-OUT: DroneAudioSet =========================
    let heldoutdas = match &cli.das {
        None => None,
        Some(dir) => {
            println!(
                "\nloading DroneAudioSet (held out, both classes) from {}",
                dir.display()
            );
            let das = Dataset::load_csv(dir, &dir.join("labels.csv"))?;
            if das.is_empty() {
                return Err("DroneAudioSet manifest is empty".into());
            }
            let scores = score_set(&cnn, &bank, &std, &das.samples)?;
            let scored: Vec<(f32, u8)> = scores
                .iter()
                .zip(das.samples.iter())
                .map(|(&sc, s)| (sc, s.label))
                .collect();
            let mf = evaluate(&scored, cli.threshold);
            let mc = evaluate(&scored, dads_thr);
            Some(DasMetrics {
                n_test: scored.len(),
                n_test_pos: das.n_pos(),
                n_test_neg: scored.len() - das.n_pos(),
                roc_auc: mf.roc_auc,
                pr_auc: mf.pr_auc,
                recall_fixed: mf.recall,
                fpr_fixed: fpr_at(&scored, cli.threshold),
                f1_fixed: mf.f1,
                dads_calibrated_threshold: dads_thr,
                recall_calibrated: mc.recall,
                fpr_calibrated: fpr_at(&scored, dads_thr),
                f1_calibrated: mc.f1,
                brier: mf.brier,
            })
        }
    };

    // ====================== HELD-OUT: local drone models =====================
    let heldout_local = match &cli.models_dir {
        None => None,
        Some(dir) => {
            println!("\nloading local drone models from {}", dir.display());
            let drones = load_model_dirs(dir)?;
            println!("loading ESC-50 negatives from {}", cli.esc50.display());
            let neg = load_esc50_negatives(&cli.esc50, cli.per_class)?;
            if drones.is_empty() || neg.is_empty() {
                return Err("local test set is empty (check --models-dir / --esc50)".into());
            }
            let model_set: std::collections::BTreeSet<String> =
                drones.iter().map(|c| c.model.clone()).collect();
            let pos_samples: Vec<Sample> = drones.iter().map(|c| c.sample.clone()).collect();
            let pos_scores = score_set(&cnn, &bank, &std, &pos_samples)?;
            let neg_scores = score_set(&cnn, &bank, &std, &neg)?;

            let mut mixed: Vec<(f32, u8)> = Vec::with_capacity(pos_scores.len() + neg_scores.len());
            mixed.extend(pos_scores.iter().map(|&s| (s, 1u8)));
            mixed.extend(neg_scores.iter().map(|&s| (s, 0u8)));
            let um = evaluate(&mixed, cli.threshold);

            let pos_labels = vec![1.0f32; pos_scores.len()];
            let mut by_model: std::collections::BTreeMap<String, Vec<f32>> =
                std::collections::BTreeMap::new();
            for (clip, &s) in drones.iter().zip(pos_scores.iter()) {
                by_model.entry(clip.model.clone()).or_default().push(s);
            }
            let mut per_model: Vec<ModelRecall> = by_model
                .into_iter()
                .map(|(model, scores)| {
                    let labels = vec![1.0f32; scores.len()];
                    ModelRecall {
                        n: scores.len(),
                        recall_fixed: recall_at(&scores, &labels, cli.threshold),
                        recall_calibrated: recall_at(&scores, &labels, dads_thr),
                        model,
                    }
                })
                .collect();
            per_model.sort_by(|a, b| {
                a.recall_calibrated
                    .partial_cmp(&b.recall_calibrated)
                    .unwrap()
                    .then(a.model.cmp(&b.model))
            });
            Some(LocalMetrics {
                n_pos_clips: pos_scores.len(),
                n_pos_models: model_set.len(),
                n_neg_clips: neg_scores.len(),
                recall_unseen_fixed: recall_at(&pos_scores, &pos_labels, cli.threshold),
                recall_unseen_calibrated: recall_at(&pos_scores, &pos_labels, dads_thr),
                dads_calibrated_threshold: dads_thr,
                dads_calib_f1,
                roc_auc: um.roc_auc,
                f1_fixed: um.f1,
                f1_best: um.f1_best,
                threshold_best: um.threshold_best,
                precision_fixed: um.precision,
                accuracy_fixed: um.accuracy,
                brier: um.brier,
                per_model,
            })
        }
    };

    // ============================== VERDICT =================================
    // The CNN against itself: does its ROC-AUC hold up off its training data?
    let held_auc = heldoutdas
        .as_ref()
        .map(|d| d.roc_auc)
        .or(heldout_local.as_ref().map(|l| l.roc_auc));
    let verdict = match held_auc {
        None => "no held-out test run (pass --das and/or --models-dir)".to_string(),
        Some(h) if h < in_dist.roc_auc - 0.10 => format!(
            "DROPS OUT-OF-DOMAIN: in-distribution ROC-AUC {:.3}, held-out ROC-AUC {:.3}.",
            in_dist.roc_auc, h
        ),
        Some(h) => format!(
            "HOLDS UP: in-distribution ROC-AUC {:.3}, held-out ROC-AUC {:.3} (within 0.10).",
            in_dist.roc_auc, h
        ),
    };

    // ============================== PRINT ===================================
    println!("\n=== IN-DISTRIBUTION (DADS held-out split) - faithfulness sanity ===");
    println!(
        "  ROC-AUC {:.3}  PR-AUC {:.3}  F1@0.5 {:.3}  F1* {:.3}  acc {:.3}  (n={}, {}+/{}-)",
        in_dist.roc_auc,
        in_dist.pr_auc,
        in_dist.f1_fixed,
        in_dist.f1_best,
        in_dist.accuracy_fixed,
        in_dist.n_test,
        in_dist.n_pos,
        in_dist.n_neg
    );
    let in_dist_ok = in_dist.roc_auc >= 0.9 || in_dist.f1_best >= 0.9;
    println!(
        "  {} published ballpark (~0.9+ ROC-AUC/F1): faithful baseline {}",
        if in_dist_ok { "REACHES" } else { "BELOW" },
        if in_dist_ok {
            "confirmed"
        } else {
            "(see caveats)"
        }
    );
    if let Some(d) = &heldoutdas {
        println!("\n=== HELD-OUT DroneAudioSet (heldoutdas protocol) ===");
        println!(
            "  ROC-AUC {:.3}  recall@0.5 {:.3} at FPR {:.3}  recall@cal {:.3} at FPR {:.3}  (n={}, {}+/{}-)",
            d.roc_auc,
            d.recall_fixed,
            d.fpr_fixed,
            d.recall_calibrated,
            d.fpr_calibrated,
            d.n_test,
            d.n_test_pos,
            d.n_test_neg
        );
    }
    if let Some(l) = &heldout_local {
        println!("\n=== LOCAL UNSEEN DRONE MODELS (heldout-local protocol) ===");
        println!(
            "  recall@0.5 {:.3}  recall@cal {:.3} (DADS thr {:.3})  ROC-AUC {:.3} (indicative)  F1* {:.3}",
            l.recall_unseen_fixed,
            l.recall_unseen_calibrated,
            l.dads_calibrated_threshold,
            l.roc_auc,
            l.f1_best
        );
        println!(
            "  ({} positive clips / {} drone models + {} ESC-50 negatives)",
            l.n_pos_clips, l.n_pos_models, l.n_neg_clips
        );
    }
    println!("\n=== VERDICT ===\n  {verdict}");
    println!(
        "\nCAVEAT: DroneAudioSet is near-field and indoors, so it does not replace a test on\n\
         many different drone models. In the local test, ESC-50 negatives are inside DADS, so\n\
         its ROC-AUC / F1 are indicative. The CNN is a faithful small upstream model, not a\n\
         max-capacity production net."
    );

    // ============================== JSON ====================================
    let (neg_conf, neg_ctrl) = neg_classes();
    let report = CnnReport {
        description: "Mel-spectrogram CNN (upstream-literature style) trained on DADS, evaluated \
                      in-distribution (DADS held-out split) and, when given, on the heldoutdas \
                      protocol (DroneAudioSet) and the heldout-local protocol (local drone \
                      models + ESC-50 negatives), the same corpora the drone-bench bins use.",
        framing: "Upstream papers report only IN-DISTRIBUTION accuracy. heldoutdas is held out \
                  on both classes but near-field and indoors; heldout-local positives are held \
                  out if the recordings are not in DADS, its ESC-50 negatives are in DADS.",
        model: "1->conv8(3x3,relu,pool2)->conv16(3x3,relu,pool2)->flatten->dense32(relu)->dense1->sigmoid",
        backend: "candle-core + candle-nn (pure Rust; CPU, or CUDA with the cuda feature); deterministic seed-driven weight init \
                  (candle's CPU RNG is not seedable, so all init comes from our own xorshift)",
        n_mels: mel::N_MELS,
        n_frames: mel::N_FRAMES,
        target_sample_rate: TARGET_SR,
        seed: cli.seed,
        resampling: "to 16k: box low-pass (width floor(src/dst)) + linear interpolation \
                     (identical to heldout-local/xeval)",
        neg_confusable_classes: neg_conf,
        neg_control_classes: neg_ctrl,
        training: TrainSummary {
            epochs_run: tr.epochs_run,
            best_epoch: tr.best_epoch,
            best_val_loss: tr.best_val_loss,
            final_train_loss: tr.final_train_loss,
            n_train: train_imgs.len(),
            n_val: val_imgs.len(),
            device: device_name(&device),
            train_secs,
        },
        in_distribution: in_dist,
        heldoutdas,
        heldout_local,
        verdict,
        run_meta: RunMeta::new("drone-cnn", cli.seed, vec![dads_meta]),
    };
    if let Some(parent) = cli.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&cli.out, serde_json::to_string_pretty(&report)?)?;
    println!("\nresults written to {}", cli.out.display());
    println!("total wall time: {:.1}s", t_start.elapsed().as_secs_f64());

    Ok(())
}
