//! Statistical rigor and provenance shared by every benchmark binary.
//!
//! Two things a headline number needs before anyone should quote it:
//!
//! * **Uncertainty.** [`bootstrap_cis`] / [`bootstrap_cis_grouped`] give
//!   percentile bootstrap 95% confidence intervals for ROC-AUC, recall and F1.
//!   Resampling is stratified by class (the positive/negative counts stay fixed,
//!   which is the standard choice for AUC). The grouped variant resamples whole
//!   clusters (for example every window cut from one recording) instead of
//!   single clips, because windows of one recording are not independent and a
//!   clip-level bootstrap would make the interval look narrower than it is.
//! * **Provenance.** [`RunMeta`] records the git commit, UTC date, rustc
//!   version, seed, the exact command line, and which dataset (name, path,
//!   subset size) went into the run, so every result JSON says how it was made.
//!
//! Both are added to result JSON as new fields only (`ci`, `run_meta`, ...);
//! no existing field is renamed, so older consumers keep working.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::dataset::{manifest_exclusion, ManifestExclusion, Sample};

/// Default number of bootstrap resamples.
pub const DEFAULT_N_BOOT: usize = 1000;
/// Default bootstrap RNG seed (independent of the data split seed).
pub const DEFAULT_BOOT_SEED: u32 = 20_261_210;
/// Confidence level of the reported intervals.
pub const CI_LEVEL: f32 = 0.95;

/// Version of the additive result-JSON extensions documented in
/// `benchmarks/README.md`. Bump when new fields are added.
pub const SCHEMA_VERSION: u32 = 2;

/// A two-sided percentile confidence interval. `NaN` (serialized as `null`)
/// when the metric is undefined, e.g. ROC-AUC with only one class present.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Ci {
    pub lo: f32,
    pub hi: f32,
}

impl Ci {
    const NAN: Ci = Ci {
        lo: f32::NAN,
        hi: f32::NAN,
    };
}

/// Bootstrap confidence intervals for the headline metrics of one scored set.
#[derive(Debug, Clone, Serialize)]
pub struct MetricCis {
    /// Confidence level, 0.95.
    pub level: f32,
    /// Number of bootstrap resamples.
    pub n_boot: usize,
    /// Bootstrap RNG seed.
    pub seed: u32,
    /// Resampling unit: `"clip"` or a cluster name such as `"recording"`.
    pub unit: String,
    /// Number of resampling units (clips or clusters).
    pub n_units: usize,
    /// Decision threshold the recall / F1 intervals refer to.
    pub threshold: f32,
    pub roc_auc: Ci,
    pub recall: Ci,
    pub f1: Ci,
}

/// Clip-level stratified percentile bootstrap.
pub fn bootstrap_cis(scored: &[(f32, u8)], threshold: f32, n_boot: usize, seed: u32) -> MetricCis {
    let groups: Vec<usize> = (0..scored.len()).collect();
    bootstrap_cis_grouped(scored, &groups, "clip", threshold, n_boot, seed)
}

/// Cluster bootstrap: `groups[i]` is the cluster id of `scored[i]`. Clusters
/// are resampled with replacement within each class (a cluster's class is the
/// label of its first member; clusters are expected to be single-class).
pub fn bootstrap_cis_grouped(
    scored: &[(f32, u8)],
    groups: &[usize],
    unit: &str,
    threshold: f32,
    n_boot: usize,
    seed: u32,
) -> MetricCis {
    assert_eq!(scored.len(), groups.len(), "one group id per scored clip");
    // class -> list of clusters (each a list of indices into `scored`).
    let mut by_group: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &g) in groups.iter().enumerate() {
        by_group.entry(g).or_default().push(i);
    }
    let mut clusters: [Vec<Vec<usize>>; 2] = [Vec::new(), Vec::new()];
    for (_, members) in by_group {
        let class = (scored[members[0]].1 == 1) as usize;
        clusters[class].push(members);
    }
    let n_units = clusters[0].len() + clusters[1].len();

    let mut rng = Rng64::new(seed);
    let mut aucs = Vec::with_capacity(n_boot);
    let mut recalls = Vec::with_capacity(n_boot);
    let mut f1s = Vec::with_capacity(n_boot);
    let mut sample: Vec<(f32, u8)> = Vec::with_capacity(scored.len());
    for _ in 0..n_boot {
        sample.clear();
        for class_clusters in &clusters {
            let n = class_clusters.len();
            for _ in 0..n {
                let c = &class_clusters[rng.below(n)];
                sample.extend(c.iter().map(|&i| scored[i]));
            }
        }
        let auc = crate::metrics::roc_auc(&sample);
        if auc.is_finite() {
            aucs.push(auc);
        }
        let (tp, fp, fn_, _tn) = crate::metrics::confusion(&sample, threshold);
        if tp + fn_ > 0 {
            recalls.push(tp as f32 / (tp + fn_) as f32);
        }
        let denom = 2 * tp + fp + fn_;
        if denom > 0 {
            f1s.push(2.0 * tp as f32 / denom as f32);
        }
    }

    MetricCis {
        level: CI_LEVEL,
        n_boot,
        seed,
        unit: unit.to_string(),
        n_units,
        threshold,
        roc_auc: percentile_ci(&mut aucs),
        recall: percentile_ci(&mut recalls),
        f1: percentile_ci(&mut f1s),
    }
}

/// Percentile interval at [`CI_LEVEL`] over bootstrap replicates.
fn percentile_ci(v: &mut [f32]) -> Ci {
    if v.is_empty() {
        return Ci::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let alpha = (1.0 - CI_LEVEL) / 2.0;
    let at = |q: f32| {
        let pos = q * (v.len() - 1) as f32;
        let i = pos.floor() as usize;
        let frac = pos - i as f32;
        let j = (i + 1).min(v.len() - 1);
        v[i] + (v[j] - v[i]) * frac
    };
    Ci {
        lo: at(alpha),
        hi: at(1.0 - alpha),
    }
}

/// Deterministic xorshift64* PRNG for resampling (no rng crate dependency).
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u32) -> Self {
        // splitmix-style scramble so small seeds still give good streams.
        let mut z = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng64((z ^ (z >> 31)) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 11) % n as u64) as usize
    }
}

// ----------------------------------------------------------------------------
// Provenance.
// ----------------------------------------------------------------------------

/// Which data went into a run.
#[derive(Debug, Clone, Serialize)]
pub struct DatasetMeta {
    /// Short dataset name, e.g. `"DADS"`, `"ESC-50"`, `"DroneAudioSet"`.
    pub name: String,
    /// Role in the run: `"train"`, `"calibration"`, `"test"`, `"train+test"`.
    pub role: String,
    /// Root path the binary read it from (as passed on the command line).
    pub path: String,
    /// Subset size actually used, and its class balance.
    pub n_clips: usize,
    pub n_pos: usize,
    pub n_neg: usize,
    /// How the subset was drawn (download script, caps, windowing).
    pub subset: String,
    /// Contents of `<path>/sampling.json` when the download script wrote one
    /// (sampler, seed, per-class index range and histogram); `null` otherwise.
    pub sampling: Option<serde_json::Value>,
    /// Coverage check of `sampling` (span per class); `null` without a manifest.
    pub coverage: Option<CoverageCheck>,
    /// Rows of `<path>/labels.csv` before / after excluded rows are dropped,
    /// and how many were excluded as reference matches; `null` without one.
    pub exclusion: Option<ManifestExclusion>,
}

impl DatasetMeta {
    pub fn from_samples(
        name: &str,
        role: &str,
        path: &Path,
        samples: &[Sample],
        subset: &str,
    ) -> Self {
        let n_pos = samples.iter().filter(|s| s.label == 1).count();
        let sampling = read_sampling(path);
        let coverage = sampling
            .as_ref()
            .map(|s| check_coverage(s, MIN_SAMPLING_SPAN));
        let exclusion = manifest_exclusion(&path.join("labels.csv"));
        DatasetMeta {
            name: name.to_string(),
            role: role.to_string(),
            path: path.display().to_string(),
            n_clips: samples.len(),
            n_pos,
            n_neg: samples.len() - n_pos,
            subset: subset.to_string(),
            sampling,
            coverage,
            exclusion,
        }
    }
}

/// Parse `<root>/sampling.json` if present and valid JSON.
fn read_sampling(root: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(root.join("sampling.json")).ok()?;
    serde_json::from_str(&text).ok()
}

// ----------------------------------------------------------------------------
// Sampling-coverage guard (DADS source-block bias).
// ----------------------------------------------------------------------------

/// Minimum fraction of a class's stream rows the kept clips must span. Mirrors
/// `MIN_SPAN` in `scripts/download_dads.py`.
pub const MIN_SAMPLING_SPAN: f64 = 0.8;

/// Env var that turns a coverage warning into a hard error.
pub const STRICT_COVERAGE_ENV: &str = "DRONE_BENCH_STRICT_COVERAGE";

/// Coverage of one class in a `sampling.json`.
#[derive(Debug, Clone, Serialize)]
pub struct ClassCoverage {
    pub class: String,
    /// Fraction of the class's rows (stream order) spanned by the kept clips.
    pub span: f64,
    /// Non-empty histogram slices out of `bins`.
    pub occupied_bins: usize,
    pub bins: usize,
}

/// Result of checking a dataset's `sampling.json`; copied into `run_meta`.
#[derive(Debug, Clone, Serialize)]
pub struct CoverageCheck {
    pub ok: bool,
    pub min_span: f64,
    pub classes: Vec<ClassCoverage>,
}

/// Check the per-class coverage recorded in a `sampling.json`. A class fails if
/// its kept clips span less than `min_span` of the class, or fill less than
/// `min_span` of the histogram slices. A manifest with no classes fails.
pub fn check_coverage(sampling: &serde_json::Value, min_span: f64) -> CoverageCheck {
    let mut classes = Vec::new();
    let mut ok = true;
    if let Some(map) = sampling.get("classes").and_then(|c| c.as_object()) {
        for (name, c) in map {
            let span = c.get("span").and_then(|v| v.as_f64()).unwrap_or_else(|| {
                // Fall back to stream index ranges (classes are contiguous runs).
                let range = |k: &str| {
                    c.get(k)
                        .and_then(|r| r.as_array())
                        .and_then(|a| Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?)))
                };
                match (range("picked_index_range"), range("class_index_range")) {
                    (Some((plo, phi)), Some((clo, chi))) if chi >= clo => {
                        (phi - plo + 1.0) / (chi - clo + 1.0)
                    }
                    _ => 0.0,
                }
            });
            let hist: Vec<u64> = c
                .get("histogram")
                .and_then(|h| h.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
                .unwrap_or_default();
            let occupied = hist.iter().filter(|&&h| h > 0).count();
            let class_ok = span >= min_span
                && !hist.is_empty()
                && occupied as f64 >= min_span * hist.len() as f64;
            ok &= class_ok;
            classes.push(ClassCoverage {
                class: name.clone(),
                span,
                occupied_bins: occupied,
                bins: hist.len(),
            });
        }
    }
    CoverageCheck {
        ok: ok && !classes.is_empty(),
        min_span,
        classes,
    }
}

/// Runtime guard for a DADS-style dataset folder: reads `<root>/sampling.json`
/// and prints a loud warning when it is missing or a class covers a narrow
/// slice of the stream. With `DRONE_BENCH_STRICT_COVERAGE=1` those cases are an
/// error instead. Returns the check (or `None` without a manifest).
pub fn guard_coverage(root: &Path) -> Result<Option<CoverageCheck>, String> {
    let strict = std::env::var(STRICT_COVERAGE_ENV)
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let fail = |msg: String| -> Result<Option<CoverageCheck>, String> {
        eprintln!("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
        eprintln!("!! WARNING: {msg}");
        eprintln!("!! Results may reflect one source block of the stream, not drones.");
        eprintln!("!! Re-download with scripts/download_dads.py (default spread sampler).");
        eprintln!("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
        if strict {
            Err(format!("{msg} ({STRICT_COVERAGE_ENV} is set)"))
        } else {
            Ok(None)
        }
    };
    let Some(sampling) = read_sampling(root) else {
        return fail(format!(
            "{} has no sampling.json, so its stream coverage cannot be verified",
            root.display()
        ));
    };
    let check = check_coverage(&sampling, MIN_SAMPLING_SPAN);
    if !check.ok {
        let detail: Vec<String> = check
            .classes
            .iter()
            .map(|c| {
                format!(
                    "{} span {:.2}, {}/{} bins",
                    c.class, c.span, c.occupied_bins, c.bins
                )
            })
            .collect();
        fail(format!(
            "{} covers a narrow slice of the stream ({}; need span >= {MIN_SAMPLING_SPAN})",
            root.display(),
            detail.join("; ")
        ))?;
    }
    Ok(Some(check))
}

/// Standard subset descriptions for the datasets the bins read.
pub mod subsets {
    pub const DADS: &str = "geronimobasso/drone-audio-detection-samples (HF, MIT); balanced \
                            subset from scripts/download_dads.py (sampler, seed and index \
                            spread in `sampling`; absent = old first-N-per-class subset)";
    pub const ESC50: &str = "karolpiczak/ESC-50 (CC BY-NC); selected classes, capped per class";
    pub const LOCAL_POSITIVES: &str =
        "local folder of drone recordings (user supplied); 1 s windows, stride cap";
    pub const LOCAL_NEGATIVES: &str =
        "local folder of non-drone recordings (user supplied); 1 s windows";
    pub const LOCAL_MODELS: &str =
        "local drone recordings, one sub-folder per drone model (user supplied); 1 s windows";
    pub const DAS: &str = "ahlab-drone-project/DroneAudioSet (HF, MIT); evenly spaced parquet \
                           shards streamed by scripts/download_droneaudioset.py, first mic \
                           channel, 1 s windows";
    pub const SYNTH: &str = "deterministic synthetic set (Dataset::synth), plumbing only";

    /// Best-effort description for a `labels.csv` folder, keyed on its name.
    pub fn for_folder(name: &str) -> &'static str {
        let n = name.to_ascii_lowercase();
        if n.contains("dads") {
            DADS
        } else if n.contains("droneaudioset") {
            DAS
        } else {
            "labels.csv manifest (path,label)"
        }
    }
}

/// Run provenance attached to every result JSON as `run_meta`.
#[derive(Debug, Clone, Serialize)]
pub struct RunMeta {
    /// Version of the additive JSON extensions (see `benchmarks/README.md`).
    pub schema_version: u32,
    /// Binary that produced the file.
    pub bin: String,
    /// `drone-bench` crate version.
    pub crate_version: String,
    /// Git commit of the source tree (`DRONE_BENCH_GIT_COMMIT` env, else
    /// `git rev-parse HEAD`, else `"unknown"`).
    pub git_commit: String,
    /// Whether the tree had uncommitted changes (`null` if unknown).
    pub git_dirty: Option<bool>,
    /// UTC timestamp of the run, ISO 8601.
    pub date_utc: String,
    /// `rustc --version` of the compiler that built this binary.
    pub rustc_version: String,
    /// Seed of the data split / generation.
    pub seed: u32,
    /// Full command line, for exact reproduction.
    pub args: Vec<String>,
    /// Every dataset the run read.
    pub datasets: Vec<DatasetMeta>,
    /// DADS clips skipped because they match the local exclusion reference
    /// (`scripts/exclude_dads.py`); 0 when none are marked, `null` when the
    /// run read no DADS manifest.
    pub dads_excluded_reference_matches: Option<usize>,
    /// DADS clips skipped because they share a recording group with a match.
    pub dads_excluded_reference_group: Option<usize>,
    /// DADS manifest rows before and after excluded rows are dropped.
    pub dads_rows_before_exclusion: Option<usize>,
    pub dads_rows_after_exclusion: Option<usize>,
}

impl RunMeta {
    pub fn new(bin: &str, seed: u32, datasets: Vec<DatasetMeta>) -> Self {
        let (git_commit, git_dirty) = git_state();
        let dads = dads_exclusion(&datasets);
        RunMeta {
            schema_version: SCHEMA_VERSION,
            bin: bin.to_string(),
            crate_version: env!("CARGO_PKG_VERSION").to_string(),
            git_commit,
            git_dirty,
            date_utc: utc_now_iso8601(),
            rustc_version: env!("DRONE_BENCH_RUSTC_VERSION").to_string(),
            seed,
            args: std::env::args().collect(),
            datasets,
            dads_excluded_reference_matches: dads.map(|e| e.reference_matches),
            dads_excluded_reference_group: dads.map(|e| e.reference_group),
            dads_rows_before_exclusion: dads.map(|e| e.rows_before),
            dads_rows_after_exclusion: dads.map(|e| e.rows_after),
        }
    }
}

/// Exclusion counts of the first DADS dataset of a run (by name), if any.
pub fn dads_exclusion(datasets: &[DatasetMeta]) -> Option<ManifestExclusion> {
    datasets
        .iter()
        .filter(|d| d.name.to_ascii_lowercase().contains("dads"))
        .find_map(|d| d.exclusion)
}

/// Git commit + dirty flag. Env vars win, because inside a container a git
/// worktree's `.git` file points at a host path that does not resolve.
fn git_state() -> (String, Option<bool>) {
    let env_commit = std::env::var("DRONE_BENCH_GIT_COMMIT")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let env_dirty = std::env::var("DRONE_BENCH_GIT_DIRTY")
        .ok()
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"));
    if let Some(c) = env_commit {
        return (c.trim().to_string(), env_dirty);
    }
    let commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    match commit {
        Some(c) => {
            let dirty = env_dirty.or_else(|| {
                Command::new("git")
                    .args(["status", "--porcelain", "--untracked-files=no"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| !o.stdout.is_empty())
            });
            (c, dirty)
        }
        None => ("unknown".to_string(), env_dirty),
    }
}

/// Current UTC time as `YYYY-MM-DDTHH:MM:SSZ` (no chrono dependency).
pub fn utc_now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    iso8601_from_unix(secs)
}

fn iso8601_from_unix(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil-from-days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_date_known_points() {
        assert_eq!(iso8601_from_unix(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601_from_unix(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(iso8601_from_unix(1_798_761_599), "2026-12-31T23:59:59Z");
    }

    #[test]
    fn ci_brackets_point_estimate() {
        // Overlapping but separable scores: AUC well inside (0.5, 1).
        let mut scored = Vec::new();
        for i in 0..100 {
            scored.push((0.3 + 0.5 * (i as f32 / 100.0), 1));
            scored.push((0.1 + 0.5 * (i as f32 / 100.0), 0));
        }
        let auc = crate::metrics::roc_auc(&scored);
        let ci = bootstrap_cis(&scored, 0.5, 500, 1);
        assert!(
            ci.roc_auc.lo <= auc && auc <= ci.roc_auc.hi,
            "{ci:?} vs {auc}"
        );
        assert!(ci.roc_auc.hi - ci.roc_auc.lo > 0.0);
        assert!(ci.recall.lo <= ci.recall.hi && ci.f1.lo <= ci.f1.hi);
        assert_eq!(ci.n_units, 200);
    }

    #[test]
    fn grouped_bootstrap_is_wider_for_correlated_clusters() {
        // 10 clusters per class, 20 identical clips each: the effective sample
        // size is 20, not 400, so the cluster CI must be wider.
        let mut scored = Vec::new();
        let mut groups = Vec::new();
        for g in 0..10 {
            for _ in 0..20 {
                scored.push((0.4 + 0.04 * g as f32, 1));
                groups.push(g);
                scored.push((0.2 + 0.04 * g as f32, 0));
                groups.push(100 + g);
            }
        }
        let clip = bootstrap_cis(&scored, 0.5, 400, 3);
        let clus = bootstrap_cis_grouped(&scored, &groups, "recording", 0.5, 400, 3);
        assert_eq!(clus.n_units, 20);
        let w = |c: Ci| c.hi - c.lo;
        assert!(w(clus.roc_auc) > w(clip.roc_auc));
    }

    fn manifest(span: f64, hist: &[u64]) -> serde_json::Value {
        serde_json::json!({
            "sampler": "spread",
            "seed": 1,
            "classes": {
                "drone": {"span": span, "histogram": hist},
                "nondrone": {"span": 0.999, "histogram": vec![50u64; 20]}
            }
        })
    }

    #[test]
    fn coverage_accepts_spread_sample() {
        let c = check_coverage(&manifest(0.998, &[50; 20]), MIN_SAMPLING_SPAN);
        assert!(c.ok, "{c:?}");
        assert_eq!(c.classes.len(), 2);
    }

    #[test]
    fn coverage_rejects_source_block_sample() {
        // The old first-N-per-class drone subset: 1000 of 163,591 rows, all in
        // the first histogram slice.
        let mut hist = [0u64; 20];
        hist[0] = 1000;
        let c = check_coverage(&manifest(1000.0 / 163_591.0, &hist), MIN_SAMPLING_SPAN);
        assert!(!c.ok);
        let drone = c.classes.iter().find(|x| x.class == "drone").unwrap();
        assert_eq!(drone.occupied_bins, 1);
    }

    #[test]
    fn coverage_rejects_wide_span_with_empty_middle() {
        // Picks at both ends only: span looks fine, histogram exposes it.
        let mut hist = [0u64; 20];
        hist[0] = 500;
        hist[19] = 500;
        assert!(!check_coverage(&manifest(1.0, &hist), MIN_SAMPLING_SPAN).ok);
    }

    #[test]
    fn coverage_falls_back_to_index_ranges_and_rejects_empty() {
        let v = serde_json::json!({"classes": {"drone": {
            "picked_index_range": [16_729, 17_728],
            "class_index_range": [16_729, 180_319],
            "histogram": [1000]
        }}});
        let c = check_coverage(&v, MIN_SAMPLING_SPAN);
        assert!(!c.ok && c.classes[0].span < 0.01);
        assert!(!check_coverage(&serde_json::json!({}), MIN_SAMPLING_SPAN).ok);
    }

    #[test]
    fn single_class_gives_nan_auc_ci() {
        let scored = vec![(0.9, 1u8), (0.8, 1), (0.2, 1)];
        let ci = bootstrap_cis(&scored, 0.5, 50, 1);
        assert!(ci.roc_auc.lo.is_nan());
        assert!(ci.recall.lo.is_finite());
    }
}
