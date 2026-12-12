//! Corpus loading for the optional local unseen-drone test: positives from a
//! local folder with one sub-folder per drone model, ESC-50 negatives.
//!
//! The loading mirrors `drone_bench`'s `heldout-local` binary (same
//! anti-aliased resampler to 16 kHz, same ~1 s windowing, same ESC-50 negative
//! classes) so the CNN is evaluated on exactly the corpus the heuristic
//! detectors see when both are pointed at the same folder.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};

use drone_bench::dataset::{read_mono_wav, Sample};

/// Target sample rate the 16 kHz-tuned pipeline expects.
pub const TARGET_SR: u32 = 16_000;

/// Window length (seconds) each unseen-drone clip is cut into (~1 s, matching
/// DADS clip granularity).
const WINDOW_SECS: f32 = 1.0;

/// ESC-50 negative classes (same split `heldout-local` uses). The confusable group is
/// acoustically rotor/engine-like; the control group is a few easy negatives.
/// These ARE inside DADS, so the ROC/F1 they produce is indicative, not clean.
const NEG_CONFUSABLE_CLASSES: &[&str] = &["airplane", "helicopter", "engine", "chainsaw", "wind"];
const NEG_CONTROL_CLASSES: &[&str] = &["rain", "sea_waves", "clapping"];

/// One unseen-drone positive clip plus the drone model it came from.
pub struct DroneClip {
    pub sample: Sample,
    pub model: String,
}

// ---------------------------------------------------------------------------
// Resampling - identical scheme to heldout-local/xeval. Down to 16k: box low-pass
// of width floor(src/dst) then linear interpolation onto the target grid.
// Deterministic and dependency-free.
// ---------------------------------------------------------------------------

/// Resample `x` from `src_sr` to `dst_sr` with anti-aliased linear interpolation.
pub fn resample(x: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || x.is_empty() {
        return x.to_vec();
    }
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

/// Centered moving-average low-pass of the given width (clamped at the ends).
fn box_lowpass(x: &[f32], width: usize) -> Vec<f32> {
    let w = width.max(1);
    let half = w / 2;
    let mut out = vec![0.0f32; x.len()];
    for (i, o) in out.iter_mut().enumerate() {
        let lo = i.saturating_sub(half);
        let hi = (i + half).min(x.len() - 1);
        let mut acc = 0.0f32;
        for &v in &x[lo..=hi] {
            acc += v;
        }
        *o = acc / (hi - lo + 1) as f32;
    }
    out
}

// ---------------------------------------------------------------------------
// Unseen-drone positives (local folder, one sub-folder per drone model).
// ---------------------------------------------------------------------------

/// Sorted entries of `dir` that pass `keep`.
fn sorted_entries(
    dir: &Path,
    keep: impl Fn(&Path) -> bool,
) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("reading {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| keep(p))
        .collect();
    v.sort();
    Ok(v)
}

/// Load local drone recordings from `<root>/<model>/*.wav`: decode to mono,
/// resample to 16 kHz, cut into non-overlapping ~`WINDOW_SECS` windows
/// (label 1). Deterministic by model and file name sort.
pub fn load_model_dirs(root: &Path) -> Result<Vec<DroneClip>, Box<dyn Error>> {
    let models = sorted_entries(root, |p| p.is_dir())?;
    if models.is_empty() {
        return Err(format!(
            "no model sub-folders under {} (expected <dir>/<model>/*.wav)",
            root.display()
        )
        .into());
    }
    let win = (WINDOW_SECS * TARGET_SR as f32) as usize;
    let mut out = Vec::new();
    for dir in &models {
        let model = dir.file_name().unwrap().to_string_lossy().to_string();
        let files = sorted_entries(dir, |p| {
            p.is_file()
                && p.extension()
                    .map(|x| x.eq_ignore_ascii_case("wav"))
                    .unwrap_or(false)
        })?;
        for p in &files {
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let (audio, sr) = read_mono_wav(p)?;
            let audio = resample(&audio, sr, TARGET_SR);
            let n_full = audio.len() / win;
            for w in 0..n_full {
                let start = w * win;
                out.push(DroneClip {
                    sample: Sample {
                        id: format!("local/{model}/{stem}#{w}"),
                        samples: audio[start..start + win].to_vec(),
                        sample_rate: TARGET_SR,
                        label: 1,
                    },
                    model: model.clone(),
                });
            }
            if n_full == 0 && audio.len() >= win / 2 && !audio.is_empty() {
                out.push(DroneClip {
                    sample: Sample {
                        id: format!("local/{model}/{stem}#0"),
                        samples: audio.clone(),
                        sample_rate: TARGET_SR,
                        label: 1,
                    },
                    model: model.clone(),
                });
            }
        }
    }
    if out.is_empty() {
        return Err(format!("no usable WAVs under {}", root.display()).into());
    }
    Ok(out)
}

/// Load ESC-50 negatives for the chosen confusable + control classes, resampled
/// to 16 kHz. `per_class` caps clips per class. Deterministic by filename sort.
pub fn load_esc50_negatives(root: &Path, per_class: usize) -> Result<Vec<Sample>, Box<dyn Error>> {
    let meta = root.join("meta").join("esc50.csv");
    let text =
        std::fs::read_to_string(&meta).map_err(|e| format!("reading {}: {e}", meta.display()))?;
    let wanted: Vec<&str> = NEG_CONFUSABLE_CLASSES
        .iter()
        .chain(NEG_CONTROL_CLASSES)
        .copied()
        .collect();

    let mut by_class: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 {
            continue; // header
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
            out.push(Sample {
                id: format!("esc50/{category}/{f}"),
                samples: audio,
                sample_rate: TARGET_SR,
                label: 0,
            });
        }
    }
    Ok(out)
}

/// The ESC-50 class lists, exposed for the JSON report.
pub fn neg_classes() -> (Vec<String>, Vec<String>) {
    (
        NEG_CONFUSABLE_CLASSES
            .iter()
            .map(|s| s.to_string())
            .collect(),
        NEG_CONTROL_CLASSES.iter().map(|s| s.to_string()).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_wav(path: &Path, secs: f32, sr: u32) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        for i in 0..(secs * sr as f32) as usize {
            w.write_sample(((i as f32 * 0.05).sin() * 8000.0) as i16)
                .unwrap();
        }
        w.finalize().unwrap();
    }

    #[test]
    fn model_dirs_load_per_model() {
        let root = std::env::temp_dir().join(format!("drone_cnn_models_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("m1")).unwrap();
        std::fs::create_dir_all(root.join("m2")).unwrap();
        write_wav(&root.join("m1").join("a.wav"), 2.0, 16_000);
        write_wav(&root.join("m2").join("b.wav"), 1.2, 44_100);
        let clips = load_model_dirs(&root).unwrap();
        assert_eq!(clips.iter().filter(|c| c.model == "m1").count(), 2);
        assert_eq!(clips.iter().filter(|c| c.model == "m2").count(), 1);
        assert!(clips.iter().all(|c| c.sample.label == 1));
        let _ = std::fs::remove_dir_all(&root);
    }
}
