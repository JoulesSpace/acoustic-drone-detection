//! Labelled dataset: loading from disk, synthetic generation, and splitting.

use std::error::Error;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};

/// One labelled clip of mono audio.
#[derive(Clone)]
pub struct Sample {
    /// Identifier (filename or synthetic id), used for leakage-aware grouping.
    pub id: String,
    /// Mono audio in `[-1, 1]`.
    pub samples: Vec<f32>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// 1 = drone present, 0 = no drone.
    pub label: u8,
}

/// A collection of labelled samples.
pub struct Dataset {
    pub samples: Vec<Sample>,
}

impl Dataset {
    /// Load from a CSV manifest with a header `path,label[,group]` (label 0/1).
    /// Paths are resolved relative to `root`. WAV files are decoded to mono
    /// `f32`. An optional third `group` column (a recording / source id written
    /// by `scripts/download_dads.py`) is kept in the sample id as
    /// `<path>|g=<group>`, which [`recording_key`] returns, so every split and
    /// bootstrap that groups by recording uses it. With a header, columns are
    /// found by name, and rows whose `excluded` column is `1` / `true`
    /// (written by `scripts/exclude_dads.py`) are skipped without being read,
    /// so no fit, calibration or test split ever sees them.
    pub fn load_csv(root: &Path, manifest: &Path) -> Result<Self, Box<dyn Error>> {
        let text = std::fs::read_to_string(manifest)?;
        let cols = ManifestColumns::parse(&text);
        let mut samples = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || (i == 0 && cols.has_header) {
                continue;
            }
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let (Some(path_str), Some(label_str)) = (
                fields.get(cols.path).copied(),
                fields.get(cols.label).copied(),
            ) else {
                return Err(format!("bad manifest line {}: {line}", i + 1).into());
            };
            if cols.is_excluded(&fields) {
                continue;
            }
            let label: u8 = label_str.parse()?;
            let wav_path = root.join(path_str);
            let (audio, sr) = read_mono_wav(&wav_path)?;
            let id = match cols
                .group
                .and_then(|g| fields.get(g))
                .filter(|g| !g.is_empty())
            {
                Some(group) => format!("{path_str}{GROUP_TAG}{group}"),
                None => path_str.to_string(),
            };
            samples.push(Sample {
                id,
                samples: audio,
                sample_rate: sr,
                label,
            });
        }
        Ok(Self { samples })
    }

    /// Generate a deterministic synthetic dataset: `n_per_class` drone clips and
    /// `n_per_class` non-drone clips. Lets the whole pipeline run with no
    /// downloads. NOT a substitute for real data - it validates plumbing and
    /// gives a sanity baseline only.
    pub fn synth(n_per_class: usize, sample_rate: u32, seed: u32) -> Self {
        let mut rng = Rng(seed.max(1));
        let dur_s = 1.0_f32;
        let n = (dur_s * sample_rate as f32) as usize;
        let mut samples = Vec::with_capacity(n_per_class * 2);

        for k in 0..n_per_class {
            // --- drone-like positive: harmonic stack + AM + noise ---
            let f0 = 90.0 + 120.0 * rng.unit01(); // 90..210 Hz blade-pass
            let am_hz = 5.0 + 10.0 * rng.unit01();
            let mut clip = vec![0.0_f32; n];
            for (i, s) in clip.iter_mut().enumerate() {
                let t = i as f32 / sample_rate as f32;
                let am = 1.0 + 0.25 * (2.0 * PI * am_hz * t).sin();
                let mut v = 0.0;
                for h in 1..=8 {
                    v += (0.5 / h as f32) * (2.0 * PI * f0 * h as f32 * t).sin();
                }
                *s = (0.6 * am * v + 0.06 * rng.bipolar()).clamp(-1.0, 1.0);
            }
            samples.push(Sample {
                id: format!("synth/drone_{k:04}"),
                samples: clip,
                sample_rate,
                label: 1,
            });

            // --- negative: a mix of confounders chosen by k % 3 ---
            let mut clip = vec![0.0_f32; n];
            match k % 3 {
                0 => {
                    // broadband white noise
                    for s in clip.iter_mut() {
                        *s = 0.5 * rng.bipolar();
                    }
                }
                1 => {
                    // out-of-band low hum + noise (e.g. 50/60 Hz mains-ish)
                    let f = 45.0 + 30.0 * rng.unit01();
                    for (i, s) in clip.iter_mut().enumerate() {
                        let t = i as f32 / sample_rate as f32;
                        *s = (0.6 * (2.0 * PI * f * t).sin() + 0.05 * rng.bipolar())
                            .clamp(-1.0, 1.0);
                    }
                }
                _ => {
                    // single bright tone (whistle/insect-ish), out of harmonic context
                    let f = 2000.0 + 4000.0 * rng.unit01();
                    for (i, s) in clip.iter_mut().enumerate() {
                        let t = i as f32 / sample_rate as f32;
                        *s =
                            (0.5 * (2.0 * PI * f * t).sin() + 0.1 * rng.bipolar()).clamp(-1.0, 1.0);
                    }
                }
            }
            samples.push(Sample {
                id: format!("synth/neg_{k:04}"),
                samples: clip,
                sample_rate,
                label: 0,
            });
        }
        Self { samples }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn n_pos(&self) -> usize {
        self.samples.iter().filter(|s| s.label == 1).count()
    }

    /// Stratified, GROUP-disjoint train/test split: whole recordings (see
    /// [`recording_key`]) go to one side. Within each class the groups are
    /// shuffled by a seeded RNG and taken until `train_frac` of that class's
    /// clips are in train. Without group information every clip is its own
    /// group, which reduces to a clip-level stratified split.
    pub fn group_split(&self, train_frac: f32, seed: u32) -> (Vec<Sample>, Vec<Sample>) {
        let mut rng = Rng(seed.max(1));
        let mut train = Vec::new();
        let mut test = Vec::new();
        for (_class, mut groups) in groups_by_class(&self.samples) {
            for i in (1..groups.len()).rev() {
                let j = (rng.next() as usize) % (i + 1);
                groups.swap(i, j);
            }
            let total: usize = groups.iter().map(|g| g.len()).sum();
            let target = (total as f32 * train_frac).round() as usize;
            let mut taken = 0usize;
            for g in groups {
                let to_train = taken < target;
                if to_train {
                    taken += g.len();
                }
                for i in g {
                    let s = self.samples[i].clone();
                    if to_train {
                        train.push(s);
                    } else {
                        test.push(s);
                    }
                }
            }
        }
        (train, test)
    }

    /// Stratified GROUP k-fold: a fold id per sample such that every recording
    /// lies in exactly one fold. Per class, groups are shuffled (seeded) and
    /// each goes to the fold that currently holds the fewest clips of that
    /// class (largest groups first), which keeps folds balanced.
    pub fn group_folds(&self, k: usize, seed: u32) -> Vec<usize> {
        let k = k.max(1);
        let mut fold_of = vec![0usize; self.samples.len()];
        let mut rng = Rng(seed.max(1));
        for (_class, mut groups) in groups_by_class(&self.samples) {
            for i in (1..groups.len()).rev() {
                let j = (rng.next() as usize) % (i + 1);
                groups.swap(i, j);
            }
            groups.sort_by_key(|g| std::cmp::Reverse(g.len())); // stable: ties keep shuffle
            let mut load = vec![0usize; k];
            for g in groups {
                let f = (0..k).min_by_key(|&f| (load[f], f)).unwrap();
                load[f] += g.len();
                for i in g {
                    fold_of[i] = f;
                }
            }
        }
        fold_of
    }

    /// Clip-level stratified split (kept for callers that need the old
    /// behaviour). Prefer [`Dataset::group_split`]: a clip-level split puts
    /// segments of one recording on both sides.
    pub fn split(&self, train_frac: f32, seed: u32) -> (Vec<Sample>, Vec<Sample>) {
        let mut rng = Rng(seed.max(1));
        let mut train = Vec::new();
        let mut test = Vec::new();
        for class in [0u8, 1u8] {
            let mut idx: Vec<usize> = self
                .samples
                .iter()
                .enumerate()
                .filter(|(_, s)| s.label == class)
                .map(|(i, _)| i)
                .collect();
            // Fisher-Yates with the seeded RNG.
            for i in (1..idx.len()).rev() {
                let j = (rng.next() as usize) % (i + 1);
                idx.swap(i, j);
            }
            let cut = (idx.len() as f32 * train_frac) as usize;
            for (rank, &i) in idx.iter().enumerate() {
                if rank < cut {
                    train.push(self.samples[i].clone());
                } else {
                    test.push(self.samples[i].clone());
                }
            }
        }
        (train, test)
    }
}

/// Recording key of a clip id: the part before `__w` (DroneAudioSet windows,
/// see `scripts/download_droneaudioset.py`) or before `#` (windows of one local file).
/// Ids without either marker are their own recording.
pub fn recording_key(id: &str) -> String {
    // Explicit group from a manifest's `group` column.
    if let Some((_, g)) = id.split_once(GROUP_TAG) {
        return g.to_string();
    }
    // ESC-50 clips: `esc50/<class>/<fold>-<src_file>-<take>-<target>.wav`; takes
    // of one source recording share `src_file`.
    if let Some(rest) = id.strip_prefix("esc50/") {
        let file = rest.rsplit('/').next().unwrap_or(rest);
        if let Some(src) = file.split('-').nth(1) {
            return format!("esc50:{src}");
        }
    }
    let id = id.split("__w").next().unwrap_or(id);
    id.split('#').next().unwrap_or(id).to_string()
}

/// Column positions of a `labels.csv` manifest. Without a header the layout
/// is positional `path,label[,group]` and nothing is excluded.
struct ManifestColumns {
    has_header: bool,
    path: usize,
    label: usize,
    group: Option<usize>,
    excluded: Option<usize>,
    reason: Option<usize>,
}

impl ManifestColumns {
    fn parse(text: &str) -> Self {
        let first = text.lines().next().unwrap_or("").trim();
        if !first.to_ascii_lowercase().starts_with("path") {
            return Self {
                has_header: false,
                path: 0,
                label: 1,
                group: Some(2),
                excluded: None,
                reason: None,
            };
        }
        let names: Vec<String> = first
            .split(',')
            .map(|c| c.trim().to_ascii_lowercase())
            .collect();
        let find = |n: &str| names.iter().position(|c| c == n);
        Self {
            has_header: true,
            path: find("path").unwrap_or(0),
            label: find("label").unwrap_or(1),
            group: find("group"),
            excluded: find("excluded"),
            reason: find("exclusion_reason"),
        }
    }

    fn is_excluded(&self, fields: &[&str]) -> bool {
        self.excluded
            .and_then(|e| fields.get(e))
            .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    }
}

/// Exclusion marks of a `labels.csv` manifest (see `scripts/exclude_dads.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct ManifestExclusion {
    /// Data rows in the manifest, excluded ones included.
    pub rows_before: usize,
    /// Rows a loader keeps.
    pub rows_after: usize,
    /// Excluded rows whose reason is `reference_match`.
    pub reference_matches: usize,
    /// Excluded rows whose reason is `reference_group`: unmatched clips of a
    /// recording group that has a matched clip.
    pub reference_group: usize,
}

/// Count the rows and exclusion marks of a manifest; `None` if unreadable.
pub fn manifest_exclusion(manifest: &Path) -> Option<ManifestExclusion> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let cols = ManifestColumns::parse(&text);
    let mut out = ManifestExclusion {
        rows_before: 0,
        rows_after: 0,
        reference_matches: 0,
        reference_group: 0,
    };
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || (i == 0 && cols.has_header) {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        out.rows_before += 1;
        if cols.is_excluded(&fields) {
            let reason = cols.reason.and_then(|r| fields.get(r)).copied();
            match reason {
                Some("reference_group") => out.reference_group += 1,
                None | Some("reference_match") => out.reference_matches += 1,
                Some(_) => {}
            }
        } else {
            out.rows_after += 1;
        }
    }
    Some(out)
}

/// Separator between a clip path and its manifest group inside `Sample::id`.
pub const GROUP_TAG: &str = "|g=";

/// Per class, the recordings as lists of sample indices (first-seen order).
/// A group's class is the label of its first member.
fn groups_by_class(samples: &[Sample]) -> Vec<(u8, Vec<Vec<usize>>)> {
    let mut index: std::collections::HashMap<String, (u8, usize)> =
        std::collections::HashMap::new();
    let mut out: Vec<(u8, Vec<Vec<usize>>)> = vec![(0, Vec::new()), (1, Vec::new())];
    for (i, s) in samples.iter().enumerate() {
        let key = recording_key(&s.id);
        let class = (s.label == 1) as usize;
        match index.get(&key) {
            Some(&(c, gi)) => out[c as usize].1[gi].push(i),
            None => {
                index.insert(key, (class as u8, out[class].1.len()));
                out[class].1.push(vec![i]);
            }
        }
    }
    out
}

/// Deterministic bucket of a sample's recording in `0..modulo` (FNV-1a of the
/// recording key). Lets stacking ensembles carve a group-disjoint holdout out
/// of their training set without an RNG.
pub fn group_bucket(id: &str, modulo: usize) -> usize {
    (fnv1a(recording_key(id).as_bytes()) % modulo.max(1) as u64) as usize
}

/// Exact-content fingerprint of a clip: FNV-1a over the length and the f32
/// sample bits. Two clips decoded from sample-identical WAVs (same rate) get
/// the same value, whatever their headers or file names.
pub fn content_hash(samples: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(8 + samples.len() * 4);
    bytes.extend_from_slice(&(samples.len() as u64).to_le_bytes());
    for v in samples {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    fnv1a(&bytes)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Remove from `train` every clip whose audio is identical to a clip in any
/// of `tests`, and every other clip of the same recording group (a duplicated
/// clip means its recording is in the test set). Train groups whose recording
/// key equals a test clip's key (e.g. DADS clips whose manifest group names a
/// local recording that the cross test also uses) are dropped too, even when no
/// clip is sample-identical. Returns the kept clips and
/// `(train_clips_matching_test, dropped_total)`.
pub fn drop_test_duplicates(
    train: Vec<Sample>,
    tests: &[&[Sample]],
) -> (Vec<Sample>, usize, usize) {
    let test_hashes: std::collections::HashSet<u64> = tests
        .iter()
        .flat_map(|t| t.iter().map(|s| content_hash(&s.samples)))
        .collect();
    let test_keys: std::collections::HashSet<String> = tests
        .iter()
        .flat_map(|t| t.iter().map(|s| recording_key(&s.id)))
        .collect();
    let dup: Vec<bool> = train
        .iter()
        .map(|s| {
            test_hashes.contains(&content_hash(&s.samples))
                || test_keys.contains(&recording_key(&s.id))
        })
        .collect();
    let bad_groups: std::collections::HashSet<String> = train
        .iter()
        .zip(&dup)
        .filter(|(_, &d)| d)
        .map(|(s, _)| recording_key(&s.id))
        .collect();
    let n_dup = dup.iter().filter(|&&d| d).count();
    let before = train.len();
    let kept: Vec<Sample> = train
        .into_iter()
        .filter(|s| !bad_groups.contains(&recording_key(&s.id)))
        .collect();
    let dropped = before - kept.len();
    (kept, n_dup, dropped)
}

/// Cluster id per sample so windows cut from one recording share an id (used
/// by the cluster bootstrap in [`crate::rigor`]). Ids are dense, in first-seen
/// order.
pub fn recording_groups(samples: &[Sample]) -> Vec<usize> {
    group_ids(samples.iter().map(|s| s.id.as_str()))
}

/// Dense cluster ids (first-seen order) for a sequence of sample ids.
pub fn group_ids<'a>(ids: impl IntoIterator<Item = &'a str>) -> Vec<usize> {
    let mut map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    ids.into_iter()
        .map(|id| {
            let next = map.len();
            *map.entry(recording_key(id)).or_insert(next)
        })
        .collect()
}

/// Sample indices in the order a k-fold loop over `fold_of` scores them
/// (fold 0's members in index order, then fold 1, ...).
pub fn kfold_eval_order(fold_of: &[usize], k: usize) -> Vec<usize> {
    (0..k)
        .flat_map(|f| (0..fold_of.len()).filter(move |&i| fold_of[i] == f))
        .collect()
}

/// Decode a WAV file to mono `f32` in `[-1, 1]`, downmixing channels.
pub fn read_mono_wav(path: &Path) -> Result<(Vec<f32>, u32), Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max))
                .collect::<Result<_, _>>()?
        }
    };
    let mono = if channels <= 1 {
        interleaved
    } else {
        interleaved
            .chunks(channels)
            .map(|f| f.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

/// One clip cut from a local WAV folder, with the folder it came from.
pub struct FolderClip {
    pub sample: Sample,
    /// First path component under the folder root (a sub-folder name), or
    /// `"local"` for files directly in the root. Used for per-class breakdowns.
    pub category: String,
}

/// All `*.wav` files under `dir`, recursively, sorted by path.
fn wavs_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), Box<dyn Error>> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("reading {}: {e}", dir.display()))? {
        let p = entry?.path();
        if p.is_dir() {
            wavs_recursive(&p, out)?;
        } else if p
            .extension()
            .map(|x| x.eq_ignore_ascii_case("wav"))
            .unwrap_or(false)
        {
            out.push(p);
        }
    }
    Ok(())
}

/// Load a local folder of WAV recordings (searched recursively) as fixed-length
/// windows, all with `label`.
///
/// Each file is decoded to mono, passed through `resample(audio, sr)` (which
/// must return audio at `target_sr`) and cut into non-overlapping windows of
/// `window` samples; a file shorter than one window still yields one clip if it
/// is at least half a window long. Ids are `<prefix>/<relative path>#<w>`, so
/// [`recording_key`] groups the windows of one file. If `max > 0` and more
/// windows are found, an evenly strided subset of `max` is kept. Fully
/// deterministic (path sort, no RNG).
pub fn load_wav_folder(
    root: &Path,
    label: u8,
    prefix: &str,
    window: usize,
    target_sr: u32,
    max: usize,
    resample: impl Fn(&[f32], u32) -> Vec<f32>,
) -> Result<Vec<FolderClip>, Box<dyn Error>> {
    let mut files = Vec::new();
    wavs_recursive(root, &mut files)?;
    files.sort();
    let window = window.max(1);
    let mut out = Vec::new();
    for p in &files {
        let rel = p.strip_prefix(root).unwrap_or(p).with_extension("");
        let rel_str = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        let category = if rel.components().count() > 1 {
            rel_str.split('/').next().unwrap_or("local").to_string()
        } else {
            "local".to_string()
        };
        let (audio, sr) = read_mono_wav(p)?;
        let audio = resample(&audio, sr);
        let mut push = |w: usize, samples: Vec<f32>| {
            out.push(FolderClip {
                sample: Sample {
                    id: format!("{prefix}/{rel_str}#{w}"),
                    samples,
                    sample_rate: target_sr,
                    label,
                },
                category: category.clone(),
            })
        };
        let n_full = audio.len() / window;
        for w in 0..n_full {
            push(w, audio[w * window..(w + 1) * window].to_vec());
        }
        if n_full == 0 && !audio.is_empty() && audio.len() >= window / 2 {
            push(0, audio);
        }
    }
    if max > 0 && out.len() > max {
        let stride = out.len().div_ceil(max);
        out = out.into_iter().step_by(stride).take(max).collect();
    }
    Ok(out)
}

/// Tiny deterministic xorshift32 PRNG (no rng crate dependency).
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn unit01(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32
    }
    fn bipolar(&mut self) -> f32 {
        self.unit01() * 2.0 - 1.0
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;
    use std::collections::HashSet;

    /// 2 classes x 30 recordings of 1-9 clips each, plus a few singletons.
    fn grouped() -> Dataset {
        let mut samples = Vec::new();
        for class in [0u8, 1] {
            for g in 0..30 {
                for k in 0..(1 + (g * 7 + class as usize) % 9) {
                    samples.push(Sample {
                        id: format!("c{class}/{g}_{k}.wav{GROUP_TAG}c{class}:{g}"),
                        samples: vec![(class as usize * 1000 + g * 10 + k) as f32 / 4096.0; 4],
                        sample_rate: 16_000,
                        label: class,
                    });
                }
            }
        }
        Dataset { samples }
    }

    fn keys(v: &[Sample]) -> HashSet<String> {
        v.iter().map(|s| recording_key(&s.id)).collect()
    }

    #[test]
    fn group_split_shares_no_group_and_keeps_both_classes() {
        let ds = grouped();
        for seed in 1..20 {
            let (tr, te) = ds.group_split(0.7, seed);
            assert!(keys(&tr).is_disjoint(&keys(&te)), "seed {seed}");
            assert_eq!(tr.len() + te.len(), ds.len());
            for side in [&tr, &te] {
                assert!(side.iter().any(|s| s.label == 0) && side.iter().any(|s| s.label == 1));
            }
            let frac = tr.len() as f32 / ds.len() as f32;
            assert!((0.6..0.8).contains(&frac), "train fraction {frac}");
        }
    }

    #[test]
    fn group_folds_put_each_group_in_one_fold() {
        let ds = grouped();
        let folds = ds.group_folds(5, 3);
        let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (s, &f) in ds.samples.iter().zip(&folds) {
            let prev = *seen.entry(recording_key(&s.id)).or_insert(f);
            assert_eq!(prev, f, "group split across folds");
        }
        for f in 0..5 {
            assert!(folds.iter().filter(|&&x| x == f).count() > 0);
        }
    }

    #[test]
    fn manifest_group_and_source_ids_are_parsed() {
        assert_eq!(recording_key("drone/00012.wav|g=drone:0251"), "drone:0251");
        assert_eq!(
            recording_key("esc50/engine/1-100038-A-44.wav"),
            "esc50:100038"
        );
        assert_eq!(
            recording_key("local/model_a/take1#2"),
            "local/model_a/take1"
        );
        assert_eq!(recording_key("drone/00012.wav"), "drone/00012.wav");
    }

    fn write_wav(path: &Path, n: usize, sr: u32) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        for i in 0..n {
            w.write_sample(((i % 100) as i16) * 100).unwrap();
        }
        w.finalize().unwrap();
    }

    #[test]
    fn wav_folder_is_windowed_recursively_and_deterministically() {
        let root = std::env::temp_dir().join(format!("drone-bench-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        write_wav(&root.join("b/take.wav"), 2500, 1000); // 2 full windows
        write_wav(&root.join("a.wav"), 600, 1000); // short: one clip
        write_wav(&root.join("c/tiny.wav"), 100, 1000); // too short: skipped
        let load = |max| load_wav_folder(&root, 1, "pos", 1000, 1000, max, |x, _| x.to_vec());
        let clips = load(0).unwrap();
        let ids: Vec<&str> = clips.iter().map(|c| c.sample.id.as_str()).collect();
        assert_eq!(ids, ["pos/a#0", "pos/b/take#0", "pos/b/take#1"]);
        let cats: Vec<&str> = clips.iter().map(|c| c.category.as_str()).collect();
        assert_eq!(cats, ["local", "b", "b"]);
        assert_eq!(recording_key(ids[1]), recording_key(ids[2]));
        assert_eq!(load(2).unwrap().len(), 2);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn duplicates_drop_their_whole_group() {
        let ds = grouped();
        let test = vec![ds.samples[0].clone()]; // first clip of c0:0
        let g = recording_key(&ds.samples[0].id);
        let n_g = ds
            .samples
            .iter()
            .filter(|s| recording_key(&s.id) == g)
            .count();
        let (kept, n_dup, dropped) = drop_test_duplicates(ds.samples.clone(), &[&test]);
        assert_eq!(n_dup, 1);
        assert_eq!(dropped, n_g);
        assert!(kept.iter().all(|s| recording_key(&s.id) != g));
    }

    #[test]
    fn excluded_manifest_rows_are_skipped() {
        let root = std::env::temp_dir().join(format!("drone-bench-excl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for p in ["a.wav", "b.wav", "c.wav", "d.wav"] {
            write_wav(&root.join(p), 800, 16_000);
        }
        let manifest = root.join("labels.csv");
        std::fs::write(
            &manifest,
            "path,label,group,excluded,exclusion_reason
             a.wav,1,g1,0,
             b.wav,1,g1,1,reference_match
             c.wav,0,g2,0,
             d.wav,1,g1,1,reference_group
",
        )
        .unwrap();
        let ds = Dataset::load_csv(&root, &manifest).unwrap();
        let ids: Vec<&str> = ds.samples.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["a.wav|g=g1", "c.wav|g=g2"]);
        let ex = manifest_exclusion(&manifest).unwrap();
        assert_eq!(
            ex,
            ManifestExclusion {
                rows_before: 4,
                rows_after: 2,
                reference_matches: 1,
                reference_group: 1
            }
        );
        // A manifest without the column keeps every row.
        std::fs::write(
            &manifest,
            "path,label,group
a.wav,1,g1
b.wav,1,g1
",
        )
        .unwrap();
        assert_eq!(Dataset::load_csv(&root, &manifest).unwrap().len(), 2);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn shared_recording_key_drops_group_without_identical_audio() {
        let mut train = grouped().samples;
        for s in train.iter_mut().take(2) {
            s.id = format!("drone/x.wav{GROUP_TAG}xset/rec_a.wav");
        }
        let test = vec![Sample {
            id: "xset/rec_a.wav#7".to_string(),
            label: 1,
            samples: vec![0.123; 16],
            sample_rate: 16_000,
        }];
        let before = train.len();
        let (kept, n_dup, dropped) = drop_test_duplicates(train, &[&test]);
        assert_eq!(n_dup, 2);
        assert_eq!(dropped, 2);
        assert_eq!(kept.len(), before - 2);
    }
}
