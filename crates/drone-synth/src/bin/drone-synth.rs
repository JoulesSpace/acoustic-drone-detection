//! `drone-synth generate`: write a labelled synthetic dataset.
//!
//! ```text
//! drone-synth generate --n 1000 --seed 7 --out data/synth \
//!     [--background data/backgrounds] [--sr 16000] [--seconds 2] \
//!     [--classes drone,car,fan] [--mics ula:4:0.05] [--format i16|f32]
//! ```
//!
//! Writes `clip_000000.wav` ... (one channel per microphone) and
//! `manifest.jsonl` (one JSON label per clip, in order). Clip `i` uses seed
//! `derive(seed, i)`, so any clip can be regenerated on its own.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use drone_synth::rng::derive_seed;
use drone_synth::{generate_clip, Background, ClipClass, GeneratorConfig, MicArray};

#[derive(Parser)]
#[command(
    name = "drone-synth",
    about = "Deterministic synthetic drone / hard-negative audio with exact labels"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    I16,
    F32,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate a dataset of WAV clips plus manifest.jsonl.
    Generate {
        /// Number of clips.
        #[arg(long)]
        n: usize,
        /// Master seed.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Output directory (created if missing).
        #[arg(long)]
        out: PathBuf,
        /// Folder of real background WAVs mixed in as ambient noise.
        #[arg(long)]
        background: Option<PathBuf>,
        /// Sample rate (Hz).
        #[arg(long, default_value_t = 16_000)]
        sr: u32,
        /// Clip length (s).
        #[arg(long, default_value_t = 2.0)]
        seconds: f64,
        /// Comma-separated classes (default: all):
        /// drone,fan,pump,motorbike,car,lawnmower,generator,wind,ambient
        #[arg(long)]
        classes: Option<String>,
        /// Probability of a drone clip when drones and negatives are enabled.
        #[arg(long, default_value_t = 0.5)]
        drone_fraction: f64,
        /// Microphone geometry: mono | ula:N:SPACING | uca:N:RADIUS | x,y,z;x,y,z;...
        #[arg(long, default_value = "mono")]
        mics: String,
        /// SNR range in dB, `lo:hi`.
        #[arg(long, default_value = "-5:25", allow_hyphen_values = true)]
        snr: String,
        /// Sample format.
        #[arg(long, value_enum, default_value_t = Format::I16)]
        format: Format,
        /// Disable air absorption.
        #[arg(long)]
        no_absorption: bool,
    },
}

fn read_mono(path: &Path, sr: u32) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    let mono: Vec<f32> = raw
        .chunks(ch)
        .map(|c| c.iter().sum::<f32>() / ch as f32)
        .collect();
    if spec.sample_rate == sr || mono.is_empty() {
        return Ok(mono);
    }
    // Resample with the crate's band-limited interpolator (adequate for
    // background noise; low-pass first when downsampling).
    let ratio = spec.sample_rate as f64 / sr as f64;
    let mut src = mono;
    if ratio > 1.0 {
        let mut lp =
            drone_synth::dsp::Biquad::lowpass(spec.sample_rate as f64, 0.45 * sr as f64, 0.707);
        lp.run(&mut src);
        let mut lp2 =
            drone_synth::dsp::Biquad::lowpass(spec.sample_rate as f64, 0.45 * sr as f64, 0.707);
        lp2.run(&mut src);
    }
    let fd = drone_synth::dsp::FracDelay::default();
    let n = (src.len() as f64 / ratio) as usize;
    Ok((0..n)
        .map(|i| fd.interp(&src, i as f64 * ratio) as f32)
        .collect())
}

fn load_backgrounds(dir: &Path, sr: u32) -> Result<Vec<Background>, Box<dyn std::error::Error>> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")))
        .collect();
    // Sorted, so the background index drawn from a seed is reproducible.
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        match read_mono(&p, sr) {
            Ok(samples) if !samples.is_empty() => out.push(Background {
                name: p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                samples,
            }),
            Ok(_) => {}
            Err(e) => eprintln!("skipping {}: {e}", p.display()),
        }
    }
    Ok(out)
}

fn parse_range(s: &str) -> Result<(f64, f64), String> {
    let (a, b) = s.split_once(':').ok_or("expected lo:hi")?;
    let lo: f64 = a.trim().parse().map_err(|_| format!("bad number {a}"))?;
    let hi: f64 = b.trim().parse().map_err(|_| format!("bad number {b}"))?;
    Ok((lo.min(hi), lo.max(hi)))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Cmd::Generate {
        n,
        seed,
        out,
        background,
        sr,
        seconds,
        classes,
        drone_fraction,
        mics,
        snr,
        format,
        no_absorption,
    } = Cli::parse().cmd;

    let classes = match classes {
        None => ClipClass::ALL.to_vec(),
        Some(s) => s
            .split(',')
            .filter(|c| !c.trim().is_empty())
            .map(|c| ClipClass::parse(c).ok_or_else(|| format!("unknown class '{c}'")))
            .collect::<Result<Vec<_>, _>>()?,
    };
    let cfg = GeneratorConfig {
        sample_rate: sr,
        seconds,
        mics: MicArray::parse(&mics)?,
        classes,
        drone_fraction,
        snr_db: parse_range(&snr)?,
        absorption: !no_absorption,
        ..Default::default()
    };
    let backgrounds = match background {
        Some(dir) => load_backgrounds(&dir, sr)?,
        None => Vec::new(),
    };
    fs::create_dir_all(&out)?;
    let mut manifest = BufWriter::new(fs::File::create(out.join("manifest.jsonl"))?);
    let n_mics = cfg.mics.offsets.len() as u16;
    for i in 0..n {
        let clip_seed = derive_seed(seed, i as u64);
        let clip = generate_clip(&cfg, clip_seed, &backgrounds)
            .map_err(|e| format!("clip {i}: propagation failed: {e:?}"))?;
        let name = format!("clip_{i:06}.wav");
        let spec = hound::WavSpec {
            channels: n_mics,
            sample_rate: sr,
            bits_per_sample: match format {
                Format::I16 => 16,
                Format::F32 => 32,
            },
            sample_format: match format {
                Format::I16 => hound::SampleFormat::Int,
                Format::F32 => hound::SampleFormat::Float,
            },
        };
        let mut w = hound::WavWriter::create(out.join(&name), spec)?;
        let len = clip.audio[0].len();
        for k in 0..len {
            for ch in &clip.audio {
                let v = ch[k].clamp(-1.0, 1.0);
                match format {
                    Format::I16 => w.write_sample((v * 32767.0).round() as i16)?,
                    Format::F32 => w.write_sample(v)?,
                }
            }
        }
        w.finalize()?;
        let mut rec = serde_json::to_value(&clip.label)?;
        rec["file"] = serde_json::Value::String(name);
        rec["index"] = serde_json::Value::from(i);
        writeln!(manifest, "{}", serde_json::to_string(&rec)?)?;
    }
    manifest.flush()?;
    eprintln!("wrote {n} clips to {}", out.display());
    Ok(())
}
