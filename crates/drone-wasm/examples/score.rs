//! Score WAV files through the same pipeline the browser runs.
//!
//! `cargo run --release --example score -- clip.wav [more.wav ...]` prints, per
//! file, the peak and mean smoothed confidence, the fraction of frames in alarm
//! and the median blade-pass estimate.

use drone_wasm::pipeline::Pipeline;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for path in std::env::args().skip(1) {
        let mut reader = hound::WavReader::open(&path)?;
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

        let mut p = Pipeline::new(spec.sample_rate as f64);
        let (mut peak, mut sum, mut frames, mut alarm_frames) = (0.0_f32, 0.0_f32, 0, 0);
        let mut bpfs = Vec::new();
        for block in mono.chunks(128) {
            for _ in 0..p.push(block) {
                // Per-push state is the state after its last frame; blocks are
                // shorter than a hop, so this is one frame per push.
                peak = peak.max(p.confidence());
                sum += p.confidence();
                frames += 1;
                alarm_frames += p.alarm() as usize;
                if p.bpf_hz().is_finite() {
                    bpfs.push(p.bpf_hz());
                }
            }
        }
        bpfs.sort_by(|a, b| a.total_cmp(b));
        let bpf = bpfs.get(bpfs.len() / 2).copied().unwrap_or(f32::NAN);
        println!(
            "{path}\tpeak {peak:.3}\tmean {:.3}\talarm {:.2}\tbpf {bpf:.1} Hz",
            sum / frames.max(1) as f32,
            alarm_frames as f32 / frames.max(1) as f32
        );
    }
    Ok(())
}
