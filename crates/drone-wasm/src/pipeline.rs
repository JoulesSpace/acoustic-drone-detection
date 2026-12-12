//! Platform-independent streaming pipeline behind the wasm API.
//!
//! Browser audio (any rate) -> [`Resampler`] to 16 kHz -> 1024-sample frames
//! with a 512-sample hop -> `drone_edge::EdgeDetector` (the same training-free
//! rule and EMA the firmware runs) -> [`Hysteresis`] alarm, plus a display
//! spectrum and an HPS blade-pass estimate per frame.

use drone_dsp::{hann_in_place, magnitude_spectrum, Frame, FRAME_SIZE, NUM_BINS};
use drone_edge::EdgeDetector;

use crate::alarm::Hysteresis;
use crate::bpf::{hps_f0, BpfTracker};
use crate::resample::Resampler;

/// Analysis rate: what drone-edge is tuned for and what the examples use.
pub const SAMPLE_RATE: u32 = 16_000;
/// Hop between frames (50% overlap): 32 ms at 16 kHz.
pub const HOP: usize = FRAME_SIZE / 2;

/// Default EMA factor per frame. At a 32 ms hop this is a ~0.3 s time constant.
pub const DEFAULT_ALPHA: f32 = 0.1;
/// Default alarm-on threshold on the smoothed confidence.
pub const DEFAULT_ON: f32 = 0.6;
/// Default alarm-off threshold.
pub const DEFAULT_OFF: f32 = 0.45;
/// Frames above `on` before the alarm triggers (~0.25 s).
pub const DEFAULT_HOLD_ON: u32 = 8;
/// Frames below `off` before the alarm clears (~0.5 s).
pub const DEFAULT_HOLD_OFF: u32 = 16;

/// dB reference: the Hann-windowed magnitude of a full-scale sine on bin centre.
const FULL_SCALE: f32 = FRAME_SIZE as f32 / 4.0;

/// Streaming detector state.
#[derive(Debug, Clone)]
pub struct Pipeline {
    resampler: Resampler,
    pending: Vec<f32>,
    scratch: Vec<f32>,
    detector: EdgeDetector,
    alarm: Hysteresis,
    bpf: BpfTracker,
    /// dBFS spectra of the frames analysed by the last `push`, concatenated.
    spectra: Vec<f32>,
    frames: u64,
}

impl Pipeline {
    /// New pipeline for audio arriving at `input_rate` Hz.
    pub fn new(input_rate: f64) -> Self {
        Self {
            resampler: Resampler::new(input_rate, SAMPLE_RATE as f64),
            pending: Vec::with_capacity(4 * FRAME_SIZE),
            scratch: Vec::with_capacity(1024),
            detector: EdgeDetector::new(SAMPLE_RATE, DEFAULT_ALPHA, DEFAULT_ON, DEFAULT_HOLD_ON),
            alarm: Hysteresis::new(DEFAULT_ON, DEFAULT_OFF, DEFAULT_HOLD_ON, DEFAULT_HOLD_OFF),
            bpf: BpfTracker::default(),
            spectra: Vec::new(),
            frames: 0,
        }
    }

    /// Feed input-rate samples; returns how many frames were analysed.
    pub fn push(&mut self, input: &[f32]) -> usize {
        self.spectra.clear();
        self.scratch.clear();
        self.resampler.process(input, &mut self.scratch);
        self.pending.extend_from_slice(&self.scratch);

        let mut n = 0;
        let mut start = 0;
        while start + FRAME_SIZE <= self.pending.len() {
            let mut frame: Frame = [0.0; FRAME_SIZE];
            frame.copy_from_slice(&self.pending[start..start + FRAME_SIZE]);
            self.analyse(&frame);
            start += HOP;
            n += 1;
        }
        self.pending.drain(..start);
        n
    }

    fn analyse(&mut self, frame: &Frame) {
        self.detector.push_frame(frame);
        self.alarm.update(self.detector.confidence());

        let mut windowed = *frame;
        hann_in_place(&mut windowed);
        let spec = magnitude_spectrum(&mut windowed);
        self.bpf.push(hps_f0(&spec, SAMPLE_RATE));
        self.spectra
            .extend(spec.iter().map(|m| 20.0 * (m / FULL_SCALE + 1e-7).log10()));
        self.frames += 1;
    }

    /// EMA-smoothed drone confidence in `[0, 1]`.
    pub fn confidence(&self) -> f32 {
        self.detector.confidence()
    }

    /// Alarm state (with hysteresis).
    pub fn alarm(&self) -> bool {
        self.alarm.active()
    }

    /// Blade-pass fundamental estimate in Hz. `NaN` when there is no stable
    /// pitch, and also while the smoothed confidence is below the alarm-off
    /// threshold: HPS always finds *some* peak, and on broadband noise it is
    /// meaningless.
    pub fn bpf_hz(&self) -> f32 {
        if self.detector.confidence() >= self.alarm.off() {
            self.bpf.estimate()
        } else {
            f32::NAN
        }
    }

    /// dBFS spectra (`NUM_BINS` per frame) of the frames from the last `push`.
    pub fn spectra(&self) -> &[f32] {
        &self.spectra
    }

    /// Frames analysed since construction or reset.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Alarm-on threshold.
    pub fn threshold_on(&self) -> f32 {
        self.alarm.on()
    }

    /// Alarm-off threshold.
    pub fn threshold_off(&self) -> f32 {
        self.alarm.off()
    }

    /// Change the alarm thresholds.
    pub fn set_thresholds(&mut self, on: f32, off: f32) {
        self.alarm.set_thresholds(on, off);
    }

    /// Back to the just-constructed state (keeps thresholds).
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.pending.clear();
        self.detector.reset();
        self.alarm.reset();
        self.bpf.reset();
        self.spectra.clear();
        self.frames = 0;
    }
}

/// Bins per display spectrum.
pub const SPECTRUM_BINS: usize = NUM_BINS;

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    fn drone_like(rate: f64, secs: f64, f0: f64) -> Vec<f32> {
        let n = (rate * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / rate;
                let mut v = 0.0;
                for h in 1..=6 {
                    v += (2.0 * PI * f0 * h as f64 * t).sin() / h as f64;
                }
                (0.2 * v) as f32
            })
            .collect()
    }

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
            })
            .collect()
    }

    #[test]
    fn frames_are_emitted_every_hop_regardless_of_block_size() {
        let mut p = Pipeline::new(16_000.0);
        let input = vec![0.0_f32; 16_000];
        let mut total = 0;
        for block in input.chunks(128) {
            total += p.push(block);
            assert_eq!(p.spectra().len() % SPECTRUM_BINS, 0);
        }
        // floor((16000 - 1024) / 512) + 1 frames from one second.
        assert_eq!(total, (16_000 - FRAME_SIZE) / HOP + 1);
        assert_eq!(p.frames(), total as u64);
    }

    #[test]
    fn harmonic_input_at_48k_alarms_with_the_right_bpf() {
        let mut p = Pipeline::new(48_000.0);
        for block in drone_like(48_000.0, 3.0, 180.0).chunks(128) {
            p.push(block);
        }
        assert!(p.alarm(), "conf {}", p.confidence());
        assert!((p.bpf_hz() - 180.0).abs() < 8.0, "bpf {}", p.bpf_hz());
    }

    #[test]
    fn noise_does_not_alarm_and_alarm_clears_after_the_drone_leaves() {
        let mut p = Pipeline::new(44_100.0);
        for block in noise(44_100 * 2, 9).chunks(128) {
            p.push(block);
            assert!(!p.alarm(), "noise alarmed at conf {}", p.confidence());
            assert!(p.bpf_hz().is_nan(), "no blade-pass estimate on noise");
        }
        for block in drone_like(44_100.0, 2.0, 150.0).chunks(128) {
            p.push(block);
        }
        assert!(p.alarm());
        for block in noise(44_100 * 2, 11).chunks(128) {
            p.push(block);
        }
        assert!(!p.alarm(), "conf {}", p.confidence());
    }

    #[test]
    fn spectrum_is_in_dbfs() {
        let mut p = Pipeline::new(16_000.0);
        // Full-scale sine exactly on bin 64 (1000 Hz).
        let s: Vec<f32> = (0..FRAME_SIZE)
            .map(|i| (2.0 * PI * 64.0 * i as f64 / FRAME_SIZE as f64).sin() as f32)
            .collect();
        assert_eq!(p.push(&s), 1);
        let peak = p.spectra()[64];
        assert!(peak.abs() < 0.5, "peak {peak} dBFS");
    }

    #[test]
    fn reset_clears_state() {
        let mut p = Pipeline::new(16_000.0);
        p.push(&drone_like(16_000.0, 2.0, 200.0));
        p.reset();
        assert_eq!(p.frames(), 0);
        assert!(!p.alarm());
        assert!(p.bpf_hz().is_nan());
    }
}
