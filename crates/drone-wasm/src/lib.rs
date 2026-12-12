//! In-browser drone detector: a tiny `wasm-bindgen` API over `drone-edge`.
//!
//! The web demo (`web/`) captures microphone audio in an AudioWorklet and posts
//! blocks to the main thread, which feeds them to [`WebDetector::push`]. All
//! processing stays in the page; nothing is uploaded.
//!
//! The logic lives in plain Rust modules ([`pipeline`], [`resample`],
//! [`alarm`], [`bpf`]) so it is unit-tested on the host; this file only adds the
//! JavaScript boundary. No `unsafe` in this crate (wasm-bindgen generates its
//! own glue).

#![forbid(unsafe_code)]

pub mod alarm;
pub mod bpf;
pub mod pipeline;
pub mod resample;

use wasm_bindgen::prelude::*;

use pipeline::{Pipeline, SAMPLE_RATE, SPECTRUM_BINS};

/// Streaming detector exposed to JavaScript.
#[wasm_bindgen]
pub struct WebDetector {
    inner: Pipeline,
}

#[wasm_bindgen]
impl WebDetector {
    /// New detector for audio at `input_rate` Hz (the AudioContext rate).
    #[wasm_bindgen(constructor)]
    pub fn new(input_rate: f64) -> WebDetector {
        WebDetector {
            inner: Pipeline::new(input_rate),
        }
    }

    /// Feed mono f32 samples at the input rate; returns the number of 1024-sample
    /// frames analysed (0 until enough audio has arrived).
    pub fn push(&mut self, samples: &[f32]) -> usize {
        self.inner.push(samples)
    }

    /// Smoothed drone confidence in `[0, 1]`.
    pub fn confidence(&self) -> f32 {
        self.inner.confidence()
    }

    /// Alarm state with hysteresis.
    pub fn alarm(&self) -> bool {
        self.inner.alarm()
    }

    /// Blade-pass fundamental in Hz, or `NaN` without a stable pitch.
    pub fn bpf_hz(&self) -> f32 {
        self.inner.bpf_hz()
    }

    /// dBFS magnitude spectra of the frames analysed by the last `push`,
    /// `spectrum_bins()` values per frame, oldest first.
    pub fn spectra(&self) -> Vec<f32> {
        self.inner.spectra().to_vec()
    }

    /// Alarm-on threshold.
    pub fn threshold_on(&self) -> f32 {
        self.inner.threshold_on()
    }

    /// Alarm-off threshold.
    pub fn threshold_off(&self) -> f32 {
        self.inner.threshold_off()
    }

    /// Change the alarm thresholds (`off` is clamped to at most `on`).
    pub fn set_thresholds(&mut self, on: f32, off: f32) {
        self.inner.set_thresholds(on, off);
    }

    /// Clear all state (e.g. when switching between microphone and examples).
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Analysis sample rate in Hz (16000).
#[wasm_bindgen]
pub fn analysis_rate() -> u32 {
    SAMPLE_RATE
}

/// Values per spectrum (512, DC up to just below 8 kHz).
#[wasm_bindgen]
pub fn spectrum_bins() -> usize {
    SPECTRUM_BINS
}

/// Width of one spectrum bin in Hz (15.625).
#[wasm_bindgen]
pub fn bin_hz() -> f32 {
    SAMPLE_RATE as f32 / drone_dsp::FRAME_SIZE as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exported_wrapper_delegates() {
        let mut d = WebDetector::new(48_000.0);
        assert_eq!(d.push(&[0.0; 128]), 0);
        assert!(!d.alarm());
        assert_eq!(spectrum_bins(), 512);
        assert!((bin_hz() - 15.625).abs() < 1e-6);
        d.set_thresholds(0.7, 0.5);
        assert_eq!(d.threshold_on(), 0.7);
        assert_eq!(d.threshold_off(), 0.5);
    }
}
