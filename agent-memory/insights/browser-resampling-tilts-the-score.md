---
title: Browser resampling tilts the spectrum and moves the drone-edge score
type: insight
date: 2026-12-11
tags: [web, wasm, dsp, gotcha]
---

# Browser resampling tilts the spectrum and moves the drone-edge score

**Symptom:** the white-noise example scored 0.32 at its native 16 kHz in the
Node smoke test but crossed the 0.45 off threshold in Chrome, so blade-pass
dots appeared on pure noise.

**Cause:** `drone-edge` scores flatness, entropy and the 100-4000 Hz energy
share over the whole 0-8 kHz spectrum. Any low-pass that rolls off early
(Chrome's `decodeAudioData` resampling to a 48 kHz context, linear-interpolation
upsampling in a test, or a resampler with a wide transition band) removes energy
near 6-8 kHz, raises the in-band share and lowers flatness, so broadband noise
looks more drone-like.

**Fix:**
- Example clips play through a separate `AudioContext({ sampleRate: 16000 })`,
  so they reach the detector bit-identical to the smoke test.
- The microphone path uses the device rate and the Rust resampler, which keeps
  a narrow transition (Blackman sinc, 16 zero crossings, cutoff 95% of 8 kHz).
  48 kHz noise now scores 0.39 against 0.32 native.
- The smoke test upsamples with a band-limited sinc, not linear interpolation.
- Blade-pass output is gated on the smoothed confidence reaching the off
  threshold, because HPS always finds some peak, even on noise.

Related: integer-bin HPS at 15.6 Hz per bin misplaces the 5th harmonic of a
150 Hz tone by two bins; `drone-wasm` evaluates HPS on a quarter-bin grid.
