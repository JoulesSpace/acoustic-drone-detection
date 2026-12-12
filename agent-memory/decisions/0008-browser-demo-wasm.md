---
title: In-browser demo runs drone-edge as WebAssembly, page built with Vite + shadcn/ui
type: decision
date: 2026-12-11
status: accepted
tags: [web, wasm, edge, demo]
---

# 0008 - In-browser demo: drone-edge as wasm, Vite + React + shadcn/ui page

**Decision:** The public live demo (`web/`) runs the unchanged `drone-edge`
detector compiled to `wasm32-unknown-unknown` through a thin `wasm-bindgen`
crate, `crates/drone-wasm`. Everything the browser needs beyond the per-frame
score lives in that crate as plain, host-tested Rust: a streaming windowed-sinc
resampler (device rate to 16 kHz), 1024/512 framing, a two-threshold alarm
hysteresis on top of `EdgeDetector`'s EMA, a dBFS display spectrum, and a
quarter-bin HPS blade-pass estimate with an octave check. The page is Vite +
React + TypeScript + Tailwind + shadcn/ui (owner request), with an AudioWorklet
for capture and a hand-drawn canvas spectrogram (no chart library).

**Why:**
- One detector code path for firmware, phone FFI and browser keeps the demo
  honest: what the page shows is what the esp32 runs.
- `drone-freq` cannot be reused: it depends on the std bench harness. The HPS
  cue is small enough to port without allocation.
- Logic in Rust rather than JS means `cargo test` covers it and the Node smoke
  test (`web/scripts/smoke.mjs`) checks the exact wasm the page loads.

**Consequences:**
- `web/src/wasm/` and `web/dist/` are build output, built in CI, never committed.
  `scripts/build-web.sh` builds both in Docker (`docker/Dockerfile.web`);
  CI runs it with `--no-docker`; `pages.yml` deploys `web/dist`.
- The `wasm-bindgen` crate pin and the CLI version must match in three places:
  `crates/drone-wasm/Cargo.toml`, `docker/Dockerfile.web`, both workflows.
- Example clips are synthetic (`drone-synth`), 16 kHz WAVs committed under
  `web/public/examples/` with a manifest; no third-party audio.
- The alarm parameters (EMA 0.1 per 32 ms frame, on 0.60 / off 0.45, holds of
  8 / 16 frames) are demo choices, not tuned on held-out data.
