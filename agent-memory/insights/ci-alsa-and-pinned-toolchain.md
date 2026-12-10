---
title: CI needs ALSA headers and a pinned Rust toolchain
type: insight
date: 2026-12-10
tags: [ci, github-actions, toolchain, windows, gotcha]
---

# CI needs ALSA headers and a pinned Rust toolchain

**Symptom:** the `ci` workflow failed on every push from 2026-06-02 on, while
`docker compose run --rm dev` passed locally.

**Cause:** two differences between the GitHub runner and `docker/Dockerfile.dev`:

1. `drone-live` depends on `cpal`, whose `alsa-sys` build script needs the ALSA
   headers. The dev image installs `libasound2-dev pkg-config`; the bare
   `ubuntu-latest` runner does not, so the build panics in `alsa-sys`.
2. CI installed whatever Rust was `stable` that day, the image pins 1.92. A newer
   cargo already warns about an unused dependency (`drone-dsp` in `drone-doa`),
   and any new clippy lint fails `clippy -D warnings` without a code change.

**Fix:** the workflow installs the ALSA packages; `rust-toolchain.toml` pins
`1.92.0` (same as the image) with rustfmt, clippy and the riscv32imc target, so
CI, Docker and local builds use one toolchain. The unused dependency is gone.
Bump the toolchain file and both Dockerfiles together.

**Also:** on a Windows checkout with `core.autocrlf=true`, scripts arrive with
CRLF and bash in the container fails with `set: pipefail: invalid option name`.
`.gitattributes` now forces LF.
