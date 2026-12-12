# MEMORY - agent memory index

This is the **entry point to the project's agent memory**. It *is* the Claude
memory for this repo: tracked in git, read first each session, kept current as
work happens. Start here, then follow the links.

How this store is organized and maintained: [README.md](README.md).

## 🔭 Start here
- [Latest handoff - evidence wave (v0.5)](handoffs/2026-06-02-evidence-wave.md) - upstream mel-CNN baseline + held-out head-to-head
- [Detection range](notes/detection-range.md) - link-budget answer to issue #1: 25-50 m rural, detector and noise dominate, 10 log N is wrong
- [Multi-task architecture](notes/architecture.md) - the big-picture map
- [Suite results](notes/suite-results.md) - all heads' numbers
- [⚠ Honest limitations](notes/honest-limitations.md) - read before quoting numbers (leakage, untested confounders, no live/edge yet)

## 📐 Decisions (ADRs)
- [0001 - Rust as the implementation language](decisions/0001-rust-implementation-language.md) - typed, fast DSP that can lower to edge
- [0002 - Crates in `crates/`, no workspace yet](decisions/0002-crates-no-workspace.md) - path deps, by owner request
- [0003 - Three-crate split](decisions/0003-three-crate-split.md) - dsp / detect / cli boundaries
- [0004 - microfft + libm for FFT/math](decisions/0004-microfft-and-libm.md) - one no_std code path, host + bare-metal
- [0005 - Docker-first, two compose services](decisions/0005-docker-first-two-services.md) - detector + dev oracle
- [0006 - Heuristic detector for v0.1.0](decisions/0006-heuristic-detector-v0.1.0.md) - transparent baseline, no ML
- [0007 - Multi-task suite over shared infra](decisions/0007-multi-task-suite.md) - insightface-style heads + backbone
- [0008 - In-browser demo: drone-edge as wasm, Vite + shadcn/ui page](decisions/0008-browser-demo-wasm.md) - one detector code path for firmware, phone and browser

## 💡 Insights (gotchas & learnings)
- [Git Bash mangles `/data` docker args](insights/msys-path-mangling.md) - use PowerShell or `MSYS_NO_PATHCONV=1`
- [microfft packs Nyquist into bin 0](insights/microfft-nyquist-packing.md) - we expose `|DC|`, drop Nyquist
- [Slim Rust image lacks rustfmt/clippy](insights/slim-rust-missing-rustfmt-clippy.md) - why `docker/Dockerfile.dev` exists
- [Synthetic signal discriminates cleanly](insights/synthetic-signal-discriminates.md) - verified pipeline result
- [Synthetic scores lie; validate on real data](insights/synth-vs-real-generalization.md) - HPS 0.972 synth → 0.082 real
- [Commit before dispatching tree-mutating agents](insights/commit-before-dispatching-tree-mutating-agents.md) - agent git-revert clobbered uncommitted work
- [Integration gotchas for agent-built crates](insights/agent-crate-integration-gotchas.md) - stray benchmarks/, check.sh, clap negatives
- [CI needs ALSA headers and a pinned toolchain](insights/ci-alsa-and-pinned-toolchain.md) - why CI failed while Docker passed; bump `rust-toolchain.toml` with the Dockerfiles
- [DADS is a merge superset](insights/dads-is-a-merge-superset.md) - held-out tests must avoid its members (ESC-50/DREGON/...)
- [Benchmark figures: which interval, which source](insights/figure-intervals-and-sources.md) - run CIs first, DET intervals by recording group (`g` per score), held-out results over training seeds, stale pareto/ratesweep runs
- [Browser resampling tilts the drone-edge score](insights/browser-resampling-tilts-the-score.md) - examples use a 16 kHz AudioContext; narrow-transition resampler for the mic

## 📚 Reference (external research)
- [Prior-art landscape](reference/prior-art.md) - OSS projects, SOTA, products, datasets, edge, our positioning
- [Literature corroboration (4-paper read)](reference/lit-review-2026-06.md) - Kang review validates our layering + honest-eval thesis; BSS layer; calibration band

## 📓 Notes (domain knowledge)
- [Multi-task architecture](notes/architecture.md) - shared backbone + task heads (start here for the big picture)
- [DSP conventions](notes/dsp-conventions.md) - frame size, FFT, windowing, frequency math
- [Sensors & arrays](notes/sensors-and-arrays.md) - mic taxonomy, near/far-field, cueing/tiered confirmation
- [Detection thesis](notes/detection-thesis.md) - why a drone is acoustically distinguishable
- [Drone audio datasets](notes/datasets.md) - DADS (HF, primary), negatives, download methods
- [Detection approaches survey](notes/approaches-survey.md) - ranked approaches + SOTA + eval conventions
- [Project goal](notes/project-goal.md) - the parity-or-better-vs-upstream north star
- [Benchmark results](notes/benchmark-results.md) - v0.1 numbers, caveats, vs upstream
- [Suite results](notes/suite-results.md) - DoA / type-ID / freq / robustness numbers

## 🗂 Handoffs (session log, newest first)
- [2026-06-02 - evidence wave (upstream mel-CNN baseline + held-out head-to-head)](handoffs/2026-06-02-evidence-wave.md)
- [2026-06-02 - completion wave (vendor, real firmware, field pipeline, physics_fused)](handoffs/2026-06-02-completion-wave.md)
- [2026-06-01 - hardening wave (honesty/live/edge/tiers/limits)](handoffs/2026-06-01-hardening-wave.md)
- [2026-06-01 - multi-task suite (detection + DoA + ID + freq + robustness)](handoffs/2026-06-01-multitask-suite.md)
- [2026-06-01 - benchmark wave (six approaches, goal met)](handoffs/2026-06-01-benchmark-wave.md)
- [2026-06-01 - v0.1.0 scaffold](handoffs/2026-06-01-v0.1.0-scaffold.md)
