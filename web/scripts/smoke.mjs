// Headless smoke test: load the built wasm in Node and score every example clip
// through the same API the page uses. Fails (exit 1) if a drone example does
// not alarm, the background example alarms, or the loud drone's blade-pass
// estimate is more than 5% off the simulator truth.
//
// Run after scripts/build-web.sh has produced src/wasm/: `npm run smoke`.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

import { initSync, WebDetector } from "../src/wasm/drone_wasm.js";

const here = path.dirname(fileURLToPath(import.meta.url));
initSync({ module: readFileSync(path.join(here, "../src/wasm/drone_wasm_bg.wasm")) });

/** Minimal PCM16 / float32 WAV reader -> { rate, samples } (mono mix). */
function readWav(file) {
  const b = readFileSync(file);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let p = 12;
  let fmt;
  while (p + 8 <= b.length) {
    const id = b.toString("ascii", p, p + 4);
    const size = dv.getUint32(p + 4, true);
    if (id === "fmt ") {
      fmt = {
        format: dv.getUint16(p + 8, true),
        channels: dv.getUint16(p + 10, true),
        rate: dv.getUint32(p + 12, true),
        bits: dv.getUint16(p + 22, true),
      };
    } else if (id === "data") {
      const bytes = fmt.bits / 8;
      const n = Math.floor(size / bytes / fmt.channels);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let acc = 0;
        for (let c = 0; c < fmt.channels; c++) {
          const o = p + 8 + (i * fmt.channels + c) * bytes;
          acc += fmt.format === 3 ? dv.getFloat32(o, true) : dv.getInt16(o, true) / 32768;
        }
        out[i] = acc / fmt.channels;
      }
      return { rate: fmt.rate, samples: out };
    }
    p += 8 + size + (size & 1);
  }
  throw new Error(`no data chunk in ${file}`);
}

/**
 * Band-limited integer-factor upsampler (zero-stuff + windowed-sinc low-pass),
 * standing in for the browser's own resampling of a 16 kHz clip to a 48 kHz
 * AudioContext, so the test exercises the detector's 48 kHz input path.
 * (Linear interpolation would tilt the spectrum and bias the score.)
 */
function upsample(x, from, to) {
  const L = to / from;
  if (!Number.isInteger(L)) throw new Error("integer factor only");
  const half = 32 * L;
  const h = new Float32Array(2 * half + 1);
  for (let k = -half; k <= half; k++) {
    const t = k / L;
    const sinc = k === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
    const w = 0.42 + 0.5 * Math.cos((Math.PI * k) / half) + 0.08 * Math.cos((2 * Math.PI * k) / half);
    h[k + half] = sinc * w;
  }
  const y = new Float32Array(x.length * L);
  for (let i = 0; i < y.length; i++) {
    let acc = 0;
    // Only taps landing on non-zero (original) samples contribute.
    for (let k = -half + ((((i + half) % L) + L) % L); k <= half; k += L) {
      const j = i - k;
      if (j >= 0 && j < y.length && j % L === 0) acc += h[k + half] * x[j / L];
    }
    y[i] = acc;
  }
  return y;
}

function score(samples, rate) {
  const det = new WebDetector(rate);
  let frames = 0;
  let alarmFrames = 0;
  let peak = 0;
  const bpfs = [];
  for (let i = 0; i < samples.length; i += 512) {
    const n = det.push(samples.subarray(i, i + 512));
    if (n > 0 && det.spectra().length !== n * 512) throw new Error("spectra length mismatch");
    for (let k = 0; k < n; k++) {
      frames++;
      alarmFrames += det.alarm() ? 1 : 0;
      peak = Math.max(peak, det.confidence());
      if (Number.isFinite(det.bpf_hz())) bpfs.push(det.bpf_hz());
    }
  }
  bpfs.sort((a, b) => a - b);
  det.free();
  return { frames, alarmShare: alarmFrames / Math.max(1, frames), peak, bpf: bpfs[bpfs.length >> 1] ?? NaN };
}

const exDir = path.join(here, "../public/examples");
const manifest = JSON.parse(readFileSync(path.join(exDir, "manifest.json"), "utf8"));
let failed = false;
const check = (ok, msg) => {
  if (!ok) {
    failed = true;
    console.error(`FAIL: ${msg}`);
  }
};

for (const clip of manifest.clips) {
  const { rate, samples } = readWav(path.join(exDir, clip.file));
  for (const r of [rate, 48000]) {
    const x = r === rate ? samples : upsample(samples, rate, r);
    const s = score(x, r);
    console.log(
      `${clip.id.padEnd(12)} @${String(r).padStart(5)} Hz  frames ${String(s.frames).padStart(3)}  ` +
        `peak ${s.peak.toFixed(3)}  alarm ${(100 * s.alarmShare).toFixed(0).padStart(3)}%  ` +
        `bpf ${s.bpf.toFixed(1)} Hz${clip.true_bpf_hz ? ` (truth ${clip.true_bpf_hz})` : ""}`,
    );
    if (clip.class === "drone") check(s.alarmShare > 0.5, `${clip.id} @${r}: drone example should alarm`);
    if (clip.id === "background") check(s.alarmShare === 0, `${clip.id} @${r}: background must not alarm`);
    if (clip.id === "drone-near")
      check(Math.abs(s.bpf - clip.true_bpf_hz) / clip.true_bpf_hz < 0.05, `${clip.id} @${r}: bpf off`);
  }
}

if (failed) process.exit(1);
console.log("smoke OK");
