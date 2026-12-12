import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";

import { CIVIDIS } from "@/lib/cividis";

/** Columns kept on screen: 250 frames at a 32 ms hop is 8 s. */
const COLS = 250;
/** Image rows (log-frequency), stretched to the plot height by CSS. */
const ROWS = 240;
const F_MIN = 50;
const F_MAX = 4000;
const SECONDS = (COLS * 512) / 16000;
/**
 * Level scale: dB above a running noise-floor estimate, over this range. Tying
 * the dark end to the floor (not the peak) keeps broadband noise dark in both
 * themes, so only tones that rise above it turn bright.
 */
const RANGE_DB = 45;
/** Floor estimate: this quantile of a column, minus a small margin. */
const FLOOR_QUANTILE = 0.4;
const FLOOR_MARGIN_DB = 3;
/** Per-frame smoothing of the floor estimate (about 0.5 s at a 32 ms hop). */
const FLOOR_ALPHA = 0.06;
/** Harmonics closer than this to the previous drawn one are skipped (CSS px). */
const COMB_MIN_GAP = 9;
/** Recent stretch over which the harmonic comb is drawn, in columns. */
const COMB_COLS = 60;
const HARMONICS = 12;

/** Plot margins in CSS pixels (left axis labels, bottom time axis). */
const M = { left: 46, right: 46, top: 8, bottom: 22 };
/** Colour bar, drawn in the right margin. */
const BAR = { gap: 8, width: 6 };

export type SpectrogramHandle = {
  push: (spectra: Float32Array, frames: number, bpfHz: number) => void;
  clear: () => void;
};

type Props = { bins: number; binHz: number; className?: string };

const yOf = (f: number) => 1 - Math.log(f / F_MIN) / Math.log(F_MAX / F_MIN);

function readTokens() {
  const s = getComputedStyle(document.documentElement);
  const v = (n: string) => s.getPropertyValue(n).trim();
  return {
    ink: v("--foreground"),
    muted: v("--muted-foreground"),
    border: v("--border"),
    primary: v("--primary"),
    card: v("--card"),
  };
}

export const Spectrogram = forwardRef<SpectrogramHandle, Props>(function Spectrogram({ bins, binHz, className }, ref) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const st = useRef({
    image: new ImageData(COLS, ROWS),
    bpf: new Float32Array(COLS).fill(NaN),
    floor: NaN,
    dirty: true,
    rowBin: new Float32Array(ROWS),
    col: new Float32Array(ROWS),
  });

  // Row -> fractional FFT bin for the log-frequency axis.
  useEffect(() => {
    const rb = st.current.rowBin;
    for (let r = 0; r < ROWS; r++) {
      const f = F_MIN * Math.pow(F_MAX / F_MIN, 1 - (r + 0.5) / ROWS);
      rb[r] = Math.min(f / binHz, bins - 1.001);
    }
  }, [bins, binHz]);

  const clear = () => {
    const s = st.current;
    const d = s.image.data;
    for (let i = 0; i < d.length; i += 4) {
      d[i] = d[i + 1] = d[i + 2] = d[i + 3] = 0;
    }
    s.bpf.fill(NaN);
    s.floor = NaN;
    s.dirty = true;
  };

  useImperativeHandle(ref, () => ({
    clear,
    push(spectra, frames, bpfHz) {
      const s = st.current;
      const d = s.image.data;
      const rowBytes = COLS * 4;
      for (let k = 0; k < frames; k++) {
        const off = k * bins;
        const col = s.col;
        for (let r = 0; r < ROWS; r++) {
          const x = s.rowBin[r];
          const i = Math.floor(x);
          const t = x - i;
          col[r] = spectra[off + i] * (1 - t) + spectra[off + i + 1] * t;
        }
        // Running noise floor: a low quantile of the column, smoothed.
        const q = Float32Array.from(col).sort()[Math.floor(FLOOR_QUANTILE * (ROWS - 1))] - FLOOR_MARGIN_DB;
        s.floor = Number.isFinite(s.floor) ? s.floor + FLOOR_ALPHA * (q - s.floor) : q;
        const lo = s.floor;
        for (let r = 0; r < ROWS; r++) {
          const row = r * rowBytes;
          d.copyWithin(row, row + 4, row + rowBytes);
          const db = col[r];
          const c = Math.max(0, Math.min(255, Math.round(((db - lo) / RANGE_DB) * 255))) * 3;
          const p = row + rowBytes - 4;
          d[p] = CIVIDIS[c];
          d[p + 1] = CIVIDIS[c + 1];
          d[p + 2] = CIVIDIS[c + 2];
          d[p + 3] = 255;
        }
        s.bpf.copyWithin(0, 1);
        s.bpf[COLS - 1] = bpfHz;
      }
      s.dirty = true;
    },
  }));

  useEffect(() => {
    clear();
    const img = imgRef.current!;
    const ov = overlayRef.current!;
    const wrap = wrapRef.current!;
    img.width = COLS;
    img.height = ROWS;
    const ictx = img.getContext("2d")!;
    const octx = ov.getContext("2d")!;
    let tokens = readTokens();
    let raf = 0;
    let lastTokens = performance.now();

    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      ov.width = Math.round(wrap.clientWidth * dpr);
      ov.height = Math.round(wrap.clientHeight * dpr);
      st.current.dirty = true;
    };
    const ro = new ResizeObserver(resize);
    ro.observe(wrap);
    resize();

    const draw = (now: number) => {
      raf = requestAnimationFrame(draw);
      if (now - lastTokens > 500) {
        tokens = readTokens();
        lastTokens = now;
        st.current.dirty = true;
      }
      const s = st.current;
      if (!s.dirty) return;
      s.dirty = false;
      ictx.putImageData(s.image, 0, 0);

      const dpr = window.devicePixelRatio || 1;
      const W = ov.width / dpr;
      const H = ov.height / dpr;
      const pw = W - M.left - M.right;
      const ph = H - M.top - M.bottom;
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);
      octx.clearRect(0, 0, W, H);
      const X = (col: number) => M.left + ((col + 0.5) / COLS) * pw;
      const Y = (f: number) => M.top + yOf(f) * ph;

      // Axes: frequency ticks (log) and time ticks.
      octx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
      octx.fillStyle = tokens.muted;
      octx.strokeStyle = tokens.border;
      octx.lineWidth = 1;
      octx.textAlign = "right";
      octx.textBaseline = "middle";
      for (const [f, label] of [
        [50, "50"],
        [100, "100"],
        [200, "200"],
        [500, "500"],
        [1000, "1k"],
        [2000, "2k"],
        [4000, "4k"],
      ] as const) {
        const y = Y(f);
        octx.fillText(label, M.left - 8, y);
        octx.beginPath();
        octx.moveTo(M.left - 4, Math.round(y) + 0.5);
        octx.lineTo(M.left, Math.round(y) + 0.5);
        octx.stroke();
      }
      octx.save();
      octx.translate(10, M.top + ph / 2);
      octx.rotate(-Math.PI / 2);
      octx.textAlign = "center";
      octx.fillText("Hz", 0, 0);
      octx.restore();
      octx.textAlign = "center";
      octx.textBaseline = "top";
      // Narrow plots (phones) get a tick every 4 s instead of every 2 s.
      const step = pw < 320 ? 4 : 2;
      for (let sec = 0; sec <= SECONDS; sec += step) {
        const x = M.left + pw * (1 - sec / SECONDS);
        octx.fillText(
          sec === 0 ? "now" : `-${sec} s`,
          Math.max(M.left + 12, Math.min(x, W - M.right - 10)),
          M.top + ph + 6,
        );
        octx.beginPath();
        octx.moveTo(Math.round(x) + 0.5, M.top + ph);
        octx.lineTo(Math.round(x) + 0.5, M.top + ph + 4);
        octx.stroke();
      }
      octx.strokeRect(M.left + 0.5, M.top + 0.5, pw - 1, ph - 1);

      // Colour bar: dB above the noise floor, bright = loud.
      const bx = M.left + pw + BAR.gap;
      for (let y = 0; y < ph; y++) {
        const c = Math.round((1 - y / Math.max(1, ph - 1)) * 255) * 3;
        octx.fillStyle = `rgb(${CIVIDIS[c]},${CIVIDIS[c + 1]},${CIVIDIS[c + 2]})`;
        octx.fillRect(bx, M.top + y, BAR.width, 1);
      }
      octx.strokeRect(bx + 0.5, M.top + 0.5, BAR.width - 1, ph - 1);
      octx.fillStyle = tokens.muted;
      octx.textAlign = "left";
      octx.textBaseline = "middle";
      for (const db of [0, 15, 30, 45]) {
        octx.fillText(String(db), bx + BAR.width + 4, M.top + (1 - db / RANGE_DB) * ph);
      }
      octx.textBaseline = "top";
      octx.fillText("dB", bx, M.top + ph + 6);

      // Blade-pass track over the visible history.
      octx.save();
      octx.beginPath();
      octx.rect(M.left, M.top, pw, ph);
      octx.clip();
      octx.fillStyle = tokens.primary;
      for (let c = 0; c < COLS; c++) {
        const f = s.bpf[c];
        if (Number.isFinite(f)) {
          octx.fillRect(X(c) - 1.25, Y(f) - 1.25, 2.5, 2.5);
        }
      }

      // Harmonic comb of the current estimate over the most recent stretch.
      const f0 = s.bpf[COLS - 1];
      if (Number.isFinite(f0)) {
        const x0 = X(COLS - COMB_COLS);
        const x1 = M.left + pw;
        // The fundamental, then each harmonic that stays visibly apart from the
        // last drawn line on the log axis (high harmonics crowd together).
        const lines: { y: number; fundamental: boolean }[] = [{ y: Y(f0), fundamental: true }];
        for (let k = 2; k <= HARMONICS && f0 * k <= F_MAX; k++) {
          const y = Y(f0 * k);
          if (lines[lines.length - 1].y - y >= COMB_MIN_GAP) lines.push({ y, fundamental: false });
        }
        for (let j = lines.length - 1; j >= 0; j--) {
          const k = lines[j].fundamental ? 1 : 2;
          const y = Math.round(lines[j].y) + 0.5;
          // A faint paper-coloured halo keeps the ink line readable over both
          // the dark and the bright end of the colormap.
          octx.globalAlpha = 0.45;
          octx.strokeStyle = tokens.card;
          octx.lineWidth = k === 1 ? 4 : 3;
          octx.beginPath();
          octx.moveTo(x0, y);
          octx.lineTo(x1, y);
          octx.stroke();
          octx.globalAlpha = k === 1 ? 1 : 0.6;
          octx.strokeStyle = k === 1 ? tokens.primary : tokens.ink;
          octx.lineWidth = k === 1 ? 2 : 1;
          octx.beginPath();
          octx.moveTo(x0, y);
          octx.lineTo(x1, y);
          octx.stroke();
        }
        octx.globalAlpha = 1;
        // Label chip for the fundamental.
        const label = `f0 ${f0.toFixed(0)} Hz`;
        octx.font = '500 11px "IBM Plex Mono", ui-monospace, monospace';
        const tw = octx.measureText(label).width;
        // Below the line when there is room, otherwise above it.
        const below = Y(f0) + 12;
        const ly = below <= M.top + ph - 10 ? below : Math.max(M.top + 10, Y(f0) - 12);
        const lx = x0 - tw - 14;
        octx.fillStyle = tokens.card;
        octx.globalAlpha = 0.92;
        octx.fillRect(lx, ly - 8, tw + 10, 16);
        octx.globalAlpha = 1;
        octx.strokeStyle = tokens.primary;
        octx.lineWidth = 1;
        octx.strokeRect(lx + 0.5, ly - 7.5, tw + 9, 15);
        octx.fillStyle = tokens.primary;
        octx.textAlign = "left";
        octx.textBaseline = "middle";
        octx.fillText(label, lx + 5, ly + 0.5);
      }
      octx.restore();
    };
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
  }, []);

  return (
    <div ref={wrapRef} className={className} style={{ position: "relative" }}>
      <canvas
        ref={imgRef}
        aria-hidden
        className="rounded-sm bg-muted"
        style={{
          position: "absolute",
          left: M.left,
          right: M.right,
          top: M.top,
          bottom: M.bottom,
          width: `calc(100% - ${M.left + M.right}px)`,
          height: `calc(100% - ${M.top + M.bottom}px)`,
        }}
      />
      <canvas
        ref={overlayRef}
        role="img"
        aria-label="Scrolling spectrogram, 50 Hz to 4 kHz on a log axis, last 8 seconds, with the estimated blade-pass fundamental and its harmonics"
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
      />
    </div>
  );
});
