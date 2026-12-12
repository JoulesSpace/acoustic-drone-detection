// Cividis colormap (Nunez, Anderton and Renslow 2018): perceptually uniform and
// readable with colour-vision deficiency. Eleven anchors, linearly
// interpolated into a 256-entry RGB lookup table.
const ANCHORS = [
  "#00204d",
  "#00306f",
  "#2a406c",
  "#48526b",
  "#5e626e",
  "#727374",
  "#878479",
  "#9f9677",
  "#bbaa70",
  "#d9c063",
  "#ffea46",
];

function hex(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** 256 x RGB, flattened. */
export const CIVIDIS: Uint8ClampedArray = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  const stops = ANCHORS.map(hex);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (stops.length - 1);
    const k = Math.min(Math.floor(x), stops.length - 2);
    const t = x - k;
    for (let c = 0; c < 3; c++) {
      lut[i * 3 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * t;
    }
  }
  return lut;
})();
