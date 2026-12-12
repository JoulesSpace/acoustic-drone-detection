// Audio engine: AudioContext + AudioWorklet capture -> wasm detector.
//
// Sources feed the "capture" worklet, which posts 512-sample mono blocks to the
// main thread; each block goes straight into the Rust detector. Two graphs:
//
// * microphone: an AudioContext at the device rate (44.1/48 kHz); the Rust
//   detector resamples to 16 kHz.
// * examples: an AudioContext at 16 kHz, so the 16 kHz clips are decoded and
//   analysed without any browser resampling, bit-for-bit like the headless
//   smoke test. (Browsers resample decoded audio with their own filters, which
//   would slightly tilt the spectrum the detector sees.)
//
// Nothing is sent anywhere: the only fetches are the page's own example files.
import init, { WebDetector, bin_hz, spectrum_bins } from "@/wasm/drone_wasm.js";

export type DetectorState = {
  confidence: number;
  alarm: boolean;
  bpfHz: number;
  thresholdOn: number;
  thresholdOff: number;
};

export type FramesListener = (spectra: Float32Array, frames: number, state: DetectorState) => void;

export type Source = { kind: "idle" } | { kind: "mic" } | { kind: "example"; id: string };

type Graph = { ctx: AudioContext; node: AudioWorkletNode; det: WebDetector };

/** Which part failed, so the page can say what to do about it. */
export type EngineErrorKind = "wasm" | "worklet";

export class EngineError extends Error {
  constructor(
    readonly kind: EngineErrorKind,
    cause: unknown,
  ) {
    super(cause instanceof Error ? cause.message : String(cause));
  }
}

/** Below this peak level (dBFS, 50 Hz-8 kHz) a frame counts as silence. */
const SILENCE_DBFS = -90;

const EXAMPLE_RATE = 16000;

export class Engine {
  bins = 512;
  binHz = 15.625;
  private wasm?: Promise<unknown>;
  private graphs = new Map<string, Promise<Graph>>();
  private active?: Graph;
  private stream?: MediaStream;
  private input?: AudioNode;
  private player?: AudioBufferSourceNode;
  private buffers = new Map<string, AudioBuffer>();
  micRate?: number;
  /** performance.now() of the last frame with any sound in it. */
  lastSignalAt = 0;
  /** performance.now() when the current source started. */
  startedAt = 0;

  constructor(
    private onFrames: FramesListener,
    private onSourceEnded: () => void,
  ) {}

  /** Lazily build a capture graph (must follow a user gesture). */
  private graph(key: "mic" | "example"): Promise<Graph> {
    let g = this.graphs.get(key);
    if (!g) {
      g = (async () => {
        this.wasm ??= init().then(
          () => {
            this.bins = spectrum_bins();
            this.binHz = bin_hz();
          },
          (e) => {
            this.wasm = undefined;
            throw new EngineError("wasm", e);
          },
        );
        await this.wasm;
        const ctx =
          key === "example"
            ? new AudioContext({ sampleRate: EXAMPLE_RATE })
            : new AudioContext({ latencyHint: "interactive" });
        try {
          await ctx.audioWorklet.addModule(`${import.meta.env.BASE_URL}capture-worklet.js`);
        } catch (e) {
          void ctx.close();
          throw new EngineError("worklet", e);
        }
        const node = new AudioWorkletNode(ctx, "capture", {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
          channelCountMode: "explicit",
          channelInterpretation: "speakers",
        });
        // Keep the worklet pulled by the graph without making it audible.
        const sink = ctx.createGain();
        sink.gain.value = 0;
        node.connect(sink).connect(ctx.destination);
        const graph: Graph = { ctx, node, det: new WebDetector(ctx.sampleRate) };
        node.port.onmessage = (e: MessageEvent<Float32Array>) => this.handle(graph, e.data);
        return graph;
      })();
      // A failed build is not cached, so "Try again" really retries.
      g.catch(() => this.graphs.delete(key));
      this.graphs.set(key, g);
    }
    return g;
  }

  private handle(graph: Graph, block: Float32Array) {
    if (graph !== this.active || !this.input) return;
    const n = graph.det.push(block);
    if (n > 0) {
      const spectra = graph.det.spectra();
      let peak = -200;
      for (let i = 3; i < spectra.length; i++) if (spectra[i] > peak) peak = spectra[i];
      if (peak > SILENCE_DBFS) this.lastSignalAt = performance.now();
      this.onFrames(spectra, n, this.state());
    }
  }

  state(): DetectorState {
    const det = this.active?.det;
    if (!det) return { confidence: 0, alarm: false, bpfHz: NaN, thresholdOn: 0.6, thresholdOff: 0.45 };
    return {
      confidence: det.confidence(),
      alarm: det.alarm(),
      bpfHz: det.bpf_hz(),
      thresholdOn: det.threshold_on(),
      thresholdOff: det.threshold_off(),
    };
  }

  async startMic(): Promise<void> {
    const g = await this.graph("mic");
    this.stop();
    // Raw signal: echo cancellation, noise suppression and AGC are tuned for
    // speech and would remove or pump exactly the steady tones we look for.
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
    await g.ctx.resume();
    this.micRate = g.ctx.sampleRate;
    const src = g.ctx.createMediaStreamSource(stream);
    src.connect(g.node);
    g.det.reset();
    this.stream = stream;
    this.active = g;
    this.input = src;
    this.startedAt = this.lastSignalAt = performance.now();
  }

  async playExample(id: string, url: string): Promise<void> {
    const g = await this.graph("example");
    this.stop();
    await g.ctx.resume();
    let buf = this.buffers.get(id);
    if (!buf) {
      const bytes = await (await fetch(url)).arrayBuffer();
      buf = await g.ctx.decodeAudioData(bytes);
      this.buffers.set(id, buf);
    }
    const src = g.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(g.node);
    src.connect(g.ctx.destination);
    src.onended = () => {
      if (this.player === src) {
        this.stop();
        this.onSourceEnded();
      }
    };
    g.det.reset();
    this.player = src;
    this.active = g;
    this.input = src;
    this.startedAt = this.lastSignalAt = performance.now();
    src.start();
  }

  stop() {
    if (this.player) {
      const p = this.player;
      this.player = undefined;
      try {
        p.stop();
      } catch {
        /* already stopped */
      }
    }
    this.input?.disconnect();
    this.input = undefined;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = undefined;
  }
}
