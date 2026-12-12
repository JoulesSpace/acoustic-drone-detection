// AudioWorklet capture: forwards mono input to the main thread in 512-sample
// blocks. The node is configured with channelCount 1 / "explicit", so the
// browser has already down-mixed to mono. Resampling to 16 kHz happens in the
// Rust/wasm detector, not here.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(512);
    this.fill = 0;
  }

  process(inputs) {
    const input = inputs[0];
    const ch = input && input[0];
    if (ch) {
      let i = 0;
      while (i < ch.length) {
        const n = Math.min(ch.length - i, this.block.length - this.fill);
        this.block.set(ch.subarray(i, i + n), this.fill);
        this.fill += n;
        i += n;
        if (this.fill === this.block.length) {
          this.port.postMessage(this.block, [this.block.buffer]);
          this.block = new Float32Array(512);
          this.fill = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("capture", CaptureProcessor);
