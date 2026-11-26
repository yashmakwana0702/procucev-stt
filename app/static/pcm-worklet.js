/**
 * Downsamples the mic's native sample rate to 16 kHz mono and emits ~100 ms PCM16 LE frames.
 */
class PcmWorklet extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate; // `sampleRate` is an AudioWorkletGlobalScope global
    this.frameSamples = Math.round(this.targetRate * 0.1); // 100 ms @ 16 kHz
    this.buffer = [];
    this.resampleAcc = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];

    for (let i = 0; i < channel.length; i += 1) {
      this.resampleAcc += 1;
      if (this.resampleAcc >= this.ratio) {
        this.resampleAcc -= this.ratio;
        this.buffer.push(channel[i]);
      }
    }

    while (this.buffer.length >= this.frameSamples) {
      const chunk = this.buffer.splice(0, this.frameSamples);
      const pcm16 = new Int16Array(chunk.length);
      for (let i = 0; i < chunk.length; i += 1) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      this.port.postMessage(pcm16.buffer, [pcm16.buffer]);
    }
    return true;
  }
}

registerProcessor("pcm-worklet", PcmWorklet);
