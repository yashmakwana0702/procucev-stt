/**
 * Emits ~100 ms 16 kHz mono PCM16 LE frames from whatever the AudioContext delivers.
 *
 * The caller deliberately uses the browser's NATIVE AudioContext sample rate (see app.js
 * for why: requesting a custom rate silently fails to resample a live mic source on at
 * least one browser/OS combo here, which inflates the audio's duration 3x and scrambles it
 * beyond recognition). So this worklet always does its own resampling: a low-pass biquad
 * (cutoff just under the 8 kHz target Nyquist) before decimating -- naive sample-skipping
 * with no filtering would alias 8-24 kHz content into the speech band. `passthrough` only
 * applies on the rare device whose native rate already happens to be exactly 16 kHz.
 */
class PcmWorklet extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    // `sampleRate` is an AudioWorkletGlobalScope global: the ACTUAL context rate in effect.
    this.passthrough = sampleRate === this.targetRate;
    this.ratio = sampleRate / this.targetRate;
    this.frameSamples = Math.round(this.targetRate * 0.1); // 100 ms @ 16 kHz
    this.buffer = [];
    this.resampleAcc = 0;

    if (!this.passthrough) {
      this._initLowpass(7500);
    }
  }

  _initLowpass(cutoffHz) {
    // RBJ cookbook low-pass biquad.
    const q = Math.SQRT1_2;
    const omega = (2 * Math.PI * cutoffHz) / sampleRate;
    const alpha = Math.sin(omega) / (2 * q);
    const cosw = Math.cos(omega);
    const a0 = 1 + alpha;
    this.lp = {
      b0: (1 - cosw) / 2 / a0,
      b1: (1 - cosw) / a0,
      b2: (1 - cosw) / 2 / a0,
      a1: (-2 * cosw) / a0,
      a2: (1 - alpha) / a0,
      z1: 0,
      z2: 0,
    };
  }

  _lowpass(x) {
    const c = this.lp;
    const y = c.b0 * x + c.z1;
    c.z1 = c.b1 * x - c.a1 * y + c.z2;
    c.z2 = c.b2 * x - c.a2 * y;
    return y;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];

    if (this.passthrough) {
      for (let i = 0; i < channel.length; i += 1) this.buffer.push(channel[i]);
    } else {
      for (let i = 0; i < channel.length; i += 1) {
        const filtered = this._lowpass(channel[i]);
        this.resampleAcc += 1;
        if (this.resampleAcc >= this.ratio) {
          this.resampleAcc -= this.ratio;
          this.buffer.push(filtered);
        }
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
