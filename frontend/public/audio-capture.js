// Contiguous PCM capture: analyser snapshots omit samples between UI ticks.
class SenraCapture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.frame = new Float32Array(2048)
    this.used = 0
  }
  process(inputs) {
    const input = inputs[0]?.[0]
    if (input) {
      for (const sample of input) {
        this.frame[this.used++] = sample
        if (this.used === this.frame.length) {
          this.port.postMessage(this.frame, [this.frame.buffer])
          this.frame = new Float32Array(2048)
          this.used = 0
        }
      }
    }
    return true
  }
}
registerProcessor('senra-capture', SenraCapture)
