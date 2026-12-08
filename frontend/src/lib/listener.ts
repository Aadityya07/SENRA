// Audio Input Manager + Speech Recognition + prosody (speech emotion cues).
//
// * Speech-to-text: the browser's continuous speech recognition (Chrome / Edge).
//   It is trained on speech, so keyboard clicks, coughs, fans and doors rarely
//   produce words — the first layer of noise robustness.
// * A parallel microphone stream gives a level meter and prosody. A short
//   utterance is also sent to SENRA's local backend for speech emotion analysis.
//   The backend does not save the audio.
// * End of turn: the user is "done" after a pause with no new words
//   (END_OF_TURN_MS), so a brief hesitation does not cut them off.

import type { SpeechCue } from './api'

type Alt = { transcript: string; confidence: number }
type Result = { isFinal: boolean; length: number; 0: Alt }
type Recognition = {
  continuous: boolean; interimResults: boolean; lang: string; maxAlternatives: number
  onresult: ((e: { resultIndex: number; results: ArrayLike<Result> }) => void) | null
  onerror: ((e: { error: string }) => void) | null
  onend: (() => void) | null
  start: () => void; stop: () => void; abort: () => void
}

export function speechRecognitionSupported() {
  const w = window as unknown as Record<string, unknown>
  return Boolean(w.SpeechRecognition ?? w.webkitSpeechRecognition)
}

function makeRecognition(): Recognition | null {
  const w = window as unknown as { SpeechRecognition?: new () => Recognition; webkitSpeechRecognition?: new () => Recognition }
  const C = w.SpeechRecognition ?? w.webkitSpeechRecognition
  return C ? new C() : null
}

const END_OF_TURN_MS = 700
const log = (...a: unknown[]) => console.debug('[senra:listen]', ...a)

export type AudioDiagnostics = {
  active: boolean
  speaking: boolean
  level: number
  db: number
  pitchHz: number | null
  recognition: 'active' | 'unsupported' | 'error' | 'idle'
  error: string | null
}

export type ListenerHandlers = {
  /** Every recognition update with the whole utterance so far. */
  onSpeech?: (text: string, final: boolean) => void
  /** The user finished a turn. */
  onTurn?: (text: string, prosody: SpeechCue | null, audio: Blob | null) => void
  onError?: (message: string) => void
  onActive?: (active: boolean) => void
  onLevel?: (level: number) => void
  onDiagnostics?: (diag: AudioDiagnostics) => void
}

export class VoiceListener {
  private rec: Recognition | null = null
  private stream: MediaStream | null = null
  private ctx: AudioContext | null = null
  private analyser: AnalyserNode | null = null
  private buf = new Float32Array(2048)
  private meter = 0
  private active = false
  private finals: string[] = []
  private interim = ''
  private timer: number | undefined
  private sampler: number | undefined
  // prosody accumulators for the current utterance
  private noise = 0.004
  private voiced: number[] = []
  private pitches: number[] = []
  private baselineDb: number | null = null
  private lastLevelReport = 0
  private lastPitchHz: number | null = null
  private lastSpeaking = false
  private recognitionState: AudioDiagnostics['recognition'] = 'idle'
  private lastError: string | null = null
  private audioFrames: Float32Array[] = []
  private capture: AudioWorkletNode | null = null

  private h: ListenerHandlers

  constructor(handlers: ListenerHandlers) { this.h = handlers }

  get running() { return this.active }

  async start() {
    if (this.active) return
    const rec = makeRecognition()
    if (!rec) {
      this.recognitionState = 'unsupported'
      this.lastError = 'Voice input needs Chrome or Edge.'
      this.h.onError?.(this.lastError)
      this.emitDiag(0, -60)
      return
    }
    this.active = true
    this.lastError = null
    this.recognitionState = 'active'
    this.h.onActive?.(true)
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      })
      if (!this.active) { this.stream.getTracks().forEach((t) => t.stop()); return }
      this.ctx = new AudioContext()
      const src = this.ctx.createMediaStreamSource(this.stream)
      this.analyser = this.ctx.createAnalyser()
      this.analyser.fftSize = 2048
      src.connect(this.analyser)
      // Capture for the trained speech model independently of the UI timer.
      // If worklets are unavailable, voice input and prosody still work.
      try {
        const ctx = this.ctx
        await ctx.audioWorklet.addModule('/audio-capture.js')
        if (!this.active || this.ctx !== ctx) return
        this.capture = new AudioWorkletNode(ctx, 'senra-capture')
        this.capture.port.onmessage = (event: MessageEvent<Float32Array>) => {
          if (!this.active) return
          this.audioFrames.push(event.data)
          const maxFrames = Math.floor(ctx.sampleRate * 10 / 2048)
          if (this.audioFrames.length > maxFrames) this.audioFrames.shift()
        }
        src.connect(this.capture)
        // The worklet emits silence; connecting it keeps processing active.
        this.capture.connect(ctx.destination)
      } catch { /* prosody fallback */ }
      this.sampler = window.setInterval(() => this.sample(), 50)
    } catch (e) {
      const name = e instanceof DOMException ? e.name : ''
      this.h.onError?.(name === 'NotAllowedError' ? 'Microphone permission was denied. Allow it in the address bar to talk with SENRA.'
        : name === 'NotFoundError' ? 'No microphone was found.' : 'The microphone could not start.')
      this.stop()
      return
    }
    this.rec = rec
    rec.lang = navigator.language || 'en-US'
    rec.continuous = true
    rec.interimResults = true
    rec.maxAlternatives = 1
    rec.onresult = (e) => {
      let interim = ''
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i]
        const t = r[0].transcript.trim()
        if (!t) continue
        if (r.isFinal) this.finals.push(t)
        else interim += (interim ? ' ' : '') + t
      }
      this.interim = interim
      const text = this.text()
      if (!text) return
      this.h.onSpeech?.(text, !interim)
      this.armTurnEnd()
    }
    rec.onerror = (e) => {
      if (e.error === 'no-speech' || e.error === 'aborted') return
      log('recognition error', e.error)
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
        this.recognitionState = 'error'
        this.lastError = 'Speech recognition is blocked in this browser.'
        this.h.onError?.(this.lastError)
        this.stop()
      } else if (e.error === 'network') {
        this.recognitionState = 'error'
        this.lastError = 'Speech recognition lost connection — retrying…'
        this.h.onError?.(this.lastError)
      }
    }
    // Chrome ends continuous recognition after long silences; silence is fine,
    // the user may just be thinking — quietly start again.
    rec.onend = () => { if (this.active && this.rec === rec) window.setTimeout(() => { try { rec.start() } catch { /* already started */ } }, 250) }
    try { rec.start() } catch { /* already started */ }
  }

  stop() {
    this.active = false
    window.clearTimeout(this.timer)
    window.clearInterval(this.sampler)
    const rec = this.rec
    this.rec = null
    try { rec?.abort() } catch { /* not running */ }
    this.stream?.getTracks().forEach((t) => t.stop())
    this.stream = null
    this.capture?.disconnect()
    if (this.capture) this.capture.port.onmessage = null
    this.capture = null
    void this.ctx?.close()
    this.ctx = null
    this.analyser = null
    this.meter = 0
    this.lastSpeaking = false
    this.lastPitchHz = null
    this.recognitionState = 'idle'
    this.h.onLevel?.(0)
    this.emitDiag(0, -60)
    this.reset()
    this.h.onActive?.(false)
  }

  private emitDiag(level: number, db: number) {
    this.h.onDiagnostics?.({
      active: this.active,
      speaking: this.lastSpeaking,
      level,
      db: Math.round(db),
      pitchHz: this.lastPitchHz ? Math.round(this.lastPitchHz) : null,
      recognition: this.recognitionState,
      error: this.lastError,
    })
  }

  /** Forget the utterance in progress (e.g. it was SENRA's own echo). */
  reset() {
    window.clearTimeout(this.timer)
    this.finals = []
    this.interim = ''
    this.voiced = []
    this.pitches = []
    this.audioFrames = []
  }

  /** Microphone loudness 0..1 for the listening animation. */
  level() { return this.meter }

  private text() { return [...this.finals, this.interim].join(' ').replace(/\s+/g, ' ').trim() }

  private armTurnEnd(extra = 0) {
    window.clearTimeout(this.timer)
    this.timer = window.setTimeout(() => {
      // Still waiting for the recogniser to finalise: give it one more moment.
      if (this.interim && extra === 0) { this.armTurnEnd(320); return }
      const text = this.text()
      const prosody = this.prosody(text)
      const audio = text ? this.utteranceAudio() : null
      this.reset()
      if (text) this.h.onTurn?.(text, prosody, audio)
    }, END_OF_TURN_MS + extra)
  }

  private sample() {
    const a = this.analyser
    if (!a || !this.ctx) return
    a.getFloatTimeDomainData(this.buf)
    let sum = 0
    for (let i = 0; i < this.buf.length; i++) sum += this.buf[i] * this.buf[i]
    const rms = Math.sqrt(sum / this.buf.length)
    const db = 20 * Math.log10(rms + 1e-6)
    this.meter = 0.6 * this.meter + 0.4 * Math.min(1, rms * 9)
    const speaking = rms > Math.max(0.012, this.noise * 3)
    this.lastSpeaking = speaking
    if (speaking) {
      this.voiced.push(rms)
      const f0 = pitch(this.buf, this.ctx.sampleRate)
      if (f0) { this.pitches.push(f0); this.lastPitchHz = f0 }
    } else {
      this.noise = 0.98 * this.noise + 0.02 * rms
    }
    if (performance.now() - this.lastLevelReport >= 180) {
      this.lastLevelReport = performance.now()
      this.h.onLevel?.(this.meter)
      this.emitDiag(this.meter, db)
    }
  }

  private utteranceAudio(): Blob | null {
    if (!this.ctx || this.audioFrames.length < 8) return null
    const input = new Float32Array(this.audioFrames.length * this.buf.length)
    this.audioFrames.forEach((frame, i) => input.set(frame, i * frame.length))
    const ratio = this.ctx.sampleRate / 16000
    const count = Math.min(160000, Math.floor(input.length / ratio))
    if (count < 4000) return null
    const bytes = new ArrayBuffer(44 + count * 2)
    const view = new DataView(bytes)
    const ascii = (offset: number, value: string) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)) }
    ascii(0, 'RIFF'); view.setUint32(4, bytes.byteLength - 8, true); ascii(8, 'WAVE')
    ascii(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true)
    view.setUint16(22, 1, true); view.setUint32(24, 16000, true); view.setUint32(28, 32000, true)
    view.setUint16(32, 2, true); view.setUint16(34, 16, true)
    ascii(36, 'data'); view.setUint32(40, count * 2, true)
    for (let i = 0; i < count; i++) {
      const start = Math.floor(i * ratio), end = Math.max(start + 1, Math.floor((i + 1) * ratio))
      let sum = 0
      for (let j = start; j < end && j < input.length; j++) sum += input[j]
      const sample = Math.max(-1, Math.min(1, sum / (end - start)))
      view.setInt16(44 + i * 2, Math.round(sample * 32767), true)
    }
    return new Blob([bytes], { type: 'audio/wav' })
  }

  /** Arousal estimate from loudness (vs the user's own baseline), pitch movement and pace. */
  private prosody(text: string): SpeechCue | null {
    const seconds = this.voiced.length * 0.05
    if (seconds < 0.6) return null
    const db = 20 * Math.log10(this.voiced.reduce((s, v) => s + v, 0) / this.voiced.length + 1e-6)
    if (this.baselineDb == null) this.baselineDb = db
    const eRel = clamp((db - this.baselineDb) / 10, -1, 1)
    this.baselineDb = 0.8 * this.baselineDb + 0.2 * db
    let pRel = 0
    if (this.pitches.length > 5) {
      const mean = this.pitches.reduce((s, v) => s + v, 0) / this.pitches.length
      const sd = Math.sqrt(this.pitches.reduce((s, v) => s + (v - mean) ** 2, 0) / this.pitches.length)
      pRel = clamp((sd / mean - 0.12) / 0.1, -1, 1)
    }
    const wps = text.split(/\s+/).length / seconds
    const rRel = clamp((wps - 2.6) / 1.4, -1, 1)
    const arousal = clamp(0.5 + 0.2 * eRel + 0.15 * pRel + 0.15 * rRel, 0, 1)
    const confidence = Math.min(0.6, seconds / 4) * (this.pitches.length > 5 ? 1 : 0.6)
    const label = arousal < 0.38 ? 'subdued' : arousal > 0.62 ? 'animated' : 'steady'
    log('prosody', { seconds: seconds.toFixed(1), db: db.toFixed(1), wps: wps.toFixed(1), arousal: arousal.toFixed(2), label })
    return { arousal: +arousal.toFixed(3), confidence: +confidence.toFixed(3), label }
  }
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** Fundamental frequency by autocorrelation, limited to the human voice range. */
function pitch(buf: Float32Array, rate: number): number | null {
  const minLag = Math.floor(rate / 400), maxLag = Math.floor(rate / 75)
  let best = 0, bestLag = 0
  let energy = 0
  for (let i = 0; i < buf.length; i++) energy += buf[i] * buf[i]
  if (energy < 1e-4) return null
  for (let lag = minLag; lag <= maxLag; lag++) {
    let c = 0
    for (let i = 0; i + lag < buf.length; i++) c += buf[i] * buf[i + lag]
    if (c > best) { best = c; bestLag = lag }
  }
  return best / energy > 0.45 && bestLag ? rate / bestLag : null
}
