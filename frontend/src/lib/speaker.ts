// Audio Playback Manager — SENRA's voice output.
//
// Text arrives as a token stream. It is cut into sentences, each sentence is
// synthesized by the backend neural voice (/api/tts) as soon as it is complete,
// and clips play back-to-back, so SENRA starts talking after the first sentence
// instead of after the whole reply. Playback runs through Web Audio so the orb
// can follow the real loudness of the voice, and so the voice can duck while
// the user starts to speak.
//
// It also remembers exactly what has been played: when the user interrupts,
// only the part they actually heard is kept in the conversation.

import { synthesize } from './api'

export type VoiceStyle = { rate: number; pitch?: number; pause_ms?: number; energy?: number }
export type SpeakerState = 'idle' | 'speaking'

type Clip = { text: string; audio: Promise<AudioBuffer | null> }

const log = (...a: unknown[]) => console.debug('[senra:voice]', ...a)

/** Sentence boundary: terminal punctuation (plus closing quotes) and whitespace, or a line break. */
const BOUNDARY = /[.!?…]+["'”’)\]]*\s+|\n+/g
/** Natural clause break for fast first-chunk synthesis. */
const CLAUSE = /(?:[,;:]\s+|(?:\s+—\s+|\.\.\.\s+))/g
const TRAILING_OFFER = /^(?:(?:does that (?:make sense|help)\??|would you like (?:me )?to (?:elaborate|go deeper|explore|dive|hear more|know more)[^?]*\?|do you want me to (?:elaborate|go deeper|explain more)[^?]*\?|let me know if you(?:'d like| want| need| have any)[^.!?]*[.!])\s*)+$/i

function clipStyle(text: string, base: VoiceStyle): Record<string, number> {
  const s: Record<string, number> = {
    rate: base.rate ?? 1,
    pitch: base.pitch ?? 0,
    pause_ms: base.pause_ms ?? 200,
    energy: base.energy ?? 0.6,
  }
  const t = text.trim()
  if (/^(?:oh|wait|haha|hehe|seriously)\b/i.test(t) || t.endsWith('!')) {
    s.rate = Math.min(1.18, s.rate + 0.03)
    s.pitch = Math.min(0.2, s.pitch + 0.03)
    s.energy = Math.min(1, s.energy + 0.05)
  } else if (/\.\.\.|…/.test(t) || /^(?:hey|hmm+|um+|i'm sorry|it's okay)\b/i.test(t)) {
    s.rate = Math.max(0.78, s.rate - 0.03)
    s.pitch = Math.max(-0.2, s.pitch - 0.02)
    s.energy = Math.max(0.25, s.energy - 0.04)
  }
  return s
}

export class Speaker {
  voice: string | undefined
  onState?: (s: SpeakerState) => void
  onFirstAudio?: () => void

  private ctx: AudioContext | null = null
  private gain: GainNode | null = null
  private analyser: AnalyserNode | null = null
  private samples = new Float32Array(1024)
  private style: VoiceStyle = { rate: 1 }
  private generation = 0
  private buffer = ''
  private queue: Clip[] = []
  private ended = true
  private current: { text: string; source: AudioBufferSourceNode | null; started: number; duration: number; fallback: boolean } | null = null
  private played: string[] = []
  private all: string[] = []
  private state: SpeakerState = 'idle'
  private firstAudioSent = false
  private aborter = new AbortController()

  /** Must run inside a user gesture (click / key) once, so the browser allows audio. */
  unlock() {
    if (!this.ctx) {
      const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      this.ctx = new Ctx()
      this.gain = this.ctx.createGain()
      this.analyser = this.ctx.createAnalyser()
      this.analyser.fftSize = 1024
      this.gain.connect(this.analyser)
      this.analyser.connect(this.ctx.destination)
    }
    if (this.ctx.state === 'suspended') void this.ctx.resume()
  }

  get speaking() { return this.state === 'speaking' }
  /** True from begin() until the last clip has finished. */
  get active() { return !this.ended || this.queue.length > 0 || this.current != null }

  /** Start a new spoken reply. Anything still playing is cut. */
  begin(style?: VoiceStyle) {
    this.stop()
    this.unlock()
    if (style) this.style = style
    this.ended = false
    this.firstAudioSent = false
  }

  setStyle(style: VoiceStyle) { this.style = style }

  /** Feed streamed reply text. */
  push(text: string) {
    if (this.ended) return
    this.buffer += text
    this.cut(false)
  }

  /** No more text is coming for this reply. */
  end() {
    if (this.ended) return
    this.cut(true)
    this.ended = true
    this.pump()
  }

  /** Speak a complete text (e.g. "read aloud", or a safety-checked reply). */
  say(text: string, style?: VoiceStyle) {
    this.begin(style)
    this.push(text)
    this.end()
  }

  stop() {
    this.generation++
    this.aborter.abort()
    this.aborter = new AbortController()
    if (this.current?.source) { try { this.current.source.stop() } catch { /* already stopped */ } }
    if ('speechSynthesis' in window) window.speechSynthesis.cancel()
    this.current = null
    this.queue = []
    this.buffer = ''
    this.played = []
    this.all = []
    this.ended = true
    this.duck(false)
    this.setState('idle')
  }

  /** Lower the voice while we find out whether the user is really interrupting. */
  duck(on: boolean) {
    if (!this.gain || !this.ctx) return
    this.gain.gain.cancelScheduledValues(this.ctx.currentTime)
    this.gain.gain.setTargetAtTime(on ? 0.25 : 1, this.ctx.currentTime, 0.08)
  }

  /** Loudness of the voice right now, 0..1 — drives the talking animation. */
  level(): number {
    if (this.state !== 'speaking') return 0
    if (this.current?.fallback) {
      // Browser-voice fallback has no audio graph: give a gentle speech-like motion.
      const t = performance.now() / 1000
      return 0.35 + 0.25 * Math.abs(Math.sin(t * 7.3) * Math.sin(t * 2.1))
    }
    if (!this.analyser || !this.current?.source) return 0
    this.analyser.getFloatTimeDomainData(this.samples)
    let sum = 0
    for (let i = 0; i < this.samples.length; i++) sum += this.samples[i] * this.samples[i]
    return Math.min(1, Math.sqrt(sum / this.samples.length) * 5)
  }

  /** What the listener has actually heard so far in this reply. */
  heard(): string {
    const parts = [...this.played]
    const c = this.current
    if (c && this.ctx && c.source) {
      const frac = Math.min(1, Math.max(0, (this.ctx.currentTime - c.started) / Math.max(0.1, c.duration)))
      const words = c.text.split(/\s+/)
      const n = Math.floor(words.length * frac)
      if (n > 0) parts.push(words.slice(0, n).join(' '))
    }
    return parts.join(' ').trim()
  }

  /** Everything SENRA is saying in this reply (played + queued) — for echo detection. */
  replyText(): string { return [...this.all, this.buffer].join(' ') }

  // ------------------------------------------------------------- internals
  private setState(s: SpeakerState) {
    if (s === this.state) return
    this.state = s
    this.onState?.(s)
  }

  private cut(final: boolean) {
    for (;;) {
      // Flush the first short sentence or natural clause right away so voice starts
      // almost immediately; group later sentences for smooth prosodic flow.
      const isFirst = this.all.length === 0
      const min = isFirst ? 2 : 55
      BOUNDARY.lastIndex = 0
      let end = -1
      for (let m = BOUNDARY.exec(this.buffer); m; m = BOUNDARY.exec(this.buffer)) {
        if (m.index + m[0].length >= min) { end = m.index + m[0].length; break }
      }
      if (end < 0 && isFirst && this.buffer.length >= 22) {
        CLAUSE.lastIndex = 0
        for (let m = CLAUSE.exec(this.buffer); m; m = CLAUSE.exec(this.buffer)) {
          if (m.index + m[0].length >= 16) { end = m.index + m[0].length; break }
        }
      }
      const limit = isFirst ? 105 : 230
      if (end < 0 && this.buffer.length > limit) {
        const comma = this.buffer.lastIndexOf(', ', limit)
        end = comma > (isFirst ? 20 : 55) ? comma + 2 : this.buffer.lastIndexOf(' ', limit) + 1
      }
      if (end <= 0) break
      this.enqueue(this.buffer.slice(0, end))
      this.buffer = this.buffer.slice(end)
    }
    if (final && this.buffer.trim()) {
      this.enqueue(this.buffer)
      this.buffer = ''
    }
  }

  private enqueue(raw: string) {
    const text = raw.replace(/\s+/g, ' ').trim()
    if (!/[\p{L}\p{N}]/u.test(text)) return
    // Reflexive "Does that make sense? Want me to elaborate?" tails are not
    // spoken (the backend also trims them from the saved reply).
    if (this.all.length > 0 && TRAILING_OFFER.test(text)) return
    this.all.push(text)
    const gen = this.generation
    const signal = this.aborter.signal
    const styleForClip = clipStyle(text, this.style)
    const audio = synthesize(text, this.voice, styleForClip, signal)
      .then((bytes) => (gen === this.generation && this.ctx ? this.ctx.decodeAudioData(bytes) : null))
      .catch((e) => { if (gen === this.generation) log('neural voice unavailable, using browser voice', e); return null })
    this.queue.push({ text, audio })
    this.pump()
  }

  private async pump() {
    if (this.current || this.queue.length === 0) {
      if (!this.current && this.queue.length === 0 && this.ended) this.setState('idle')
      return
    }
    const gen = this.generation
    const clip = this.queue[0]
    this.current = { text: clip.text, source: null, started: 0, duration: 0, fallback: false }
    const buffer = await clip.audio
    if (gen !== this.generation) return
    this.queue.shift()
    this.setState('speaking')
    if (!this.firstAudioSent) { this.firstAudioSent = true; this.onFirstAudio?.() }
    const finish = () => {
      if (gen !== this.generation) return
      this.played.push(clip.text)
      this.current = null
      const baseGap = Math.max(40, Math.min(460, Math.round((this.style.pause_ms ?? 200) * 0.75)))
      const beatBonus = /(\.\.\.|…|—)$/.test(clip.text.trim()) ? 140 : 0
      const gap = baseGap + beatBonus
      window.setTimeout(() => { if (gen === this.generation) this.pump() }, gap)
    }
    if (buffer && this.ctx && this.gain) {
      const source = this.ctx.createBufferSource()
      source.buffer = buffer
      source.connect(this.gain)
      source.onended = finish
      this.current = { text: clip.text, source, started: this.ctx.currentTime, duration: buffer.duration, fallback: false }
      source.start()
    } else {
      this.current.fallback = true
      browserSpeak(clip.text, this.style, finish)
    }
  }
}

/** Last-resort voice: the best female system voice the browser offers. */
function browserSpeak(text: string, style: VoiceStyle, done: () => void) {
  if (!('speechSynthesis' in window)) { done(); return }
  const u = new SpeechSynthesisUtterance(text)
  const voices = window.speechSynthesis.getVoices().filter((v) => v.lang.startsWith('en'))
  const pick = ['Ava', 'Emma', 'Aria', 'Jenny', 'Sonia', 'Neerja', 'Samantha', 'Google UK English Female', 'Zira']
  u.voice = pick.map((n) => voices.find((v) => v.name.includes(n) && /natural|online|google|samantha/i.test(v.name))
    ?? voices.find((v) => v.name.includes(n))).find(Boolean) ?? null
  u.rate = Math.max(0.9, Math.min(1.08, style.rate))
  u.onend = done
  u.onerror = done
  window.speechSynthesis.speak(u)
}

export const speaker = new Speaker()
