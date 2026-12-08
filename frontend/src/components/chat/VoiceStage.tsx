import { useEffect, useRef, type ReactNode } from 'react'
import { Mic, MicOff, Square } from 'lucide-react'
import Orb, { type OrbMode } from '../Orb'
import SafetyCard from './SafetyCard'
import type { Helpline, TtsVoice } from '../../lib/api'

export type VoicePhase = 'idle' | 'listening' | 'hearing' | 'thinking' | 'speaking' | 'interrupted'

type Props = {
  mode: 'listen' | 'talk'
  phase: VoicePhase
  orbMode: OrbMode
  palette: string
  level: () => number
  empty: boolean
  /** talk: live words the user is saying · listen: what they last typed */
  caption: string
  assistantCaption?: string
  emotionLabel?: string | null
  speechTone?: string | null
  note?: string | null
  safety?: { level: string; helplines?: Helpline[] }
  onOrbTap?: () => void
}

const TEXT: Record<'listen' | 'talk', Record<VoicePhase, [string, string]>> = {
  talk: {
    idle: ['Paused', 'Tap the microphone to start talking'],
    listening: ['Listening', 'Speak whenever you feel ready'],
    hearing: ['Hearing you…', ''],
    thinking: ['Sensing & thinking…', ''],
    speaking: ['Speaking', 'Just start talking anytime to jump in'],
    interrupted: ['Go ahead', 'I stopped — I’m listening'],
  },
  listen: {
    idle: ['Your turn', 'Type below and SENRA will answer in voice'],
    listening: ['Your turn', ''],
    hearing: ['Your turn', ''],
    thinking: ['Thinking…', ''],
    speaking: ['Speaking', 'Type to interrupt, or tap the orb to pause'],
    interrupted: ['Okay', 'Go on'],
  },
}

/** Reactive halo ring that pulses smoothly with live voice loudness without re-rendering React. */
function VoiceAura({ level, active }: { level: () => number; active: boolean }) {
  const ring1Ref = useRef<HTMLDivElement>(null)
  const ring2Ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let raf = 0
    let smooth = 0
    const tick = () => {
      const lv = active ? level() : 0
      smooth += (lv - smooth) * 0.22
      if (ring1Ref.current) {
        ring1Ref.current.style.transform = `scale(${1 + smooth * 0.16})`
        ring1Ref.current.style.opacity = `${0.16 + smooth * 0.45}`
      }
      if (ring2Ref.current) {
        ring2Ref.current.style.transform = `scale(${1.06 + smooth * 0.28})`
        ring2Ref.current.style.opacity = `${0.08 + smooth * 0.28}`
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [level, active])

  return (
    <>
      <div
        ref={ring2Ref}
        aria-hidden="true"
        className="pointer-events-none absolute inset-4 rounded-full border border-[var(--env-accent)]/30 blur-[2px] transition-opacity duration-300"
      />
      <div
        ref={ring1Ref}
        aria-hidden="true"
        className="pointer-events-none absolute inset-8 rounded-full border border-white/20 shadow-[0_0_55px_-10px_var(--env-accent)] transition-opacity duration-300"
      />
    </>
  )
}

export default function VoiceStage({
  mode, phase, orbMode, palette, level, empty, caption, assistantCaption, emotionLabel, speechTone, note, safety, onOrbTap,
}: Props) {
  const [title, hint] = TEXT[mode][phase]
  const liveAudio = phase === 'speaking' || phase === 'hearing' || phase === 'listening'

  return (
    <div className="mx-auto flex h-full max-w-3xl flex-col items-center justify-center px-4 pb-4 text-center">
      <div className="mb-3 flex flex-wrap items-center justify-center gap-2">
        <span className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.05] px-3.5 py-1 text-[10.5px] font-medium uppercase tracking-[0.18em] text-white/65 backdrop-blur-md">
          <span className={`h-1.5 w-1.5 rounded-full ${phase === 'speaking' ? 'bg-emerald-400 animate-pulse' : phase === 'hearing' || phase === 'listening' ? 'bg-rose-400 animate-pulse' : 'bg-white/35'}`} />
          {mode === 'talk' ? 'Live conversation' : 'Voice reply'}
        </span>
        {emotionLabel && emotionLabel !== 'neutral' && (
          <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-[11px] capitalize text-white/60 backdrop-blur-md">
            mood · {emotionLabel}
          </span>
        )}
      </div>

      <button
        type="button"
        onClick={onOrbTap}
        disabled={!onOrbTap}
        aria-label={phase === 'speaking' ? 'Stop SENRA speaking' : 'SENRA'}
        className="relative w-[min(68vw,320px)] animate-float rounded-full focus-visible:outline-none disabled:cursor-default sm:w-[350px]"
      >
        <VoiceAura level={level} active={liveAudio} />
        <Orb mode={orbMode} palette={palette} level={level} className="relative aspect-square w-full" />
      </button>

      <div aria-live="polite" className="-mt-1 flex flex-col items-center">
        <p className="flex items-center gap-2 font-serif text-[26px] leading-tight text-white/95">
          {(phase === 'listening' || phase === 'hearing') && mode === 'talk' && (
            <span className="h-2 w-2 animate-pulse-soft rounded-full bg-rose-400" />
          )}
          {phase === 'thinking' ? <span className="thinking-shimmer">{title}</span> : title}
        </p>
        <p className="mt-1 min-h-[20px] text-[13px] text-white/50">
          {empty && phase === 'idle' && mode === 'listen' ? 'Type something below, and SENRA will answer in voice.' : hint}
        </p>
      </div>

      {caption && (
        <div className={`mt-4 max-w-xl rounded-2xl border border-white/10 bg-white/[0.045] px-5 py-3 text-[14.5px] leading-relaxed shadow-[0_14px_45px_rgba(0,0,0,0.28)] backdrop-blur-xl ${mode === 'talk' ? 'text-white/85' : 'text-white/65'}`}>
          <span className="mr-1.5 text-[11px] uppercase tracking-wider text-white/35">You</span>
          “{caption}”
        </div>
      )}

      {mode === 'talk' && assistantCaption && (phase === 'speaking' || phase === 'idle' || phase === 'listening') && (
        <p className="mt-3 max-w-xl line-clamp-3 rounded-2xl border border-white/[0.07] bg-black/35 px-4 py-2.5 text-[13.5px] leading-relaxed text-white/60 backdrop-blur-md">
          {assistantCaption}
        </p>
      )}

      {speechTone && mode === 'talk' && !caption && phase !== 'hearing' && (
        <p className="mt-3 font-mono text-[10.5px] uppercase tracking-wider text-white/35">voice delivery · {speechTone}</p>
      )}
      {note && <p className="mt-4 max-w-md rounded-xl bg-white/[0.06] px-3.5 py-2 text-[13px] text-white/75 ring-1 ring-white/10">{note}</p>}
      {safety && <div className="mt-4 w-full max-w-xl text-left"><SafetyCard level={safety.level} helplines={safety.helplines} /></div>}
    </div>
  )
}

export function VoicePicker({ voices, value, onChange }: { voices: TtsVoice[]; value: string; onChange: (id: string) => void }) {
  if (voices.length < 2) return null
  return (
    <label className="flex h-9 items-center gap-1.5 rounded-full bg-white/[0.06] pl-3 pr-1 text-[12.5px] text-white/65 ring-1 ring-white/10 backdrop-blur">
      Voice
      <select value={value} onChange={(e) => onChange(e.target.value)} aria-label="SENRA's voice"
        className="h-7 cursor-pointer rounded-full bg-transparent pr-1 text-[12.5px] text-white focus:outline-none [&>option]:bg-[#111]">
        {voices.map((v) => <option key={v.id} value={v.id}>{v.label} · {v.accent}</option>)}
      </select>
    </label>
  )
}

/** Ring around the mic button that follows the user's voice, without re-rendering React. */
function LevelRing({ level }: { level: () => number }) {
  const ref = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    let raf = 0
    const tick = () => {
      if (ref.current) ref.current.style.transform = `scale(${1 + level() * 0.45})`
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [level])
  return <span ref={ref} className="absolute inset-0 rounded-full ring-2 ring-white/40" />
}

export function TalkControls({ micOn, speaking, level, onMic, onStopSpeaking, children }: {
  micOn: boolean; speaking: boolean; level: () => number; onMic: () => void; onStopSpeaking: () => void; children?: ReactNode
}) {
  return (
    <div className="flex flex-col items-center gap-2.5">
      <div className="grid w-full grid-cols-[1fr_auto_1fr] items-center gap-3">
        <div className="hidden justify-end sm:flex">{children}</div>
        <span className="sm:hidden" />
        <button type="button" onClick={onMic} aria-pressed={micOn} aria-label={micOn ? 'Pause listening' : 'Start talking'}
          className={`relative grid h-16 w-16 shrink-0 place-items-center rounded-full shadow-lg transition ${micOn ? 'bg-white text-black shadow-[0_0_30px_-6px_rgba(255,255,255,0.65)]' : 'bg-white/10 text-white ring-1 ring-white/15 hover:bg-white/15'}`}>
          {micOn && <LevelRing level={level} />}
          {micOn ? <Mic className="h-6 w-6" /> : <MicOff className="h-6 w-6" />}
        </button>
        <div className="flex justify-start">
          {speaking && (
            <button type="button" onClick={onStopSpeaking} className="flex h-9 items-center gap-1.5 rounded-full bg-white/[0.08] px-3.5 text-[12.5px] text-white/80 ring-1 ring-white/15 hover:bg-white/15">
              <Square className="h-3 w-3 fill-current" /> Stop
            </button>
          )}
        </div>
      </div>
      <div className="sm:hidden">{children}</div>
    </div>
  )
}
