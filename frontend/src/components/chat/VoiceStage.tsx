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
  speechTone?: string | null
  note?: string | null
  safety?: { level: string; helplines?: Helpline[] }
  onOrbTap?: () => void
}

const TEXT: Record<'listen' | 'talk', Record<VoicePhase, [string, string]>> = {
  talk: {
    idle: ['Paused', 'Tap the microphone when you want to talk'],
    listening: ['Listening', 'Go ahead, take your time'],
    hearing: ['Listening', ''],
    thinking: ['Thinking…', ''],
    speaking: ['Speaking', 'Just start talking to interrupt'],
    interrupted: ['Go ahead', 'I stopped, I’m listening'],
  },
  listen: {
    idle: ['Your turn', 'Type below and SENRA will answer out loud'],
    listening: ['Your turn', ''],
    hearing: ['Your turn', ''],
    thinking: ['Thinking…', ''],
    speaking: ['Speaking', 'Type to interrupt, or press stop'],
    interrupted: ['Okay', 'Go on'],
  },
}

export default function VoiceStage({ mode, phase, orbMode, palette, level, empty, caption, speechTone, note, safety, onOrbTap }: Props) {
  const [title, hint] = TEXT[mode][phase]
  return (
    <div className="mx-auto flex h-full max-w-3xl flex-col items-center justify-center px-4 pb-4 text-center">
      <button type="button" onClick={onOrbTap} disabled={!onOrbTap} aria-label={phase === 'speaking' ? 'Stop SENRA speaking' : 'SENRA'}
        className="w-[min(70vw,340px)] animate-float rounded-full focus-visible:outline-none disabled:cursor-default sm:w-[360px]">
        <Orb mode={orbMode} palette={palette} level={level} className="aspect-square w-full" />
      </button>
      <div aria-live="polite" className="-mt-2 flex flex-col items-center">
        <p className="flex items-center gap-2 text-[17px] font-medium text-white/90">
          {(phase === 'listening' || phase === 'hearing') && mode === 'talk' && <span className="h-2 w-2 animate-pulse-soft rounded-full bg-rose-400" />}
          {phase === 'thinking' ? <span className="thinking-shimmer">{title}</span> : title}
        </p>
        <p className="mt-1 min-h-[20px] text-[13px] text-white/45">
          {empty && phase === 'idle' && mode === 'listen' ? 'Type something below, and SENRA will answer out loud.' : hint}
        </p>
      </div>
      {caption && (
        <p className={`mt-5 max-w-xl text-[16px] leading-relaxed ${mode === 'talk' ? 'text-white/75' : 'text-white/45'}`}>
          {mode === 'listen' && <span className="mr-1.5 text-white/30">You:</span>}“{caption}”
        </p>
      )}
      {speechTone && mode === 'talk' && !caption && phase !== 'hearing' && (
        <p className="mt-4 font-mono text-[10.5px] uppercase tracking-wider text-white/30">your voice sounded {speechTone}</p>
      )}
      {note && <p className="mt-4 max-w-md rounded-xl bg-white/[0.05] px-3.5 py-2 text-[13px] text-white/70 ring-1 ring-white/10">{note}</p>}
      {safety && <div className="mt-4 w-full max-w-xl text-left"><SafetyCard level={safety.level} helplines={safety.helplines} /></div>}
    </div>
  )
}

export function VoicePicker({ voices, value, onChange }: { voices: TtsVoice[]; value: string; onChange: (id: string) => void }) {
  if (voices.length < 2) return null
  return (
    <label className="flex h-9 items-center gap-1.5 rounded-full bg-white/[0.06] pl-3 pr-1 text-[12.5px] text-white/60 ring-1 ring-white/10">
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
      if (ref.current) ref.current.style.transform = `scale(${1 + level() * 0.4})`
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
          className={`relative grid h-16 w-16 shrink-0 place-items-center rounded-full transition ${micOn ? 'bg-white text-black' : 'bg-white/10 text-white ring-1 ring-white/15 hover:bg-white/15'}`}>
          {micOn && <LevelRing level={level} />}
          {micOn ? <Mic className="h-6 w-6" /> : <MicOff className="h-6 w-6" />}
        </button>
        <div className="flex justify-start">
          {speaking && (
            <button type="button" onClick={onStopSpeaking} className="flex h-9 items-center gap-1.5 rounded-full bg-white/[0.06] px-3 text-[12.5px] text-white/75 ring-1 ring-white/10 hover:bg-white/10">
              <Square className="h-3 w-3 fill-current" /> Stop
            </button>
          )}
        </div>
      </div>
      <div className="sm:hidden">{children}</div>
    </div>
  )
}
