import { AudioLines, Camera, CameraOff, MessageSquare, Volume2 } from 'lucide-react'

/** chat: type & read · listen: type, SENRA speaks · talk: speak & listen */
export type Mode = 'chat' | 'listen' | 'talk'

export const MODES: { id: Mode; label: string; hint: string; Icon: typeof MessageSquare }[] = [
  { id: 'chat', label: 'Chat', hint: 'Type and read replies', Icon: MessageSquare },
  { id: 'listen', label: 'Voice reply', hint: 'Type — SENRA answers out loud', Icon: Volume2 },
  { id: 'talk', label: 'Talk', hint: 'Speak with SENRA, hands-free', Icon: AudioLines },
]

export function ModeSwitch({ mode, onChange }: { mode: Mode; onChange: (m: Mode) => void }) {
  return (
    <div role="radiogroup" aria-label="Conversation mode" className="flex items-center rounded-full bg-white/[0.06] p-1 ring-1 ring-white/10 backdrop-blur">
      {MODES.map(({ id, label, hint, Icon }) => {
        const on = mode === id
        return (
          <button key={id} type="button" role="radio" aria-checked={on} title={hint} onClick={() => onChange(id)}
            className={`flex h-8 items-center gap-1.5 rounded-full px-2.5 text-[12.5px] transition sm:px-3 ${on ? 'bg-white text-black shadow' : 'text-white/65 hover:text-white'}`}>
            <Icon className="h-[15px] w-[15px]" />
            <span className={on ? 'hidden sm:inline' : 'hidden md:inline'}>{label}</span>
          </button>
        )
      })}
    </div>
  )
}

/** A real on/off switch for the camera pipeline (permission, preview, face analysis). */
export function CameraToggle({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button type="button" role="switch" aria-checked={on} aria-label="Camera" onClick={() => onChange(!on)} title={on ? 'Turn camera off' : 'Turn camera on'}
      className={`flex h-10 items-center gap-2 rounded-full pl-2.5 pr-2 text-[13px] ring-1 transition ${on ? 'bg-white/[0.1] text-white ring-white/20' : 'bg-white/[0.06] text-white/70 ring-white/10 hover:bg-white/10'}`}>
      {on ? <Camera className="h-4 w-4" /> : <CameraOff className="h-4 w-4" />}
      <span className="hidden xl:inline">Camera</span>
      <span className={`relative h-[18px] w-[30px] rounded-full transition-colors ${on ? 'bg-emerald-400' : 'bg-white/20'}`}>
        <span className={`absolute top-[2px] h-[14px] w-[14px] rounded-full bg-white shadow transition-all ${on ? 'left-[14px]' : 'left-[2px]'}`} />
      </span>
    </button>
  )
}
