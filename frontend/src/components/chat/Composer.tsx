import { useEffect, useRef } from 'react'
import { ArrowUp, Mic, Square } from 'lucide-react'

type Props = {
  value: string
  onChange: (v: string) => void
  onSend: () => void
  onStop: () => void
  streaming: boolean
  disabled?: boolean
  autoFocus?: boolean
  placeholder?: string
  /** Dictation (speech-to-text into the box). Hidden when not provided. */
  listening?: boolean
  onMic?: () => void
}

export default function Composer({ value, onChange, onSend, onStop, streaming, disabled, autoFocus, placeholder = 'Message SENRA…', listening, onMic }: Props) {
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const fit = () => {
      el.style.height = '0px'
      el.style.height = Math.min(200, el.scrollHeight) + 'px'
    }
    fit()
    // The first measurement can happen before layout settles (e.g. right after
    // switching modes); refit whenever the box changes width.
    let width = el.clientWidth
    const ro = new ResizeObserver(() => { if (el.clientWidth !== width) { width = el.clientWidth; fit() } })
    ro.observe(el)
    return () => ro.disconnect()
  }, [value])

  useEffect(() => {
    if (autoFocus && window.matchMedia('(pointer: fine)').matches) ref.current?.focus()
  }, [autoFocus])

  const canSend = value.trim().length > 0 && !disabled

  return (
    <form
      onSubmit={(e) => { e.preventDefault(); if (streaming) onStop(); else if (canSend) onSend() }}
      className="glass flex items-end gap-1 rounded-[28px] p-1.5 pl-4 shadow-[0_20px_60px_-20px_rgba(0,0,0,0.9)] focus-within:border-white/20"
    >
      <textarea
        ref={ref}
        rows={1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault()
            if (!streaming && canSend) onSend()
          }
        }}
        placeholder={listening ? 'Listening…' : placeholder}
        aria-label="Message SENRA"
        className="max-h-[200px] min-h-[36px] flex-1 resize-none bg-transparent px-1 py-[7px] text-[15px] leading-[22px] text-white placeholder:text-white/35 focus:outline-none"
      />
      {onMic && (
        <button type="button" onClick={onMic} aria-label={listening ? 'Stop dictation' : 'Dictate a message'} aria-pressed={listening} title="Dictate"
          className={`grid h-9 w-9 shrink-0 place-items-center rounded-full transition ${listening ? 'bg-rose-400 text-black' : 'text-white/60 hover:bg-white/10 hover:text-white'}`}>
          <Mic className="h-[18px] w-[18px]" />
        </button>
      )}
      <button
        type="submit"
        disabled={!streaming && !canSend}
        aria-label={streaming ? 'Stop generating' : 'Send message'}
        className={`grid h-9 w-9 shrink-0 place-items-center rounded-full transition ${streaming ? 'bg-white text-black' : canSend ? 'btn-orb text-white' : 'bg-white/10 text-white/35'}`}
      >
        {streaming ? <Square className="h-3.5 w-3.5 fill-current" /> : <ArrowUp className="h-[18px] w-[18px]" />}
      </button>
    </form>
  )
}
