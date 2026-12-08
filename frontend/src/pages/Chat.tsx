import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { Activity, AlertTriangle, Check, Copy, LogOut, Menu, PenSquare, RotateCcw, Square, Volume2 } from 'lucide-react'
import Orb, { type OrbMode } from '../components/Orb'
import Ambient from '../components/Ambient'
import Logo from '../components/Logo'
import Markdown from '../components/chat/Markdown'
import Composer from '../components/chat/Composer'
import CameraPip, { type CameraTelemetry, type LiveFaceCue } from '../components/chat/CameraPip'
import { CameraToggle, ModeSwitch, type Mode } from '../components/chat/ModeControls'
import VoiceStage, { TalkControls, VoicePicker, type VoicePhase } from '../components/chat/VoiceStage'
import Sidebar from '../components/chat/Sidebar'
import InsightsPanel from '../components/chat/InsightsPanel'
import SafetyCard from '../components/chat/SafetyCard'
import MemoryDialog from '../components/chat/MemoryDialog'
import {
  api, getUserId, streamChat,
  type Analysis, type Conversation, type Done, type Fusion, type Health, type Helpline, type Palette,
  type SpeechCue, type TtsVoice, type TurnMode,
} from '../lib/api'
import { speaker, type VoiceStyle } from '../lib/speaker'
import { VoiceListener, speechRecognitionSupported, type AudioDiagnostics } from '../lib/listener'
import { classify, isFiller } from '../lib/turnTaking'

type UIMessage = {
  id: string
  role: 'user' | 'assistant'
  content: string
  emotion?: Fusion
  streaming?: boolean
  stage?: 'listening' | 'composing'
  error?: string
  safety?: { level: string; helplines?: Helpline[] }
  strategy?: string
  latency?: Done['latency']
  firstAudioMs?: number
  voice?: VoiceStyle
}

/** Batch streamed text into a single paint without adding artificial latency. */
const TYPE_TICK_MS = 25

const TURN_MODE: Record<Mode, TurnMode> = { chat: 'text', listen: 'voice_reply', talk: 'voice' }

const SUGGESTIONS = [
  { label: 'I need to vent a little', icon: '◐' },
  { label: 'I’m feeling anxious today', icon: '◌' },
  { label: 'I had a really good day!', icon: '✦' },
  { label: 'Help me plan my study night', icon: '▤' },
  { label: 'I feel a bit lonely', icon: '◑' },
  { label: 'Explain emotion recognition simply', icon: '◇' },
  { label: 'Just want to chat', icon: '○' },
]

function greeting() {
  const h = new Date().getHours()
  return h < 5 ? 'Still up?' : h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening'
}

const readPref = (k: string, d: boolean) => { try { const v = localStorage.getItem(k); return v == null ? d : v === '1' } catch { return d } }
const writePref = (k: string, v: boolean) => { try { localStorage.setItem(k, v ? '1' : '0') } catch { /* storage unavailable */ } }
const readStr = (k: string, d: string) => { try { return localStorage.getItem(k) ?? d } catch { return d } }
const writeStr = (k: string, v: string) => { try { localStorage.setItem(k, v) } catch { /* storage unavailable */ } }

export default function Chat() {
  const { id: routeId } = useParams()
  const navigate = useNavigate()
  const userId = useMemo(() => getUserId(), [])

  const [conversations, setConversations] = useState<Conversation[]>([])
  const activeId = routeId ?? null
  // Router navigations run inside a transition, so the route param can lag a
  // few frames behind the user's intent. The ref is updated synchronously on
  // every explicit switch and is what outgoing requests use.
  const activeIdRef = useRef<string | null>(activeId)
  const [messages, setMessages] = useState<UIMessage[]>([])
  const [input, setInput] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [orbMode, setOrbMode] = useState<OrbMode>('idle')
  const [palette, setPalette] = useState<Palette | null>(null)
  const [paletteName, setPaletteName] = useState('neutral_black')
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [done, setDone] = useState<Done | null>(null)
  const [insights, setInsights] = useState(() => readPref('senra.insights', false) && window.innerWidth >= 1024)
  const [sidebar, setSidebar] = useState(false)
  const [memoryOpen, setMemoryOpen] = useState(false)
  const [health, setHealth] = useState<Health | null>(null)
  const [healthErr, setHealthErr] = useState(false)
  const [copied, setCopied] = useState<string | null>(null)
  const [logoutOpen, setLogoutOpen] = useState(false)

  // ---- multimodal state
  const [mode, setMode] = useState<Mode>(() => {
    const m = readStr('senra.mode', 'chat')
    return m === 'listen' || m === 'talk' ? m : 'chat'
  })
  const [cameraOn, setCameraOn] = useState(() => readPref('senra.camera', false))
  const [voices, setVoices] = useState<TtsVoice[]>([])
  const [voiceId, setVoiceId] = useState(() => readStr('senra.voice', ''))
  const [speaking, setSpeaking] = useState(false)
  const [readingId, setReadingId] = useState<string | null>(null)
  const [micOn, setMicOn] = useState(false)
  const [hearing, setHearing] = useState(false)
  const [interrupted, setInterrupted] = useState(false)
  const [caption, setCaption] = useState('')
  const [speechTone, setSpeechTone] = useState<string | null>(null)
  const [voiceNote, setVoiceNote] = useState<string | null>(null)
  const [dictating, setDictating] = useState(false)
  const [liveFace, setLiveFace] = useState<LiveFaceCue | null>(null)
  const [cameraTelemetry, setCameraTelemetry] = useState<CameraTelemetry | null>(null)
  const [liveMicLevel, setLiveMicLevel] = useState(0)
  const [audioDiag, setAudioDiag] = useState<AudioDiagnostics | null>(null)
  const [liveSpeechCue, setLiveSpeechCue] = useState<SpeechCue | null>(null)

  const modeRef = useRef(mode)
  useEffect(() => { modeRef.current = mode }, [mode])
  const faceRef = useRef<LiveFaceCue | null>(null)
  const faceReportAt = useRef(0)
  const onFaceCue = useCallback((cue: LiveFaceCue | null) => {
    faceRef.current = cue
    if (!cue || Date.now() - faceReportAt.current > 250) {
      faceReportAt.current = Date.now()
      setLiveFace(cue)
    }
  }, [])
  const onCameraStatus = useCallback((value: CameraTelemetry) => setCameraTelemetry(value), [])
  const streamingRef = useRef(false)
  const turnIdRef = useRef<string | null>(null)
  const pendingInterruptRef = useRef<{ turn_id: string; heard: string } | null>(null)
  const duckTimerRef = useRef<number | undefined>(undefined)
  const listenerRef = useRef<VoiceListener | null>(null)
  const dictationRef = useRef<VoiceListener | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const turnSeqRef = useRef(0)
  const skipLoadRef = useRef<string | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const stickRef = useRef(true)

  const refreshList = useCallback(() => api.conversations(userId).then(setConversations).catch(() => {}), [userId])

  // ---------------------------------------------------------------- health
  useEffect(() => {
    let alive = true
    const check = () => api.health().then((h) => { if (alive) { setHealth(h); setHealthErr(false) } }).catch(() => alive && setHealthErr(true))
    check()
    const t = setInterval(check, 15000)
    return () => { alive = false; clearInterval(t) }
  }, [])

  useEffect(() => { refreshList() }, [refreshList])

  // ------------------------------------------------------------ voice setup
  useEffect(() => {
    api.voices().then((v) => {
      setVoices(v.voices)
      setVoiceId((cur) => (v.voices.some((x) => x.id === cur) ? cur : v.default))
    }).catch(() => {})
    speaker.onState = (s) => {
      setSpeaking(s === 'speaking')
      if (s === 'idle') setReadingId(null)
    }
    return () => { speaker.onState = undefined; speaker.stop(); listenerRef.current?.stop(); dictationRef.current?.stop() }
  }, [])
  useEffect(() => { speaker.voice = voiceId || undefined }, [voiceId])

  // ------------------------------------------------- load a conversation
  useEffect(() => {
    const id = routeId ?? null
    activeIdRef.current = id
    if (!id) {
      if (!streaming) { setMessages([]); setAnalysis(null); setDone(null); setPalette(null); setPaletteName('neutral_black') }
      return
    }
    if (skipLoadRef.current === id) { skipLoadRef.current = null; return }
    abortRef.current?.abort()
    speaker.stop()
    api.conversation(userId, id).then((c) => {
      const ui: UIMessage[] = c.messages.map((m) => ({
        id: m.message_id,
        role: m.role,
        content: m.content,
        emotion: m.role === 'user' ? m.meta?.emotion : undefined,
        safety: m.role === 'assistant' && m.meta?.structured?.show_helplines ? { level: m.meta.structured.safety.level } : undefined,
        strategy: m.meta?.strategy,
        latency: m.meta?.latency,
        voice: m.meta?.structured?.voice,
      }))
      setMessages(ui)
      setAnalysis(null)
      setDone(null)
      const lastA = [...c.messages].reverse().find((m) => m.role === 'assistant' && m.meta?.structured)
      setPalette(lastA?.meta.structured.palette ?? null)
      setPaletteName(lastA?.meta.structured.background ?? 'neutral_black')
      stickRef.current = true
    }).catch(() => navigate('/chat', { replace: true }))
  }, [routeId]) // eslint-disable-line react-hooks/exhaustive-deps

  // ------------------------------------------------------------ scrolling
  useEffect(() => {
    const el = scrollRef.current
    if (el && stickRef.current) el.scrollTop = el.scrollHeight
  }, [messages, mode])
  const onScroll = () => {
    const el = scrollRef.current
    if (el) stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 120
  }

  // ----------------------------------------------------------------- send
  const run = useCallback(async (text: string, opts: { regenerate?: boolean; speech?: SpeechCue | null } = {}) => {
    const { regenerate = false } = opts
    const turnMode = TURN_MODE[modeRef.current]
    const voiceOut = turnMode !== 'text'
    const turnSeq = ++turnSeqRef.current
    const turnId = 't' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6)
    const interruption = pendingInterruptRef.current
    pendingInterruptRef.current = null
    turnIdRef.current = turnId
    const assistantId = 'a_' + turnId

    setMessages((prev) => {
      let list = prev
      let userText = text
      if (interruption) {
        // Mirror what the backend does with an interrupted reply.
        const idx = list.findIndex((m) => m.id === 'a_' + interruption.turn_id)
        if (idx >= 0 && interruption.heard) {
          list = list.map((m, i) => (i === idx ? { ...m, content: interruption.heard + ' —', streaming: false } : m))
        } else if (!interruption.heard) {
          // Nothing was heard yet: the user simply kept talking.
          if (idx >= 0) list = list.filter((_, i) => i !== idx)
          const last = list[list.length - 1]
          if (last?.role === 'user') { userText = `${last.content} ${text}`.trim(); list = list.slice(0, -1) }
        }
      }
      const base = regenerate ? list.slice(0, list.map((m) => m.role).lastIndexOf('user') + 1) : [...list, { id: 'u_' + turnId, role: 'user' as const, content: userText }]
      return [...base, { id: assistantId, role: 'assistant', content: '', streaming: true, stage: 'listening' }]
    })
    stickRef.current = true
    setStreaming(true)
    streamingRef.current = true
    setOrbMode('thinking')
    setDone(null)
    setInterrupted(false)
    setVoiceNote(null)
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const convId = activeIdRef.current
    const patch = (fn: (m: UIMessage) => UIMessage) => {
      if (turnSeq !== turnSeqRef.current) return
      setMessages((prev) => prev.map((m) => (m.id === assistantId ? fn(m) : m)))
    }

    // Voice modes: the reply is spoken sentence by sentence as it streams.
    // When the safety layer flags risk, nothing is spoken until the full,
    // validated reply is ready.
    let holdSpeech = false
    let style: VoiceStyle | undefined
    const t0 = performance.now()
    if (voiceOut) {
      speaker.begin()
      speaker.onFirstAudio = () => {
        if (turnSeq !== turnSeqRef.current) return
        const ms = Math.round(performance.now() - t0)
        console.info('[senra:voice] first audio after', ms, 'ms')
        patch((m) => ({ ...m, firstAudioMs: ms }))
      }
    }

    // Show the first available words immediately. Batching only limits React
    // renders; it must not hold a reply behind a simulated thinking pause.
    let streamEnded = false
    let queue = ''
    let doneData: Done | null = null
    let finishTyping: () => void = () => {}
    const typingDone = new Promise<void>((resolve) => { finishTyping = resolve })
    if (voiceOut) finishTyping()
    else {
      const typer = setInterval(() => {
        if (turnSeq !== turnSeqRef.current) { clearInterval(typer); finishTyping(); return }
        if (queue) {
          const piece = queue
          queue = ''
          setOrbMode('speaking')
          patch((m) => ({ ...m, content: m.content + piece }))
        } else if (streamEnded) {
          clearInterval(typer)
          finishTyping()
        }
      }, TYPE_TICK_MS)
    }
    ctrl.signal.addEventListener('abort', () => {
      // Stop pressed: show what has arrived immediately.
      if (queue) {
        const rest = queue
        queue = ''
        patch((m) => ({ ...m, content: m.content + rest }))
      }
    })

    const face = faceRef.current && Date.now() - faceRef.current.at < 2000 && faceRef.current.confidence > 0.2
      ? { expression: faceRef.current.expression, confidence: faceRef.current.confidence } : undefined
    await streamChat(
      { user_id: userId, conversation_id: convId, message: text, regenerate, mode: turnMode, turn_id: turnId,
        face, speech: opts.speech ?? null, interrupted: interruption },
      {
        onMeta: ({ conversation_id }) => {
          if (turnSeq !== turnSeqRef.current) return
          if (conversation_id !== convId) {
            activeIdRef.current = conversation_id
            skipLoadRef.current = conversation_id
            navigate(`/chat/${conversation_id}`, { replace: !convId })
          }
        },
        onAnalysis: (a) => {
          if (turnSeq !== turnSeqRef.current) return
          setAnalysis(a)
          setPalette(a.decision.palette)
          setPaletteName(a.decision.background)
          style = a.decision.voice
          if (voiceOut) {
            speaker.setStyle(a.decision.voice)
            holdSpeech = a.safety.level === 'crisis' || a.safety.level === 'elevated'
          }
          setMessages((prev) => {
            const lastUser = prev.map((m) => m.role).lastIndexOf('user')
            return prev.map((m, i) => (i === lastUser ? { ...m, emotion: a.fusion } : m.id === assistantId
              ? { ...m, stage: 'composing', strategy: a.decision.strategy, voice: a.decision.voice, safety: a.safety.level === 'crisis' || a.safety.level === 'elevated' ? { level: a.safety.level, helplines: a.safety.helplines } : undefined }
              : m))
          })
        },
        onToken: (t) => {
          if (turnSeq !== turnSeqRef.current) return
          if (!voiceOut) { queue += t; return }
          patch((m) => ({ ...m, content: m.content + t }))
          if (!holdSpeech) speaker.push(t)
        },
        onDone: (d) => { if (turnSeq === turnSeqRef.current) doneData = d },
        onError: (msg) => {
          patch((m) => ({ ...m, streaming: false, error: msg }))
          if (voiceOut && turnSeq === turnSeqRef.current) { speaker.stop(); setVoiceNote(msg) }
        },
      },
      ctrl.signal,
    )
    streamEnded = true
    await typingDone
    if (turnSeq !== turnSeqRef.current) return
    if (doneData) {
      const d: Done = doneData
      setDone(d)
      patch((m) => ({ ...m, content: d.text, streaming: false, latency: d.latency }))
      refreshList()
      if (voiceOut && !ctrl.signal.aborted) {
        if (holdSpeech) speaker.say(d.text, d.structured.voice ?? style)
        else speaker.end()
      }
    } else if (voiceOut && !ctrl.signal.aborted) {
      speaker.end()
    }
    patch((m) => (m.streaming ? { ...m, streaming: false } : m))
    setStreaming(false)
    streamingRef.current = false
    setOrbMode('idle')
    abortRef.current = null
  }, [navigate, refreshList, userId])

  /** The user took the floor: stop talking, stop generating, remember what they heard. */
  const bargeIn = useCallback(() => {
    if (!(streamingRef.current || speaker.active) || !turnIdRef.current) return
    const heard = speaker.heard()
    pendingInterruptRef.current = { turn_id: turnIdRef.current, heard }
    console.info('[senra:turn] interruption', { heard_words: heard ? heard.split(/\s+/).length : 0 })
    window.clearTimeout(duckTimerRef.current)
    speaker.stop()
    abortRef.current?.abort()
    setInterrupted(true)
  }, [])

  // Stable handles for the long-lived listener callbacks.
  const runRef = useRef(run)
  const bargeInRef = useRef(bargeIn)
  useEffect(() => { runRef.current = run; bargeInRef.current = bargeIn }, [run, bargeIn])

  // ------------------------------------------------------- talk mode
  const startTalk = useCallback(async () => {
    if (listenerRef.current?.running) return
    if (!speechRecognitionSupported()) { setVoiceNote('Talk mode needs Chrome or Edge — their speech recognition powers it.'); return }
    const busy = () => streamingRef.current || speaker.active
    const listener = new VoiceListener({
      onActive: setMicOn,
      onLevel: setLiveMicLevel,
      onDiagnostics: setAudioDiag,
      onError: (msg) => setVoiceNote(msg),
      onSpeech: (text) => {
        if (!busy()) { setHearing(true); setCaption(text); return }
        const verdict = classify(text, speaker.replyText())
        if (verdict === 'echo') { listener.reset(); return }       // SENRA hearing herself
        if (verdict === 'backchannel') return                       // "mhm" — keep talking
        if (verdict === 'interrupt') { bargeInRef.current(); setHearing(true); setCaption(text); return }
        // One or two unclear words: lower the voice and see whether more follows.
        speaker.duck(true)
        window.clearTimeout(duckTimerRef.current)
        duckTimerRef.current = window.setTimeout(() => speaker.duck(false), 1500)
      },
      onTurn: (text, prosody, audio) => {
        setHearing(false)
        if (busy()) {
          const verdict = classify(text, speaker.replyText())
          if (verdict === 'echo' || verdict === 'backchannel') { speaker.duck(false); return }
          bargeInRef.current()
        } else if (isFiller(text)) {
          setCaption('')
          return
        }
        setCaption(text)
        if (prosody) {
          setSpeechTone(prosody.label)
          setLiveSpeechCue(prosody)
        }
        // Bound the optional classifier wait tightly so Talk stays snappy.
        // With wav2vec2 pre-warmed, this completes in ~120-250ms.
        void (async () => {
          let speech = prosody
          if (audio && prosody) {
            const abort = new AbortController()
            const timer = window.setTimeout(() => abort.abort(), 380)
            try {
              const result = await api.speechEmotion(audio, abort.signal)
              speech = { ...prosody, emotion: result.emotion, emotion_confidence: result.confidence, scores: result.scores }
              setLiveSpeechCue(speech)
            } catch { /* prosody remains available */ }
            finally { window.clearTimeout(timer) }
          }
          if (listenerRef.current !== listener || !listener.running) return
          await runRef.current(text, { speech })
        })()
      },
    })
    listenerRef.current = listener
    setVoiceNote(null)
    await listener.start()
  }, [])
  const stopTalk = useCallback(() => {
    listenerRef.current?.stop()
    listenerRef.current = null
    setMicOn(false)
    setHearing(false)
  }, [])

  useEffect(() => {
    if (mode === 'talk') void startTalk()
    else stopTalk()
  }, [mode, startTalk, stopTalk])

  // ------------------------------------------------------------ actions
  const changeMode = (m: Mode) => {
    if (m === mode) return
    speaker.unlock()
    speaker.stop()
    pendingInterruptRef.current = null
    dictationRef.current?.stop()
    setCaption(''); setInterrupted(false); setVoiceNote(null); setSpeechTone(null)
    writeStr('senra.mode', m)
    setMode(m)
  }
  const toggleCamera = (v: boolean) => { writePref('senra.camera', v); setCameraOn(v) }
  const changeVoice = (id: string) => {
    writeStr('senra.voice', id)
    setVoiceId(id)
    speaker.unlock()
    speaker.say('Hi, this is how I sound now.', { rate: 1 })
  }

  const send = (text?: string) => {
    const t = (text ?? input).trim()
    if (!t || streaming) return
    setInput('')
    speaker.unlock()
    dictationRef.current?.stop()
    if (mode === 'listen') { bargeIn(); setCaption(t) } else speaker.stop()
    run(t)
  }
  const stop = () => { if (mode === 'chat') abortRef.current?.abort(); else bargeIn() }
  const regenerate = () => { if (!streaming) run('', { regenerate: true }) }

  const toggleDictation = () => {
    if (dictationRef.current?.running) { dictationRef.current.stop(); return }
    if (!speechRecognitionSupported()) { setVoiceNote('Dictation needs Chrome or Edge.'); return }
    speaker.stop()
    const before = input ? input.trimEnd() + ' ' : ''
    const d = new VoiceListener({
      onActive: setDictating,
      onLevel: setLiveMicLevel,
      onDiagnostics: setAudioDiag,
      onError: (msg) => setVoiceNote(msg),
      onSpeech: (text) => setInput(before + text),
      onTurn: (text) => { setInput(before + text); d.stop() },
    })
    dictationRef.current = d
    setVoiceNote(null)
    void d.start()
  }

  const readAloud = (m: UIMessage) => {
    speaker.unlock()
    if (readingId === m.id) { speaker.stop(); return }
    speaker.say(m.content, m.voice ?? { rate: 1 })
    setReadingId(m.id)
  }

  const resetVoice = () => {
    speaker.stop()
    pendingInterruptRef.current = null
    setCaption(''); setInterrupted(false); setVoiceNote(null)
  }
  const newChat = () => {
    turnSeqRef.current++
    resetVoice()
    abortRef.current?.abort()
    activeIdRef.current = null
    setSidebar(false)
    setMessages([]); setAnalysis(null); setDone(null); setPalette(null); setPaletteName('neutral_black')
    navigate('/chat')
  }
  const logout = () => {
    turnSeqRef.current++
    resetVoice(); stopTalk(); dictationRef.current?.stop(); setCameraOn(false)
    abortRef.current?.abort()
    activeIdRef.current = null
    setLogoutOpen(false)
    try { sessionStorage.clear() } catch { /* storage unavailable */ }
    navigate('/', { replace: true })
  }
  const toggleInsights = () => setInsights((v) => { writePref('senra.insights', !v); return !v })

  const copy = (m: UIMessage) => {
    navigator.clipboard?.writeText(m.content)
    setCopied(m.id)
    setTimeout(() => setCopied(null), 1400)
  }

  const llmProblem = healthErr
    ? 'The SENRA backend is not reachable. Start it with start.bat (or uvicorn on port 8000).'
    : health && !health.llm.reachable
      ? 'Ollama is not running. Start Ollama, then try again.'
      : health && health.llm.model_available === false
        ? `Model ${health.llm.model} is not installed. Run: ollama pull ${health.llm.model}`
        : null

  const empty = messages.length === 0
  const lastAssistantIdx = messages.map((m) => m.role).lastIndexOf('assistant')
  const lastAssistant = lastAssistantIdx >= 0 ? messages[lastAssistantIdx] : undefined
  const voiceMode = mode !== 'chat'

  const phase: VoicePhase = speaking ? 'speaking'
    : streaming ? 'thinking'
      : interrupted ? 'interrupted'
        : mode === 'talk' && hearing ? 'hearing'
          : mode === 'talk' && micOn ? 'listening' : 'idle'
  const stageOrb: OrbMode = phase === 'speaking' ? 'speaking' : phase === 'thinking' ? 'thinking' : phase === 'listening' || phase === 'hearing' ? 'listening' : 'idle'
  const headerOrb = voiceMode ? stageOrb : orbMode
  const stageLevel = useCallback(() => (speaker.speaking ? speaker.level() : (listenerRef.current?.level() ?? 0)), [])
  const micLevel = useCallback(() => listenerRef.current?.level() ?? 0, [])
  const status = voiceMode
    ? { speaking: 'Speaking…', thinking: 'Thinking…', hearing: 'Listening…', listening: 'Listening…', interrupted: 'Listening…', idle: 'AI Companion' }[phase]
    : dictating ? 'Listening…' : speaking ? 'Speaking…' : streaming ? (orbMode === 'thinking' ? 'Thinking…' : 'Responding…') : 'AI Companion'

  return (
    <div className="flex h-[100dvh] overflow-hidden text-white">
      <Ambient palette={palette} />

      {/* sidebar */}
      <div className={`fixed inset-0 z-40 bg-black/60 backdrop-blur-sm transition lg:hidden ${sidebar ? 'opacity-100' : 'pointer-events-none opacity-0'}`} onClick={() => setSidebar(false)} />
      <aside className={`fixed inset-y-0 left-0 z-50 w-[280px] border-r border-white/[0.06] transition-transform duration-300 lg:static lg:z-auto lg:translate-x-0 ${sidebar ? 'translate-x-0' : '-translate-x-full'}`}>
        <Sidebar
          conversations={conversations}
          activeId={activeId}
          onSelect={(id) => { activeIdRef.current = id; setSidebar(false); resetVoice(); navigate(`/chat/${id}`) }}
          onNew={newChat}
          onDelete={async (id) => { await api.deleteConversation(userId, id); refreshList(); if (id === activeIdRef.current) newChat() }}
          onRename={async (id, title) => { await api.renameConversation(userId, id, title); refreshList() }}
          onOpenMemory={() => { setSidebar(false); setMemoryOpen(true) }}
          onLogout={() => { setSidebar(false); setLogoutOpen(true) }}
          onClose={() => setSidebar(false)}
        />
      </aside>

      {/* main column */}
      <main className="relative flex min-w-0 flex-1 flex-col">
        <header className="relative z-30 flex items-center gap-2 px-3 pb-2 pt-3 sm:px-5">
          <button onClick={() => setSidebar(true)} className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-white/[0.06] ring-1 ring-white/10 lg:hidden" aria-label="Open conversations">
            <Menu className="h-[18px] w-[18px]" />
          </button>
          <div className="hidden items-center gap-2.5 rounded-full bg-white/[0.06] py-1.5 pl-1.5 pr-4 ring-1 ring-white/10 backdrop-blur sm:flex">
            <span className="relative grid h-8 w-8 place-items-center overflow-hidden rounded-full bg-black">
              {empty && !voiceMode ? <Logo className="h-6 w-6" /> : <Orb mode={headerOrb} palette={paletteName} detail="low" className="absolute -inset-2 h-12 w-12" />}
            </span>
            <span className="leading-tight">
              <span className="block text-[13.5px] font-medium">SENRA</span>
              <span className="block text-[11px] text-white/45">{status}</span>
            </span>
          </div>
          <div className="flex-1" />
          <ModeSwitch mode={mode} onChange={changeMode} />
          <CameraToggle on={cameraOn} onChange={toggleCamera} />
          <button onClick={toggleInsights} aria-pressed={insights}
            className={`hidden h-10 items-center gap-2 rounded-full px-3.5 text-[13px] ring-1 transition lg:flex ${insights ? 'bg-white text-black ring-white' : 'bg-white/[0.06] text-white/75 ring-white/10 hover:bg-white/10'}`}>
            <Activity className="h-4 w-4" /> Insights
          </button>
          <button onClick={toggleInsights} aria-label="Toggle insights" className={`grid h-10 w-10 shrink-0 place-items-center rounded-full ring-1 lg:hidden ${insights ? 'bg-white text-black ring-white' : 'bg-white/[0.06] ring-white/10'}`}>
            <Activity className="h-[17px] w-[17px]" />
          </button>
          <button onClick={newChat} className="hidden h-10 w-10 shrink-0 place-items-center rounded-full bg-white/[0.06] ring-1 ring-white/10 sm:grid lg:hidden" aria-label="New conversation">
            <PenSquare className="h-[17px] w-[17px]" />
          </button>
        </header>

        {/* live camera (all modes) */}
        <div className="pointer-events-none absolute right-3 top-[64px] z-20 sm:right-5">
          <CameraPip enabled={cameraOn} onCue={onFaceCue} onStatus={onCameraStatus} onClose={() => toggleCamera(false)} />
        </div>

        {llmProblem && (
          <div className="mx-auto mt-1 flex w-[calc(100%-2rem)] max-w-3xl items-center gap-2 rounded-xl border border-amber-400/25 bg-amber-400/[0.07] px-3.5 py-2.5 text-[13px] text-amber-100">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-300" /> {llmProblem}
          </div>
        )}

        {/* messages / stage */}
        <div ref={scrollRef} onScroll={onScroll} className="flex-1 overflow-y-auto">
          {voiceMode ? (
            <VoiceStage
              mode={mode}
              phase={phase}
              orbMode={stageOrb}
              palette={paletteName}
              level={stageLevel}
              empty={empty}
              caption={caption}
              assistantCaption={lastAssistant?.content}
              emotionLabel={analysis?.fusion.emotion ?? (liveFace ? (liveFace.expression === 'angry' ? 'tense' : liveFace.expression) : null)}
              speechTone={speechTone}
              note={voiceNote}
              safety={lastAssistant?.safety && !lastAssistant.streaming ? lastAssistant.safety : undefined}
              onOrbTap={speaking || streaming ? bargeIn : mode === 'talk' && !micOn ? () => { speaker.unlock(); void startTalk() } : undefined}
            />
          ) : empty ? (
            <div className="mx-auto flex h-full max-w-3xl flex-col items-center justify-center px-4 pb-6 text-center">
              <div className="w-[min(64vw,300px)] animate-float sm:w-[320px]">
                <Orb mode={orbMode} palette={paletteName} className="aspect-square w-full" />
              </div>
              <p className="mt-1 text-[15px] text-white/55">{greeting()}, I’m SENRA.</p>
              <h1 className="mt-1.5 font-serif text-[36px] leading-tight sm:text-[46px]">How are you feeling today?</h1>
              <div className="mt-7 flex max-w-2xl flex-wrap justify-center gap-2">
                {SUGGESTIONS.map((s) => (
                  <button key={s.label} onClick={() => send(s.label)}
                    className="flex items-center gap-2 rounded-full bg-white/[0.05] px-3.5 py-2 text-[13px] text-white/75 ring-1 ring-white/10 transition hover:bg-white/10 hover:text-white">
                    <span className="text-white/40">{s.icon}</span>{s.label}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto w-full max-w-3xl px-4 pb-10 pt-4 sm:px-6">
              {messages.map((m, i) => m.role === 'user' ? (
                <div key={m.id} className="mb-6 flex animate-fade-up flex-col items-end">
                  <div className="max-w-[85%] whitespace-pre-wrap break-words rounded-3xl rounded-br-lg bg-white/[0.09] px-4 py-2.5 text-[15px] leading-relaxed text-white/95 ring-1 ring-white/[0.08]">
                    {m.content}
                  </div>
                  {insights && m.emotion && (
                    <span className="mt-1.5 flex items-center gap-1.5 pr-1 font-mono text-[10.5px] text-white/40">
                      <span className="h-1.5 w-1.5 rounded-full bg-[var(--env-accent)]" />
                      sensed {m.emotion.emotion} · {m.emotion.intensity_level} · {(m.emotion.confidence * 100).toFixed(0)}%
                      {m.emotion.modalities.length > 1 && ` · ${m.emotion.modalities.join('+')}`}
                    </span>
                  )}
                </div>
              ) : (
                <div key={m.id} className="group mb-8 flex animate-fade-up gap-3">
                  <span className="mt-1 h-7 w-7 shrink-0 rounded-full bg-[radial-gradient(circle_at_30%_25%,#ffb36b,#ff3ea5_45%,#8a5cff_80%,#3b82f6)] shadow-[0_0_18px_-2px_var(--env-accent)]" />
                  <div className="min-w-0 flex-1">
                    {m.error ? (
                      <div className="rounded-xl border border-rose-400/25 bg-rose-500/[0.07] px-3.5 py-2.5 text-[13.5px] text-rose-100">{m.error}</div>
                    ) : m.content ? (
                      <div className={m.streaming ? 'caret-wrap' : ''}>
                        <Markdown text={m.content} />
                      </div>
                    ) : (
                      <div className="flex h-7 items-center gap-2 text-[13px] text-white/45">
                        <span className="flex gap-1">
                          {[0, 1, 2].map((d) => <span key={d} className="h-1.5 w-1.5 animate-pulse-soft rounded-full bg-[var(--env-accent)]" style={{ animationDelay: `${d * 0.18}s` }} />)}
                        </span>
                        <span className="thinking-shimmer">{m.stage === 'composing' ? 'Thinking…' : 'Sensing how you feel…'}</span>
                      </div>
                    )}
                    {m.safety && !m.streaming && <SafetyCard level={m.safety.level} helplines={m.safety.helplines} />}
                    {!m.streaming && !m.error && m.content && (
                      <div className="mt-2 flex items-center gap-1 text-white/40">
                        <button onClick={() => copy(m)} className="rounded-md p-1.5 hover:bg-white/5 hover:text-white" aria-label="Copy reply">
                          {copied === m.id ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                        </button>
                        <button onClick={() => readAloud(m)} className={`rounded-md p-1.5 hover:bg-white/5 hover:text-white ${readingId === m.id ? 'text-white' : ''}`} aria-label={readingId === m.id ? 'Stop reading' : 'Read aloud'}>
                          {readingId === m.id ? <Square className="h-3.5 w-3.5 fill-current" /> : <Volume2 className="h-3.5 w-3.5" />}
                        </button>
                        {i === lastAssistantIdx && (
                          <button onClick={regenerate} disabled={streaming} className="rounded-md p-1.5 hover:bg-white/5 hover:text-white" aria-label="Regenerate reply">
                            <RotateCcw className="h-3.5 w-3.5" />
                          </button>
                        )}
                        {insights && m.strategy && (
                          <span className="ml-1 font-mono text-[10.5px] text-white/35">
                            {m.strategy.replace(/_/g, ' ')}{m.latency ? ` · ${(m.latency.total_ms / 1000).toFixed(1)}s` : ''}{m.firstAudioMs ? ` · voice ${(m.firstAudioMs / 1000).toFixed(1)}s` : ''}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* input */}
        <div className="px-3 pb-[max(12px,env(safe-area-inset-bottom))] pt-1 sm:px-6">
          <div className="mx-auto max-w-3xl">
            {mode === 'chat' && voiceNote && <p className="mb-2 text-center text-xs text-white/55">{voiceNote}</p>}
            {mode === 'talk' ? (
              <TalkControls micOn={micOn} speaking={speaking} level={micLevel} onStopSpeaking={bargeIn}
                onMic={() => { speaker.unlock(); if (micOn) stopTalk(); else void startTalk() }}>
                <VoicePicker voices={voices} value={voiceId} onChange={changeVoice} />
              </TalkControls>
            ) : (
              <>
                {mode === 'listen' && (
                  <div className="mb-2 flex items-center justify-center gap-2">
                    <VoicePicker voices={voices} value={voiceId} onChange={changeVoice} />
                    {speaking && (
                      <button type="button" onClick={bargeIn} className="flex h-9 items-center gap-1.5 rounded-full bg-white/[0.06] px-3 text-[12.5px] text-white/75 ring-1 ring-white/10 hover:bg-white/10">
                        <Square className="h-3 w-3 fill-current" /> Stop
                      </button>
                    )}
                  </div>
                )}
                <Composer value={input} onChange={setInput} onSend={() => send()} onStop={stop} streaming={streaming} autoFocus
                  placeholder={mode === 'listen' ? 'Type, and SENRA will answer out loud…' : undefined}
                  listening={mode === 'chat' ? dictating : undefined} onMic={mode === 'chat' ? toggleDictation : undefined} />
              </>
            )}
            <p className="mt-2 text-center text-[11px] leading-snug text-white/35">
              SENRA is an AI companion, not a therapist. In crisis? Call <a href="tel:14416" className="underline hover:text-white/70">Tele-MANAS 14416</a> or <a href="tel:112" className="underline hover:text-white/70">112</a>.
              {mode === 'talk' && <span className="block text-white/25">Your browser transcribes speech. Short audio clips are analyzed on this device and are not saved.</span>}
            </p>
          </div>
        </div>
      </main>

      {/* insights */}
      {insights && (
        <>
          <div className="fixed inset-0 z-40 bg-black/60 lg:hidden" onClick={toggleInsights} />
          <div className="fixed inset-y-0 right-0 z-50 w-full max-w-[400px] border-l border-white/[0.06] lg:static lg:z-auto lg:w-[380px]">
            <InsightsPanel analysis={analysis} done={done} onClose={toggleInsights}
              cameraOn={cameraOn} camera={cameraTelemetry} face={liveFace}
              micOn={micOn || dictating} micLevel={liveMicLevel} audioDiag={audioDiag}
              liveSpeech={liveSpeechCue} speechTone={speechTone} caption={caption} health={health} />
          </div>
        </>
      )}

      {memoryOpen && <MemoryDialog userId={userId} onClose={() => setMemoryOpen(false)} />}

      {logoutOpen && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-black/70 p-4 backdrop-blur-sm" onClick={() => setLogoutOpen(false)}>
          <div role="dialog" aria-modal="true" aria-label="Log out" onClick={(e) => e.stopPropagation()}
            className="w-full max-w-sm animate-fade-up rounded-3xl border border-white/10 bg-[#0b0b10] p-6 text-center shadow-2xl">
            <span className="mx-auto grid h-12 w-12 place-items-center rounded-2xl bg-white/5 ring-1 ring-white/10"><LogOut className="h-5 w-5" /></span>
            <h2 className="mt-4 text-base font-medium">Log out of SENRA?</h2>
            <p className="mt-1.5 text-[13px] leading-relaxed text-white/55">This ends your current session. Your conversations stay saved on this device for next time.</p>
            <div className="mt-6 grid grid-cols-2 gap-2">
              <button onClick={() => setLogoutOpen(false)} className="rounded-xl bg-white/[0.06] py-2.5 text-sm text-white/80 ring-1 ring-white/10 hover:bg-white/10">Cancel</button>
              <button onClick={logout} className="rounded-xl bg-white py-2.5 text-sm font-medium text-black hover:bg-white/90">Log out</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
