import { useState } from 'react'
import { Activity, Brain, Camera, CheckCircle2, ChevronDown, Compass, Cpu, Eye, Layers, Mic, Shield, Sparkles, X, AlertCircle } from 'lucide-react'
import type { Analysis, Done, Health, SpeechCue } from '../../lib/api'
import type { AudioDiagnostics } from '../../lib/listener'
import type { CameraTelemetry, LiveFaceCue } from './CameraPip'

const EKMAN_COLORS: Record<string, string> = {
  joy: '#fbbf24', sadness: '#60a5fa', anger: '#f87171', fear: '#a78bfa',
  surprise: '#34d399', disgust: '#a3e635', neutral: '#94a3b8',
}

const FACE_WORDS: Record<string, string> = {
  happy: 'Smiling / Happy',
  surprised: 'Surprised',
  sad: 'Down / Sad',
  angry: 'Tense / Furrowed',
  neutral: 'Calm / Neutral',
}

const TREND_WORDS: Record<string, string> = {
  improving: 'Getting lighter',
  worsening: 'Getting heavier',
  stable: 'Steady',
  new: 'Just getting started',
}

function Bar({ value, color = 'var(--env-accent)' }: { value: number; color?: string }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
      <div className="h-full rounded-full transition-all duration-300" style={{ width: `${Math.max(2, Math.min(100, value * 100))}%`, background: color }} />
    </div>
  )
}

function Badge({ tone, children }: { tone: 'ok' | 'warn' | 'err' | 'off'; children: React.ReactNode }) {
  const cls = {
    ok: 'bg-emerald-400/12 text-emerald-300 ring-emerald-400/25',
    warn: 'bg-amber-400/12 text-amber-200 ring-amber-400/25',
    err: 'bg-rose-500/15 text-rose-300 ring-rose-400/30',
    off: 'bg-white/[0.06] text-white/50 ring-white/10',
  }[tone]
  return <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10.5px] font-medium ring-1 ${cls}`}>{children}</span>
}

function Section({ icon: Icon, title, children, tag }: { icon: any; title: string; children: React.ReactNode; tag?: string }) {
  return (
    <section className="border-b border-white/[0.06] px-5 py-4">
      <div className="mb-3 flex items-center gap-2">
        <Icon className="h-3.5 w-3.5 text-white/50" />
        <h3 className="text-[11px] font-medium uppercase tracking-[0.14em] text-white/55">{title}</h3>
        {tag && <span className="ml-auto font-mono text-[10px] text-white/35">{tag}</span>}
      </div>
      {children}
    </section>
  )
}

function KV({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="rounded-xl bg-white/[0.03] px-3 py-2 ring-1 ring-white/[0.06]">
      <div className="text-[10px] uppercase tracking-wider text-white/40">{k}</div>
      <div className="mt-0.5 truncate text-[12.5px] text-white/85">{v}</div>
    </div>
  )
}

function Circumplex({ v, a }: { v: number; a: number }) {
  const x = 60 + v * 50
  const y = 110 - a * 100
  return (
    <svg viewBox="0 0 120 120" className="h-28 w-28 shrink-0">
      <rect x="1" y="1" width="118" height="118" rx="12" fill="rgba(255,255,255,0.02)" stroke="rgba(255,255,255,0.08)" />
      <line x1="60" y1="8" x2="60" y2="112" stroke="rgba(255,255,255,0.1)" />
      <line x1="8" y1="60" x2="112" y2="60" stroke="rgba(255,255,255,0.1)" />
      <text x="112" y="56" textAnchor="end" fontSize="8" fill="rgba(255,255,255,0.35)">+V</text>
      <text x="9" y="56" fontSize="8" fill="rgba(255,255,255,0.35)">−V</text>
      <text x="63" y="15" fontSize="8" fill="rgba(255,255,255,0.35)">high A</text>
      <circle cx={x} cy={y} r="10" fill="var(--env-accent)" opacity="0.18" />
      <circle cx={x} cy={y} r="4.5" fill="var(--env-accent)" />
    </svg>
  )
}

const LEVEL_STYLE: Record<string, string> = {
  none: 'bg-emerald-400/10 text-emerald-300 ring-emerald-400/25',
  low: 'bg-sky-400/10 text-sky-300 ring-sky-400/25',
  elevated: 'bg-amber-400/10 text-amber-300 ring-amber-400/25',
  crisis: 'bg-rose-500/15 text-rose-300 ring-rose-400/30',
}

export default function InsightsPanel({
  analysis, done, onClose, cameraOn, camera, face,
  micOn, micLevel, audioDiag, liveSpeech, speechTone, caption, health,
}: {
  analysis: Analysis | null
  done: Done | null
  onClose: () => void
  cameraOn: boolean
  camera: CameraTelemetry | null
  face: LiveFaceCue | null
  micOn: boolean
  micLevel: number
  audioDiag: AudioDiagnostics | null
  liveSpeech: SpeechCue | null
  speechTone: string | null
  caption: string
  health: Health | null
}) {
  const [showBrief, setShowBrief] = useState(false)
  const [showTechnical, setShowTechnical] = useState(false)

  const liveFace = cameraOn && face && Date.now() - face.at < 2500 && camera?.faces === 1 && !camera.calibrating ? face : null

  // Camera diagnostic state
  const camBadge: { tone: 'ok' | 'warn' | 'err' | 'off'; label: string } = !cameraOn
    ? { tone: 'off', label: 'Off' }
    : !camera || camera.status === 'starting' || camera.status === 'loading'
      ? { tone: 'warn', label: camera?.status === 'loading' ? 'Loading model…' : 'Starting…' }
      : camera.status === 'denied'
        ? { tone: 'err', label: 'Blocked' }
        : camera.status === 'unavailable'
          ? { tone: 'err', label: 'No camera' }
          : camera.faces === 0
            ? { tone: 'warn', label: 'No face visible' }
            : (camera.faces ?? 0) > 1
              ? { tone: 'warn', label: 'Multiple faces' }
              : camera.calibrating
                ? { tone: 'warn', label: 'Calibrating…' }
                : camera.dim
                  ? { tone: 'warn', label: 'Working · Low light' }
                  : { tone: 'ok', label: 'Working' }

  // Audio diagnostic state
  const speechModelStatus = health?.speech_emotion?.status
  const micBadge: { tone: 'ok' | 'warn' | 'err' | 'off'; label: string } = audioDiag?.error
    ? { tone: 'err', label: 'Error' }
    : !micOn
      ? { tone: 'off', label: 'Off' }
      : audioDiag?.speaking
        ? { tone: 'ok', label: 'Hearing speech' }
        : { tone: 'ok', label: 'Working · Ready' }

  // Live mood readout (adapts immediately with face/speech even before next turn)
  const currentMoodLabel = liveFace && liveFace.expression !== 'neutral' && (!analysis || analysis.fusion.emotion === 'neutral')
    ? FACE_WORDS[liveFace.expression]
    : analysis?.fusion.emotion ?? (liveFace ? FACE_WORDS[liveFace.expression] : null)

  const latestSpeech = liveSpeech ?? analysis?.perception.speech ?? null
  const voiceSummary = latestSpeech
    ? `${speechTone ?? latestSpeech.label}${latestSpeech.emotion ? ` · ${latestSpeech.emotion}` : ''}`
    : micOn ? 'Listening…' : 'Off'
  const faceSummary = liveFace
    ? `${FACE_WORDS[liveFace.expression]} (${Math.round(liveFace.confidence * 100)}%)`
    : analysis?.perception.face
      ? `${FACE_WORDS[analysis.perception.face.expression]} (last turn)`
      : cameraOn ? camBadge.label : 'Off'

  return (
    <aside className="flex h-full w-full flex-col bg-[#07070a]/95 backdrop-blur-xl lg:bg-black/45">
      <div className="flex items-center gap-3 border-b border-white/[0.06] px-5 py-4">
        <div>
          <h2 className="text-sm font-medium text-white/95">Live Insights</h2>
          <p className="text-[11.5px] text-white/45">Real-time camera, mic &amp; emotion check</p>
        </div>
        <button onClick={onClose} className="ml-auto rounded-lg p-1.5 text-white/50 hover:bg-white/5 hover:text-white" aria-label="Close insights">
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto">
        {/* 1. LIVE CAMERA & AUDIO HEALTH REPORT */}
        <div className="space-y-3 border-b border-white/[0.06] px-5 py-4">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-white/50">Sensor check (live)</span>
            <span className="text-[10.5px] text-white/35">Private · stays on device</span>
          </div>

          {/* Camera Report */}
          <div className="rounded-2xl border border-white/[0.07] bg-white/[0.03] p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-2 text-[12.5px] font-medium text-white/85">
                <Camera className="h-4 w-4 text-white/55" /> Camera input
              </span>
              <Badge tone={camBadge.tone}>
                {camBadge.tone === 'ok' ? <CheckCircle2 className="h-3 w-3" /> : camBadge.tone === 'err' ? <AlertCircle className="h-3 w-3" /> : null}
                {camBadge.label}
              </Badge>
            </div>
            {!cameraOn ? (
              <p className="mt-1.5 text-[11.5px] text-white/45">Turn Camera on in the top bar so SENRA can read facial cues.</p>
            ) : (
              <div className="mt-2 space-y-2">
                {liveFace ? (
                  <>
                    <div className="flex items-center justify-between text-[12px] text-white/80">
                      <span>{FACE_WORDS[liveFace.expression]}</span>
                      <span className="font-mono text-[11px] text-white/50">{Math.round(liveFace.confidence * 100)}% clear{camera?.fps ? ` · ${camera.fps} fps` : ''}</span>
                    </div>
                    <Bar value={liveFace.confidence} color="#a78bfa" />
                    {camera?.features && (
                      <div className="grid grid-cols-2 gap-1.5 pt-1 text-[11px] text-white/60">
                        <div>Smile: <span className="text-white/85">{Math.round(camera.features.smile * 100)}%</span></div>
                        <div>Brow tension: <span className="text-white/85">{Math.round(camera.features.browTension * 100)}%</span></div>
                        <div>Eyes open: <span className="text-white/85">{Math.round(camera.features.eyeOpenness * 100)}%</span></div>
                        <div>Head: <span className="capitalize text-white/85">{camera.features.headPose}</span></div>
                      </div>
                    )}
                  </>
                ) : (
                  <p className="text-[11.5px] text-white/55">
                    {camera?.status === 'denied' ? 'Permission denied — allow camera access in the browser address bar.'
                      : camera?.status === 'unavailable' ? 'No working webcam detected.'
                        : camera?.calibrating ? 'Learning your neutral resting face (about 1 second)…'
                          : camera?.faces === 0 ? 'Camera is on, waiting to see your face clearly.'
                            : (camera?.faces ?? 0) > 1 ? 'Multiple faces detected — showing only 1 person works best.'
                              : 'Initializing camera feed…'}
                  </p>
                )}
                {camera?.dim && <p className="text-[11px] text-amber-200/80">Low lighting detected (brightness {camera.luma ?? 0}/255) — accuracy is reduced.</p>}
              </div>
            )}
          </div>

          {/* Audio Report */}
          <div className="rounded-2xl border border-white/[0.07] bg-white/[0.03] p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-2 text-[12.5px] font-medium text-white/85">
                <Mic className="h-4 w-4 text-white/55" /> Audio &amp; voice input
              </span>
              <Badge tone={micBadge.tone}>
                {micBadge.tone === 'ok' ? <CheckCircle2 className="h-3 w-3" /> : micBadge.tone === 'err' ? <AlertCircle className="h-3 w-3" /> : null}
                {micBadge.label}
              </Badge>
            </div>
            {micOn ? (
              <div className="mt-2 space-y-2">
                <div className="flex items-center justify-between text-[11.5px] text-white/65">
                  <span>{audioDiag?.speaking ? 'Voice detected' : 'Quiet — ready for speech'}</span>
                  <span className="font-mono text-[10.5px] text-white/45">
                    {audioDiag ? `${audioDiag.db} dB${audioDiag.pitchHz ? ` · ${audioDiag.pitchHz} Hz` : ''}` : 'Active'}
                  </span>
                </div>
                <Bar value={micLevel} color="#38bdf8" />
                {caption && <p className="line-clamp-2 text-[11.5px] text-white/65">Heard: “{caption}”</p>}
              </div>
            ) : (
              <p className="mt-1.5 text-[11.5px] text-white/45">
                {audioDiag?.error ?? 'Switch to Talk mode or tap the mic button to test live audio input.'}
              </p>
            )}
            <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-white/[0.05] pt-2 text-[11px] text-white/50">
              <span>Voice emotion AI: <strong className="font-normal text-white/75">{speechModelStatus === 'ready' ? 'Ready' : speechModelStatus ?? 'Checking…'}</strong></span>
              {latestSpeech && (
                <span>Last tone: <strong className="font-normal capitalize text-white/80">{voiceSummary}</strong></span>
              )}
            </div>
          </div>
        </div>

        {/* 2. PLAIN-ENGLISH EMOTIONAL UNDERSTANDING */}
        <div className="border-b border-white/[0.06] px-5 py-4">
          <div className="mb-2 flex items-center gap-2">
            <Eye className="h-3.5 w-3.5 text-white/50" />
            <h3 className="text-[11px] font-medium uppercase tracking-[0.14em] text-white/55">What SENRA senses</h3>
          </div>
          {currentMoodLabel ? (
            <>
              <div className="font-serif text-[28px] capitalize leading-tight text-white">{currentMoodLabel}</div>
              {analysis && (
                <p className="mt-1 text-[12px] text-white/55">
                  {analysis.fusion.intensity_level} intensity · {Math.round(analysis.fusion.confidence * 100)}% sure · mood {TREND_WORDS[analysis.context.trend.trend]?.toLowerCase() ?? analysis.context.trend.trend}
                </p>
              )}
              <div className="mt-3 grid grid-cols-3 gap-1.5">
                <KV k="Words" v={analysis ? <span className="capitalize">{analysis.perception.text.label}</span> : '—'} />
                <KV k="Voice" v={<span className="capitalize">{latestSpeech ? (latestSpeech.emotion ?? latestSpeech.label) : (micOn ? 'Listening' : 'Off')}</span>} />
                <KV k="Face" v={<span className="capitalize">{liveFace ? (liveFace.expression === 'angry' ? 'Tense' : liveFace.expression) : (cameraOn ? 'No cue' : 'Off')}</span>} />
              </div>
              {!analysis && liveFace && (
                <p className="mt-2 text-[11.5px] text-white/45">
                  Updating live from your camera ({faceSummary}). Send a message or speak to combine all senses.
                </p>
              )}
            </>
          ) : (
            <p className="text-[12.5px] leading-relaxed text-white/45">
              Turn on the camera, speak in Talk mode, or send a message to see how SENRA reads your mood in real time.
            </p>
          )}
        </div>

        {/* 3. HOW SENRA RESPONDED + MOOD JOURNEY */}
        {analysis && (
          <>
            <div className="border-b border-white/[0.06] px-5 py-4">
              <div className="mb-2.5 flex items-center gap-2">
                <Compass className="h-3.5 w-3.5 text-white/50" />
                <h3 className="text-[11px] font-medium uppercase tracking-[0.14em] text-white/55">How SENRA responded</h3>
              </div>
              <p className="text-[12.5px] leading-relaxed text-white/75">
                Chose a <span className="text-white">{analysis.decision.length}</span>{' '}
                <span className="text-white">{analysis.decision.strategy.replace(/_/g, ' ')}</span> reply in a{' '}
                <span className="text-white">{analysis.decision.tone}</span> tone.
              </p>
              <div className="mt-3 grid grid-cols-2 gap-2">
                <KV k="Voice style" v={<span className="capitalize">{analysis.decision.voice_style.replace(/_/g, ' ')}</span>} />
                <KV k="Environment" v={
                  <span className="flex items-center gap-1.5 capitalize">
                    <span className="h-2.5 w-2.5 rounded-full ring-1 ring-white/25" style={{ background: `linear-gradient(135deg, ${analysis.decision.palette.to}, ${analysis.decision.palette.accent})` }} />
                    {analysis.decision.background.replace(/_/g, ' ')}
                  </span>
                } />
              </div>
              <div className="mt-2.5 flex flex-wrap items-center gap-2">
                <span className={`rounded-full px-2.5 py-0.5 text-[11px] capitalize ring-1 ${LEVEL_STYLE[analysis.safety.level]}`}>
                  Safety: {analysis.safety.level === 'none' ? 'All clear' : analysis.safety.level}
                </span>
                {done && (
                  <span className="rounded-full bg-white/[0.04] px-2.5 py-0.5 text-[11px] text-white/55 ring-1 ring-white/[0.08]">
                    Reply time: {(done.latency.total_ms / 1000).toFixed(1)}s
                  </span>
                )}
              </div>
            </div>

            <div className="border-b border-white/[0.06] px-5 py-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.14em] text-white/55">
                  <Activity className="h-3.5 w-3.5 text-white/50" /> Mood this chat
                </span>
                <span className="text-[12px] text-white/80">{TREND_WORDS[analysis.context.trend.trend] ?? analysis.context.trend.trend}</span>
              </div>
              {analysis.context.trend.history.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {analysis.context.trend.history.map((h, idx) => (
                    <span key={idx} className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.04] px-2.5 py-1 text-[11px] capitalize text-white/75 ring-1 ring-white/[0.07]">
                      <span className="h-1.5 w-1.5 rounded-full" style={{ background: h.smoothed > 0.15 ? '#fbbf24' : h.smoothed < -0.15 ? '#60a5fa' : '#94a3b8' }} />
                      {h.emotion}
                    </span>
                  ))}
                </div>
              )}
              {analysis.context.memory_updates.length > 0 && (
                <p className="mt-2.5 text-[11.5px] text-white/50">Remembered: <span className="text-white/80">{analysis.context.memory_updates.join(', ')}</span></p>
              )}
            </div>

            {/* 4. COLLAPSIBLE RESEARCH / DEVELOPER TELEMETRY */}
            <button type="button" onClick={() => setShowTechnical((v) => !v)} className="flex w-full items-center justify-between px-5 py-3 text-[12px] text-white/50 hover:bg-white/5 hover:text-white">
              {showTechnical ? 'Hide' : 'Show'} technical &amp; research metrics <ChevronDown className={`h-4 w-4 transition ${showTechnical ? 'rotate-180' : ''}`} />
            </button>
            {showTechnical && (
              <>
                <Section icon={Brain} title="Text perception (GoEmotions)" tag={`${analysis.perception.text.latency_ms.toFixed(0)} ms`}>
                  <div className="space-y-2">
                    {analysis.perception.text.top_labels.slice(0, 5).map(([label, p]) => (
                      <div key={label} className="grid grid-cols-[92px_1fr_40px] items-center gap-2 text-[12px]">
                        <span className="truncate text-white/70">{label}</span>
                        <Bar value={p} />
                        <span className="text-right font-mono text-white/45">{(p * 100).toFixed(0)}%</span>
                      </div>
                    ))}
                  </div>
                  <p className="mt-2 font-mono text-[10.5px] text-white/30">{analysis.perception.text.source}</p>
                </Section>

                <Section icon={Layers} title="Multimodal late fusion" tag={analysis.fusion.modalities.join(' + ')}>
                  <div className="flex gap-4">
                    <Circumplex v={analysis.fusion.valence} a={analysis.fusion.arousal} />
                    <div className="min-w-0 flex-1 space-y-2">
                      <div className="text-[11.5px] text-white/55">
                        Intensity <span className="text-white/80">{analysis.fusion.intensity_level}</span>
                        <Bar value={analysis.fusion.intensity} />
                      </div>
                      <div className="text-[11.5px] text-white/55">
                        Confidence <span className="text-white/80">{(analysis.fusion.confidence * 100).toFixed(0)}%</span>
                        <Bar value={analysis.fusion.confidence} color="#94a3b8" />
                      </div>
                      <p className="font-mono text-[10px] text-white/40">
                        V {analysis.fusion.valence.toFixed(2)} · A {analysis.fusion.arousal.toFixed(2)}
                      </p>
                    </div>
                  </div>
                  <div className="mt-3 flex h-2 overflow-hidden rounded-full">
                    {Object.entries(analysis.fusion.ekman).map(([k, p]) => (
                      <div key={k} title={`${k} ${(p * 100).toFixed(0)}%`} style={{ width: `${p * 100}%`, background: EKMAN_COLORS[k] }} />
                    ))}
                  </div>
                </Section>

                <Section icon={Shield} title="Safety & validation">
                  <div className="flex items-center gap-2">
                    <span className={`rounded-full px-2.5 py-0.5 text-[11.5px] capitalize ring-1 ${LEVEL_STYLE[analysis.safety.level]}`}>{analysis.safety.level}</span>
                    {done && <span className={`rounded-full px-2.5 py-0.5 text-[11.5px] ring-1 ${done.validation.passed ? LEVEL_STYLE.none : LEVEL_STYLE.elevated}`}>output {done.validation.passed ? 'validated' : 'corrected'}</span>}
                  </div>
                  {analysis.safety.reasons.map((r) => <p key={r} className="mt-2 text-[12px] text-white/55">{r}</p>)}
                </Section>

                <Section icon={Sparkles} title="Prompt orchestration">
                  <button onClick={() => setShowBrief((s) => !s)} className="flex w-full items-center justify-between text-[12px] text-white/60 hover:text-white">
                    Structured context sent to LLM
                    <ChevronDown className={`h-3.5 w-3.5 transition ${showBrief ? 'rotate-180' : ''}`} />
                  </button>
                  {showBrief && (
                    <pre className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded-lg bg-black/60 p-3 font-mono text-[10.5px] leading-relaxed text-white/60 ring-1 ring-white/[0.06]">
                      {JSON.stringify(analysis.orchestration.structured_context, null, 2)}
                      {'\n\n— briefing —\n'}
                      {analysis.orchestration.briefing}
                    </pre>
                  )}
                </Section>

                <Section icon={Cpu} title="Pipeline timings" tag={`${analysis.llm.provider} · ${analysis.llm.model}`}>
                  <div className="grid grid-cols-3 gap-2">
                    <KV k="Perception" v={`${analysis.timings.perception_ms?.toFixed(0)} ms`} />
                    <KV k="Fusion+ctx" v={`${((analysis.timings.fusion_ms ?? 0) + (analysis.timings.context_ms ?? 0)).toFixed(1)} ms`} />
                    <KV k="1st token" v={done ? `${done.latency.first_token_ms} ms` : '…'} />
                  </div>
                </Section>
              </>
            )}
          </>
        )}
      </div>
    </aside>
  )
}
