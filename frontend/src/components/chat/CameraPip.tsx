// Camera Manager + Facial Perception — runs entirely in this browser.
//
// MediaPipe Face Landmarker gives 52 facial blendshapes per frame. SENRA first
// learns the user's resting face (a neutral baseline), then scores how far the
// face moves from it towards each expression. Scores are smoothed over time and
// a label only changes after it has held for several frames, so the indicator
// follows real expression changes without flickering.
//
// An expression is an uncertain cue, not a reading of someone's feelings: the
// estimate is shown as such and only lightly influences SENRA (see fusion).

import { useEffect, useRef, useState } from 'react'
import type { FaceLandmarker } from '@mediapipe/tasks-vision'
import { ChevronDown, ChevronUp, VideoOff } from 'lucide-react'
import type { FaceCue } from '../../lib/api'

export type LiveFaceCue = FaceCue & { at: number }
export type CameraFeatures = {
  smile: number
  browTension: number
  eyeOpenness: number
  headPose: 'centered' | 'tilted' | 'turned'
}
export type CameraTelemetry = {
  enabled: boolean
  status: 'starting' | 'loading' | 'live' | 'denied' | 'unavailable'
  faces: number | null
  calibrating: boolean
  dim: boolean
  luma?: number
  fps?: number
  features?: CameraFeatures | null
}
type Expression = FaceCue['expression']

const LABEL: Record<Expression, string> = { happy: 'Happy', surprised: 'Surprised', sad: 'Sad', angry: 'Tense', neutral: 'Neutral' }
const TONE: Record<Expression, string> = { happy: '#fbbf24', surprised: '#38bdf8', sad: '#818cf8', angry: '#fb7185', neutral: '#a1a1aa' }

const FRAME_MS = 140
const CALIBRATION_FRAMES = 8
const HOLD_FRAMES = 3

type Status = 'starting' | 'loading' | 'live' | 'denied' | 'unavailable'

/** Expression evidence from blendshapes, relative to the resting baseline. */
function expressionScores(b: Record<string, number>, base: Record<string, number>) {
  const d = (k: string) => Math.max(0, (b[k] ?? 0) - (base[k] ?? 0))
  const avg = (l: string, r: string) => (d(l) + d(r)) / 2
  const smile = avg('mouthSmileLeft', 'mouthSmileRight')
  const eyeWide = avg('eyeWideLeft', 'eyeWideRight')
  const browUp = d('browInnerUp')
  return {
    happy: Math.min(1, 1.5 * (0.8 * smile + 0.2 * avg('cheekSquintLeft', 'cheekSquintRight'))),
    // jaw opening alone is talking, not surprise — require eyes and brows too
    surprised: Math.min(1, 2.0 * (0.45 * eyeWide + 0.4 * browUp + 0.15 * d('jawOpen')) * (eyeWide > 0.05 || browUp > 0.15 ? 1 : 0.3)),
    sad: Math.min(1, 2.6 * (0.65 * avg('mouthFrownLeft', 'mouthFrownRight') + 0.35 * Math.max(0, browUp - eyeWide)) * (1 - smile)),
    angry: Math.min(1, 2.4 * (0.55 * avg('browDownLeft', 'browDownRight') + 0.25 * avg('noseSneerLeft', 'noseSneerRight') + 0.2 * avg('mouthPressLeft', 'mouthPressRight'))),
  }
}

export default function CameraPip({ enabled, onCue, onStatus, onClose }: { enabled: boolean; onCue: (cue: LiveFaceCue | null) => void; onStatus?: (state: CameraTelemetry) => void; onClose: () => void }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [status, setStatus] = useState<Status>('starting')
  const [faces, setFaces] = useState<number | null>(null)
  const [cue, setCue] = useState<LiveFaceCue | null>(null)
  const [calibrating, setCalibrating] = useState(true)
  const [dim, setDim] = useState(false)
  const [luma, setLuma] = useState<number | undefined>(undefined)
  const [fps, setFps] = useState<number | undefined>(undefined)
  const [features, setFeatures] = useState<CameraFeatures | null>(null)
  const [collapsed, setCollapsed] = useState(false)

  useEffect(() => {
    onStatus?.({ enabled, status, faces, calibrating, dim, luma, fps, features })
  }, [enabled, status, faces, calibrating, dim, luma, fps, features, onStatus])

  useEffect(() => {
    if (!enabled) return
    const video = videoRef.current
    let alive = true
    let stream: MediaStream | null = null
    let landmarker: FaceLandmarker | null = null
    let timer: number | undefined
    let lightTimer: number | undefined
    let lowLight = false
    const base: Record<string, number> = {}
    let calibrated = 0
    const smooth = { happy: 0, surprised: 0, sad: 0, angry: 0 }
    let shown: Expression = 'neutral'
    let pending: Expression = 'neutral'
    let pendingFrames = 0
    setStatus('starting'); setFaces(null); setCue(null); setCalibrating(true)

    const publish = (next: LiveFaceCue | null) => { setCue(next); onCue(next) }

    const start = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false })
        if (!alive || !video) { stream.getTracks().forEach((t) => t.stop()); return }
        video.srcObject = stream
        await video.play()
        setStatus('loading')
        const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision')
        const vision = await FilesetResolver.forVisionTasks('/wasm')
        const opts = (delegate: 'GPU' | 'CPU') => ({
          baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate },
          runningMode: 'VIDEO' as const, numFaces: 2, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
        })
        landmarker = await FaceLandmarker.createFromOptions(vision, opts('GPU')).catch(() => FaceLandmarker.createFromOptions(vision, opts('CPU')))
        if (!alive) { landmarker.close(); return }
        setStatus('live')

        // Low light makes landmarks unreliable: check brightness now and then.
        const probe = document.createElement('canvas')
        probe.width = 32; probe.height = 24
        const pctx = probe.getContext('2d', { willReadFrequently: true })
        const checkLight = () => {
          if (!pctx || video.readyState < 2) return
          pctx.drawImage(video, 0, 0, 32, 24)
          const px = pctx.getImageData(0, 0, 32, 24).data
          let lum = 0
          for (let i = 0; i < px.length; i += 4) lum += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]
          const avgLuma = Math.round(lum / (px.length / 4))
          lowLight = avgLuma < 45
          setLuma(avgLuma)
          setDim(lowLight)
        }
        checkLight()
        lightTimer = window.setInterval(checkLight, 2000)

        let lastTickAt = performance.now()
        let lastFeatureReport = 0
        timer = window.setInterval(() => {
          if (!alive || !landmarker || video.readyState < 2) return
          const now = performance.now()
          const dtMs = now - lastTickAt
          lastTickAt = now
          let result
          try { result = landmarker.detectForVideo(video, now) } catch { return }
          const count = result.faceLandmarks.length
          setFaces(count)
          if (count !== 1) {
            // No face, or several: don't guess whose expression it is.
            pendingFrames = 0
            setFeatures(null)
            publish(null)
            return
          }
          const b = Object.fromEntries((result.faceBlendshapes[0]?.categories ?? []).map((c) => [c.categoryName, c.score]))
          if (now - lastFeatureReport > 450) {
            lastFeatureReport = now
            const smile = +Math.min(1, ((b.mouthSmileLeft ?? 0) + (b.mouthSmileRight ?? 0)) / 2).toFixed(2)
            const browTension = +Math.min(1, ((b.browDownLeft ?? 0) + (b.browDownRight ?? 0)) / 2).toFixed(2)
            const eyeOpenness = +Math.max(0, Math.min(1, 1 - ((b.eyeBlinkLeft ?? 0) + (b.eyeBlinkRight ?? 0)) / 2)).toFixed(2)
            let headPose: CameraFeatures['headPose'] = 'centered'
            const mat = result.facialTransformationMatrixes?.[0]?.data
            if (mat && mat.length >= 11) {
              const yaw = Math.abs(mat[2] ?? 0)
              const roll = Math.abs(mat[1] ?? 0)
              if (yaw > 0.34) headPose = 'turned'
              else if (roll > 0.22) headPose = 'tilted'
            }
            setFps(dtMs > 0 ? Math.min(30, Math.round(1000 / dtMs)) : undefined)
            setFeatures({ smile, browTension, eyeOpenness, headPose })
          }
          if (calibrated < CALIBRATION_FRAMES) {
            for (const [k, v] of Object.entries(b)) base[k] = calibrated === 0 ? v : (base[k] * calibrated + v) / (calibrated + 1)
            calibrated++
            if (calibrated === CALIBRATION_FRAMES) setCalibrating(false)
            return
          }
          const s = expressionScores(b, base)
          for (const k of Object.keys(smooth) as (keyof typeof smooth)[]) smooth[k] = 0.7 * smooth[k] + 0.3 * s[k]
          const ranked = (Object.entries(smooth) as [Expression, number][]).sort((x, y) => y[1] - x[1])
          const [top, topScore] = ranked[0]
          const candidate: Expression = topScore >= 0.3 ? top : 'neutral'
          if (candidate === 'neutral') {
            // Let the resting baseline follow slow drift (posture, lighting).
            for (const [k, v] of Object.entries(b)) base[k] = 0.99 * base[k] + 0.01 * v
          }
          pendingFrames = candidate === pending ? pendingFrames + 1 : 1
          pending = candidate
          if (pendingFrames >= HOLD_FRAMES) shown = candidate
          const raw = shown === 'neutral' ? 1 - topScore : smooth[shown as keyof typeof smooth]
          const separation = shown === 'neutral' ? 1 : 1 - 0.5 * ranked[1][1]
          const confidence = Math.max(0, Math.min(1, raw * separation * (lowLight ? 0.5 : 1)))
          publish({ expression: shown, confidence: +confidence.toFixed(3), at: Date.now() })
        }, FRAME_MS)
      } catch (error) {
        if (!alive) return
        const name = error instanceof DOMException ? error.name : ''
        setStatus(name === 'NotAllowedError' || name === 'SecurityError' ? 'denied' : 'unavailable')
        publish(null)
      }
    }
    void start()
    return () => {
      alive = false
      window.clearInterval(timer)
      window.clearInterval(lightTimer)
      landmarker?.close()
      stream?.getTracks().forEach((t) => t.stop())
      if (video) video.srcObject = null
      onCue(null)
    }
  }, [enabled, onCue])

  if (!enabled) return null

  const face = faces === 1 ? 'Face detected' : faces === 0 ? 'No face in view' : faces != null && faces > 1 ? 'Multiple faces' : 'Looking…'
  const dot = faces === 1 ? 'bg-emerald-400' : faces != null && faces > 1 ? 'bg-amber-400' : 'bg-white/40'
  const failed = status === 'denied' || status === 'unavailable'
  const emotion = cue && faces === 1 && !calibrating ? cue : null

  return (
    <div className="pointer-events-auto w-[148px] overflow-hidden rounded-2xl border border-white/10 bg-black/75 shadow-[0_18px_50px_-18px_rgba(0,0,0,0.9)] backdrop-blur-md sm:w-[184px]">
      <div className={`relative bg-black ${collapsed ? 'hidden' : 'aspect-[4/3]'}`}>
        <video ref={videoRef} muted playsInline aria-label="Live camera preview" className={`h-full w-full -scale-x-100 object-cover transition-opacity duration-500 ${status === 'live' ? 'opacity-100' : 'opacity-40'}`} />
        {failed && (
          <div className="absolute inset-0 grid place-items-center p-3 text-center text-[11px] leading-snug text-white/70">
            <span><VideoOff className="mx-auto mb-1.5 h-4 w-4" />{status === 'denied' ? 'Camera blocked. Allow it from the address bar.' : 'No camera available.'}</span>
          </div>
        )}
        {!failed && status !== 'live' && <div className="absolute inset-0 grid place-items-center text-[11px] text-white/60">{status === 'loading' ? 'Loading face model…' : 'Starting camera…'}</div>}
        {status === 'live' && (
          <span className="absolute left-1.5 top-1.5 flex items-center gap-1.5 rounded-full bg-black/60 px-2 py-0.5 text-[10px] text-white/80 backdrop-blur">
            <span className={`h-1.5 w-1.5 rounded-full ${dot} ${faces === 1 ? 'animate-pulse-soft' : ''}`} />{face}
          </span>
        )}
      </div>
      <div className="flex items-center gap-2 px-2.5 py-2">
        <span className="h-2 w-2 shrink-0 rounded-full transition-colors duration-700" style={{ background: emotion ? TONE[emotion.expression] : '#52525b' }} />
        <div className="min-w-0 flex-1 leading-tight">
          <div className="truncate text-[12px] text-white/90">
            {failed ? 'Camera off' : status !== 'live' ? 'Camera starting' : faces !== 1 ? face : calibrating ? 'Learning your resting face…' : emotion ? LABEL[emotion.expression] : '—'}
          </div>
          {emotion && (
            <div className="mt-1 h-[3px] w-full overflow-hidden rounded-full bg-white/10" title="How clear the expression signal is">
              <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${Math.round(emotion.confidence * 100)}%`, background: TONE[emotion.expression] }} />
            </div>
          )}
        </div>
        <button type="button" onClick={() => setCollapsed((c) => !c)} aria-label={collapsed ? 'Show camera preview' : 'Hide camera preview'} className="grid h-6 w-6 shrink-0 place-items-center rounded-full text-white/55 hover:bg-white/10 hover:text-white">
          {collapsed ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronUp className="h-3.5 w-3.5" />}
        </button>
      </div>
      {!collapsed && (
        <p className="border-t border-white/[0.06] px-2.5 py-1.5 text-[10px] leading-snug text-white/40">
          {dim ? 'Low light — expression reading is less reliable.' : 'Estimate only · video never leaves this device.'}
          {failed && <button type="button" onClick={onClose} className="ml-1 underline">Close</button>}
        </p>
      )}
    </div>
  )
}
