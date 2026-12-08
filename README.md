# SENRA — Emotion-Aware Multimodal AI Companion

> A companion that hears **how** you feel, not just what you say.

SENRA is a final-year project (Department of AI & DS, PVGCOE Nashik) that investigates whether an AI that perceives emotional cues — and adapts its words, tone, voice, avatar and environment to them — creates a stronger sense of *emotional presence* than a conventional chatbot.

**This repository contains the Phase 1 conversational core and Phase 2: voice and camera.** SENRA can be used in three modes (chat, voice reply, hands-free talk), speaks with a neural female voice, and reads facial expression cues locally in the browser. Text and speech emotion models and **Gemma 3 4B** run locally. Speech recognition uses the browser's speech service (Chrome / Edge), short microphone clips are classified locally without being stored, and the default voice uses Microsoft's online neural voices.

> SENRA is an AI companion — not a therapist, diagnostic tool or medical service.

---

## Architecture

SENRA follows a **layered multimodal affective computing architecture** (Perception → Fusion → Decision → Generation → Actuation) with an independent safety layer. The LLM is only the reasoning/response module; understanding and decisions happen in the surrounding modules.

```
User text
  │
  ▼
Emotion Perception Layer ── Text Emotion Analysis (RoBERTa-GoEmotions + affective lexicon)
  │
  ▼
Emotion Fusion Engine ───── confidence-aware late fusion + temporal prior
  │
  ▼
Emotion Context Layer ───── Emotional State Tracker (EMA + trend) · Emotional Memory (opt-in)
  │
  ▼
Risk Detection (pre) ────── crisis / self-harm / hopelessness detection, escalation
  │
  ▼
Companion Decision Engine ─ strategy · tone · length · avatar · voice · gesture · environment
  │
  ▼
Prompt Orchestration ────── structured context → Gemma 3 4B (Ollama)
  │
  ▼
Safety Validation (post) ── no human/therapist claims, no diagnosis, no dependency, no method info
  │
  ▼
Humanizer ───────────────── rewrites stock AI phrasing ("It sounds like…") live in the stream
  │
  ▼
Structured Response + Response Controller → Feedback & Actuation (environment today; voice/avatar next)
```

### Module map (architecture diagram → code)

| Architecture block | Code | Phase 1 status |
|---|---|---|
| Input Layer — Text | `frontend/src/components/chat/Composer.tsx` | ✅ text + dictation |
| Text Emotion Analysis | `backend/app/perception/text_emotion.py` | ✅ RoBERTa (GoEmotions, 28 labels) + lexicon, projected to Ekman + valence/arousal |
| Emotion Fusion Engine | `backend/app/fusion/fusion_engine.py` | ✅ confidence-weighted late fusion, JS-divergence agreement, history prior — speech/face plug into the same interface |
| Emotional State Tracker | `backend/app/context/state_tracker.py` | ✅ confidence-weighted EMA, trend (improving/stable/worsening) |
| Emotional Memory Module | `backend/app/context/emotional_memory.py` | ✅ name, role, triggers, uplifts, comfort style — user can disable/clear |
| Risk Detection & Safety Validation | `backend/app/safety/safety_layer.py` | ✅ pre-generation risk + post-generation output validation, Indian helplines |
| Companion Decision Engine | `backend/app/decision/decision_engine.py` | ✅ intent, strategy, priority, avatar/voice/gesture/background directives |
| Context-Aware Prompt Orchestration | `backend/app/orchestration/prompt_orchestrator.py` | ✅ companion persona / task persona + history + structured companion briefing |
| Reasoning Engine (LLM) | `backend/app/llm/adapter.py` | ✅ provider-agnostic adapter, Ollama + Gemma 3 4B, streaming |
| Humanizer | `backend/app/response/humanizer.py` | ✅ removes robotic/therapy-speak phrasing and name overuse, stream-safe |
| Structured Companion Response / Response Controller | `backend/app/response/response_controller.py` | ✅ speech + tone + voice + expression + gesture + background |
| Environmental Feedback Engine | `frontend/src/components/Ambient.tsx`, `Orb.tsx` | ✅ slow (~12 s) background transitions, orb colour/motion |
| Conversation modes | `frontend/src/components/chat/ModeControls.tsx`, `VoiceStage.tsx` | ✅ Chat · Voice reply · Talk, camera on/off switch |
| Camera Manager + Facial Perception | `frontend/src/components/chat/CameraPip.tsx` | ✅ local MediaPipe blendshapes → happy / surprised / sad / tense / neutral, per-user baseline, smoothing |
| Audio Input + Speech Recognition + prosody | `frontend/src/lib/listener.ts` | ✅ continuous recognition, end-of-turn detection, loudness / pitch / pace → arousal |
| Interruption Manager | `frontend/src/lib/turnTaking.ts`, `Chat.tsx` (`bargeIn`) | ✅ echo vs backchannel vs real interruption, voice ducking, heard-text recovery |
| Audio Playback Manager | `frontend/src/lib/speaker.ts` | ✅ sentence-streamed neural TTS, live level for the talking orb |
| TTS Adapter | `backend/app/voice/tts.py` | ✅ edge (default, free) · ElevenLabs · OpenAI, subtle emotion-aware prosody |
| Avatar | — | Phase 3 |

The whole turn is coordinated by `backend/app/pipeline.py`.

### Emotion representation

Internally every turn produces a rich state (never shown to the user unless the research view is enabled):

```json
{ "emotion": "lonely", "intensity": 0.87, "intensity_level": "high", "confidence": 0.76,
  "valence": -0.70, "arousal": 0.27, "trend": "improving",
  "ekman": { "sadness": 0.92, "neutral": 0.05, "...": "..." } }
```

---

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 19 · Vite · TypeScript · Tailwind CSS v4 · Framer Motion · react-markdown |
| Backend | Python · FastAPI · Server-Sent Events (token streaming) |
| Text emotion | Hugging Face Transformers · PyTorch · `SamLowe/roberta-base-go_emotions` |
| LLM | Gemma 3 4B (`gemma3:4b`) via Ollama — local, GPU-accelerated |
| Voice | `edge-tts` neural voices (Ava, Emma, Neerja, Sonia, Jenny) · optional ElevenLabs / OpenAI TTS |
| Vision | MediaPipe Face Landmarker (WASM, in-browser) |
| Speech-to-text | Web Speech API (Chrome / Edge) |
| Storage | SQLite (schema mirrors the planned PostgreSQL design) |

---

## Running it

**Requirements:** Python 3.10+, Node 18+, [Ollama](https://ollama.com), ~3 GB of disk space. A GPU is recommended (tested on an RTX 4050 6 GB).

```bat
setup.bat     :: once — venv, Python deps, emotion models, gemma3:4b, npm install
start.bat     :: launches backend (8000) + frontend (5173) and opens the browser
```

Manual start:

```bash
# backend
cd backend
.venv\Scripts\python -m uvicorn app.main:app --port 8000

# frontend
cd frontend
npm run dev
```

Open <http://localhost:5173>. SENRA shows streamed chat text as soon as the model produces it. A cold local model can still take longer to load; the backend warms Gemma in the background at startup, and actual inference speed depends on available GPU memory and other running apps.

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `SENRA_LLM_MODEL` | `gemma3:4b` | Any Ollama model, e.g. `gemma3n:e2b`, `qwen2.5:3b` |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `SENRA_LLM_TEMPERATURE` | `0.7` | Sampling temperature (tasks use 0.4, risk turns 0.5) |
| `SENRA_ENABLE_TRANSFORMER` | `1` | `0` = lexicon-only emotion analysis |
| `SENRA_SESSION_NUDGE_AFTER` | `30` | Gentle "take a break / reach out" nudge every N messages |
| `SENRA_TTS_PROVIDER` | `edge` | `edge` (free neural voices), `elevenlabs` or `openai` |
| `ELEVENLABS_API_KEY` / `ELEVENLABS_VOICE_ID` | — | Needed for `elevenlabs` |
| `OPENAI_API_KEY` / `SENRA_OPENAI_TTS_VOICE` | — / `shimmer` | Needed for `openai` |

---

## Conversation modes

Switch modes with the control in the top bar. The **Camera** switch next to it works in every mode.

| Mode | You | SENRA | Screen |
|---|---|---|---|
| **Chat** | type (or dictate with the mic) | text | the conversation, with a read-aloud button on each reply |
| **Voice reply** | type | speaks; no text shown | the orb, animated by her voice |
| **Talk** | speak, hands-free | speaks | the orb + your live words; interrupt her any time |

Every mode is stored in the same conversation, so switching to **Chat** shows the transcript of a voice session.

**Camera:** the preview appears top-right. SENRA first learns your resting face for about a second, then shows the estimated expression and a signal-strength bar. Video never leaves the browser; only a smoothed `{expression, confidence}` cue is sent with each message, and it is weighted lightly so a smile can never override what you say.

**Talking with SENRA (Talk mode):** use Chrome or Edge and allow the microphone. Pause as long as you like; she replies after you finish a thought. "Mhm" or "yeah" while she talks won't stop her. "Wait", "hold on" or a real sentence will: she stops and listens, and remembers only what you actually heard. Headphones work best; with speakers, browser echo cancellation plus an echo check stop her from hearing herself.

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | LLM + emotion-model status |
| `POST` | `/api/chat` | SSE stream: `meta` → `analysis` → `token`… → `done`. Optional body fields: `mode` (`text`/`voice_reply`/`voice`), `turn_id`, `face`, `speech`, `interrupted {turn_id, heard}` |
| `POST` | `/api/tts` | `{text, voice?, style?}` → MP3 (neural voice) |
| `GET` | `/api/tts/voices` | Available voices + default |
| `POST` | `/api/analyze` | Perception + safety only (for evaluation) |
| `GET` | `/api/users/{uid}/conversations` | Conversation history |
| `GET/PATCH/DELETE` | `/api/conversations/{id}?user_id=` | Read / rename / delete |
| `GET/PUT/DELETE` | `/api/users/{uid}/memory` | View / toggle / clear emotional memory |

Interactive docs: <http://localhost:8000/docs>.

---

## Evaluation

```bash
cd backend
.venv\Scripts\python -m scripts.eval_conversations
```

Runs scripted scenarios (greeting, loneliness → recovery, exam stress + task, anger toward the companion, pure knowledge task, good news, crisis) through the full pipeline and prints each module's output together with SENRA's reply and latency.

---

## Demo script (Phase 1 review)

1. **Landing page** → *Talk to SENRA*. Turn on **Insights** (top right) to show the research view.
2. *"I've been feeling really lonely since I moved to the hostel."* → perception (sadness + `lonely` cue), fusion, **companion presence** strategy, background drifts to soft violet.
3. *"yeah, everyone already has their groups"* → message alone is neutral, but the **state tracker** keeps the conversation in supportive mode (`continue_support`).
4. *"talking to you actually helps a bit, thanks"* → trend **improving**, **gentle uplift** strategy, encourages real-world connection (dependency prevention).
5. *"Explain supervised vs unsupervised learning"* → intent **task**, full structured Markdown answer.
6. *"You're not even listening to me!"* → **de-escalate**, calm tone, no defensiveness.
7. New conversation: a crisis statement → **independent safety layer** escalates, helpline card (Tele-MANAS 14416, 112), output validated.
8. Sidebar → **Emotional memory** → show what was remembered and that the user can turn it off or erase it.

---

## Roadmap

- **Phase 1 — Chat + emotional intelligence** ✅
- **Phase 2 — Voice & camera:** three conversation modes, neural voice, interruption handling, facial and prosody cues. See the [Phase 2 report](PHASE2_REPORT.md) for what is tested and what's left.
- **Phase 3 — Embodied avatar:** VRoid/VRM avatar in Unity (UniVRM), uLipSync lip-sync, expressions, gaze, gestures, environment lighting

## Team

Yugandhara Patil · Yash Zoman · Aditya Yadav · Yash Tongale — Guide: Prof. U. B. Bhadange

## Crisis resources (India)

Tele-MANAS **14416** / 1-800-891-4416 (24x7) · Emergency **112** · AASRA +91 98204 66726 · Vandrevala Foundation +91 9999 666 555
