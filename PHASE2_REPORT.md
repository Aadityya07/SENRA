# SENRA Phase 2 report: voice, camera and conversation modes

Phase 2 adds SENRA's perception and voice on top of the Phase 1 core (React + FastAPI + SQLite + Ollama/Gemma, text emotion, fusion, safety, memory). Nothing in Phase 1 was removed; chat works as before.

## What the user gets

| Mode | Input | Output | Camera |
|---|---|---|---|
| Chat | text (+ dictation) | text, optional read-aloud | on/off switch |
| Voice reply | text | neural voice only, talking orb | on/off switch |
| Talk | hands-free speech | neural voice, talking orb, live transcript | on/off switch |

## How it works

```
mic ──► listener.ts ── speech-to-text (browser) ──┐
        ├─ loudness / pitch / pace → arousal cue ─┤
        └─ short PCM clip → local wav2vec2 classifier ┤
camera ─► CameraPip.tsx ── MediaPipe blendshapes ─┤  POST /api/chat {mode, face, speech, interrupted}
          → expression + confidence (local only)  │
keyboard ─────────────────────────────────────────┘
                 ▼
 pipeline: text emotion (+ sarcasm check) → fusion (face and speech as weak cues)
           → tracker → safety → decision → prompt (spoken style in voice modes) → Gemma
                 ▼ SSE tokens
 speaker.ts: cut into sentences → POST /api/tts per sentence → Web Audio playback → orb level
 turnTaking.ts: echo / backchannel / interrupt / unsure → bargeIn() → {turn_id, heard}
```

### Voice (TTS)
* **Provider choice:** `edge-tts` (Microsoft neural voices) is the default. It's free and needs no key, and Ava Multilingual sounds natural and conversational rather than robotic. ElevenLabs (most expressive, paid) and OpenAI `gpt-4o-mini-tts` are built in behind the same `TTSProvider` interface. Switch with `SENRA_TTS_PROVIDER`.
* **Female voices offered:** Ava (warm, US, default), Emma (bright, US), Neerja (expressive, Indian English), Sonia (calm, British), Jenny (friendly, US). The picker sits in both voice modes and plays a short sample when changed.
* **Adaptive delivery:** the decision engine's voice preset (rate / pitch / energy) maps to small prosody changes, clamped to −12…+8 % rate, −4…+3 Hz pitch and −8…+4 % volume. A sad conversation sounds softer and slower, good news a little brighter; it is never theatrical.
* **Speech-friendly text:** voice modes add a spoken-style instruction (no Markdown, short flowing sentences), and task questions use a spoken-explanation persona. The server also strips Markdown, links and emoji before synthesis.
* **Latency:** the reply streams sentence by sentence. Measured on the dev machine: about 2.0–2.5 s per edge-tts clip, and about 3.4 s from send to first audio. ElevenLabs Flash would cut that substantially.

### Interruptions
* **Echo:** recognised words that are mostly SENRA's own current sentence are ignored. With speakers, the browser's echo cancellation is the first layer and this check is the second.
* **Backchannel:** "mhm", "yeah", "right", "okay" and similar don't stop her.
* **Interrupt:** "wait", "hold on", "stop", "actually" or any 3+ word utterance stops the voice and the generation right away.
* **Unsure:** one or two other words duck the voice to 25 % for 1.5 s while the system waits to see if more follows.
* **Recovery:** the frontend sends `{turn_id, heard}`. The backend rewrites the stored reply to only the heard text ("… —", with the full text kept in `meta.full_text`) and tells the LLM not to repeat itself. If nothing had been spoken yet, the user's previous and new words are merged into one turn, so no duplicate messages.
* **Silence:** SENRA never prompts "are you still there?". End of turn is about 1.1 s without new words, and recognition restarts quietly after long silences.
* **Noise:** the recogniser is speech-trained (keyboard, cough or door sounds rarely become words), plus mic noise suppression and the minimum-word rules above.

### Camera and emotion
* The face model runs in the browser at about 7 fps (GPU delegate, falling back to CPU), and frames are never uploaded.
* SENRA calibrates a neutral baseline from about 8 frames, then scores the deviation towards happy, surprised, sad and tense, with EMA smoothing and a 3-frame hold before the label changes. Jaw opening alone (talking) doesn't count as surprise. The confidence bar is halved in low light.
* With no face or multiple faces, no cue is sent and the preview says why. Permission-denied and no-camera states are explained in the preview.
* In fusion, the face is weak evidence (reliability 0.25, confidence capped at 0.35). Voice prosody adjusts arousal; an optional local speech classifier supplies weak neutral, joy, sadness or anger evidence when sufficiently confident. Text remains the primary cue.

### Conversation quality fixes
The old few-shot examples, which ended almost every reply with a question, were replaced with short, varied, natural examples. Extra fixes:
* sarcasm detection ("everything is just GREAT")
* a ban on inventing the user's name, plus removal of invented vocatives
* removal of stock openers ("That's wonderful news.", "Absolutely!")
* removal of trailing reflexive offers ("Does that make sense? Would you like me to elaborate?")

## Tests

### December 2026 check

The current 4B default was run through an isolated five-turn script using the user's example sequence (anxious, seeking relief from low mood, greeting, feeling unwell, seeking relief again). Four turns reached the first visible text in roughly 0.8–1.2 seconds and completed in roughly 1.5–1.9 seconds. The greeting had a 13.2-second first-token outlier. The replies stayed short and relevant but still used some generic reassurance. This is a functional check, not a claim of human-equivalent response quality or a guaranteed latency target.

The local wav2vec2 classifier loaded and classified an eight-second sample clip in about 0.7 seconds on this machine after Python startup. A Chrome/Edge hardware check with a real microphone and webcam remains necessary; the local browser preview could not reach the development server in this environment.

| What | How | Result |
|---|---|---|
| Backend unit tests (20) | `python -m unittest discover -s tests -v` | pass |
| Interruption rules | scripted cases (hmm, uh-huh, "wait, no…", "hold on", echo of own sentence) | 11/12 as expected; the 12th was judged echo, the safe outcome |
| Scripted conversations | `/api/chat` greeting → bad day → presentation → sarcasm → topic change; good news; voice task | continuity kept, sarcasm → de-escalate, no invented names, spoken answers without lists |
| Chat mode | browser | works (Phase 1 regression check) |
| Voice reply | browser | reply spoken in 3 neural clips, no text shown, first audio about 3.4 s |
| Interruption recovery | browser, typing over a long spoken answer | stored reply trimmed to heard text, correction answered, no duplicates |
| Layout | 1280×720 and 375×812 | no horizontal overflow; controls fit |
| TypeScript / build / lint | `tsc -b`, `npm run build`, `oxlint` | pass (lint warnings only) |
| Permission denied (mic, camera) | browser pane | clear messages, no crash |

## Not yet verified
The test browser blocks devices, so these must be checked on a real machine in Chrome or Edge:
* live webcam expression tracking, including low light
* hands-free Talk mode with a real microphone
* barge-in through speakers versus headphones
* TV or background speech

## Known limitations
* Speech-to-text needs Chrome or Edge, and audio is processed by the browser vendor's speech service. Firefox and Safari can use Chat and Voice reply but not Talk or dictation.
* edge-tts is an unofficial use of the Edge read-aloud service. It may change or rate-limit; for a production deployment use ElevenLabs or OpenAI via the env vars.
* The speech classifier is trained on acted English emotion and has only four broad labels. It may misread individual voices and languages. Low confidence falls back to prosody alone.
* Another person speaking nearby can still interrupt SENRA (no speaker identification).
* Response quality remains bounded by the local model. The default is now `gemma3:4b`; it still sometimes produces formulaic phrasing and cannot match a reference video exactly.

## Phase 3 readiness
Each `done` event still carries the structured response (speech, tone, emotion, voice parameters, facial expression, gesture, background). `speaker.level()` gives a per-frame loudness for lip-sync or jaw movement, and the camera cue gives a live expression. An avatar can consume all of these without changing the pipeline.
