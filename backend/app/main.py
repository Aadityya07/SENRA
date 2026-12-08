"""SENRA backend — FastAPI application (REST + Server-Sent Events)."""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from typing import Literal

from .config import settings
from .llm.adapter import OllamaAdapter, build_adapter
from .pipeline import CompanionPipeline
from .perception.speech_emotion import SpeechEmotionAnalyzer
from .storage.database import Database
from .voice.tts import SpeechService, TTSError, build_tts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("senra")

db = Database(settings.db_path)
llm = build_adapter()
pipeline = CompanionPipeline(db, llm)
speech = SpeechService(build_tts())
speech_emotion = SpeechEmotionAnalyzer()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load models in the background so the API is available immediately.
    asyncio.get_running_loop().run_in_executor(None, pipeline.text_emotion.load)
    asyncio.get_running_loop().run_in_executor(None, speech_emotion.load)
    if isinstance(llm, OllamaAdapter):
        asyncio.create_task(llm.warm_up())
    yield


app = FastAPI(title="SENRA — Emotion-Aware Multimodal AI Companion", version="0.2.0-phase2", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


class FaceCue(BaseModel):
    """Smoothed facial-expression estimate computed locally in the browser."""
    expression: Literal["happy", "surprised", "sad", "angry", "neutral"]
    confidence: float = Field(ge=0, le=1)


class SpeechCue(BaseModel):
    """Prosody summary with optional local speech emotion classification."""
    arousal: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    label: Literal["subdued", "steady", "animated"] = "steady"
    emotion: Literal["neutral", "joy", "sadness", "anger"] | None = None
    emotion_confidence: float | None = Field(default=None, ge=0, le=1)
    scores: dict[str, float] | None = None


class Interruption(BaseModel):
    turn_id: str = Field(max_length=64)
    heard: str = Field(default="", max_length=8000)


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=4, max_length=64)
    conversation_id: str | None = None
    message: str = Field(default="", max_length=8000)
    regenerate: bool = False
    # "text": chat, "voice_reply": typed input / spoken reply, "voice": full voice conversation
    mode: Literal["text", "voice_reply", "voice"] = "text"
    turn_id: str | None = Field(default=None, max_length=64)
    face: FaceCue | None = None
    speech: SpeechCue | None = None
    interrupted: Interruption | None = None


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    voice: str | None = Field(default=None, max_length=80)
    style: dict[str, float] | None = None


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class MemorySettings(BaseModel):
    memory_enabled: bool


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ------------------------------------------------------------------ system
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "phase": 2,
        "tts": {"provider": speech.provider.name, "default_voice": speech.provider.default_voice},
        "llm": await llm.health(),
        "text_emotion": {"model": pipeline.text_emotion.model_name, "status": pipeline.text_emotion.status},
        "speech_emotion": {"model": "superb/wav2vec2-base-superb-er", "status": speech_emotion.status},
    }


# -------------------------------------------------------------------- chat
@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    if not req.regenerate and not req.message.strip():
        raise HTTPException(400, "message is empty")

    async def stream():
        try:
            async for ev in pipeline.run_turn(
                    req.user_id, req.conversation_id, req.message, req.regenerate,
                    face=req.face.model_dump() if req.face else None,
                    speech=req.speech.model_dump() if req.speech else None,
                    mode=req.mode, turn_id=req.turn_id,
                    interrupted=req.interrupted.model_dump() if req.interrupted else None):
                if await request.is_disconnected():
                    break
                yield sse(ev["event"], ev["data"])
        except Exception as exc:  # pragma: no cover
            log.exception("chat turn failed")
            yield sse("error", {"message": f"Something went wrong: {exc}"})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ voice
@app.post("/api/speech/analyze")
async def analyze_speech(request: Request):
    """Classify a short utterance locally; never store the audio."""
    data = await request.body()
    if len(data) > 340_000:
        raise HTTPException(413, "Audio is too long")
    try:
        return await asyncio.to_thread(speech_emotion.analyze_wav, data)
    except (ValueError, EOFError) as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))


@app.get("/api/tts/voices")
async def tts_voices():
    p = speech.provider
    return {"provider": p.name, "default": p.default_voice,
            "voices": [{"id": v.id, "label": v.label, "accent": v.accent} for v in p.voices()]}


@app.post("/api/tts")
async def tts(req: TTSRequest):
    try:
        audio = await speech.speak(req.text, req.voice, req.style)
    except TTSError as exc:
        log.warning("tts failed: %s", exc)
        raise HTTPException(503, str(exc))
    return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    """Run only the perception + safety layers (useful for demos / evaluation)."""
    res = await asyncio.to_thread(pipeline.text_emotion.analyze, req.text)
    risk = pipeline.safety.assess(req.text, res.valence, res.intensity)
    return {"text_emotion": res.to_dict(), "safety": risk.to_dict()}


# ----------------------------------------------------------- conversations
@app.get("/api/users/{user_id}/conversations")
async def list_conversations(user_id: str):
    return db.list_conversations(user_id)


@app.get("/api/conversations/{cid}")
async def get_conversation(cid: str, user_id: str):
    conv = db.get_conversation(cid)
    if not conv or conv["user_id"] != user_id:
        raise HTTPException(404, "conversation not found")
    return {**conv, "messages": db.get_messages(cid), "emotions": db.get_emotional_states(cid)}


@app.patch("/api/conversations/{cid}")
async def rename_conversation(cid: str, user_id: str, body: RenameRequest):
    conv = db.get_conversation(cid)
    if not conv or conv["user_id"] != user_id:
        raise HTTPException(404, "conversation not found")
    db.rename_conversation(cid, body.title.strip())
    return {"ok": True}


@app.delete("/api/conversations/{cid}")
async def delete_conversation(cid: str, user_id: str):
    conv = db.get_conversation(cid)
    if not conv or conv["user_id"] != user_id:
        raise HTTPException(404, "conversation not found")
    db.delete_conversation(cid)
    pipeline._last_fused.pop(cid, None)
    return {"ok": True}


# ----------------------------------------------------------------- memory
@app.get("/api/users/{user_id}/memory")
async def get_memory(user_id: str):
    user = db.ensure_user(user_id)
    return {"memory_enabled": user["memory_enabled"], "items": db.get_memory(user_id),
            "profile": pipeline.memory.profile(user_id)}


@app.put("/api/users/{user_id}/memory")
async def set_memory(user_id: str, body: MemorySettings):
    db.set_memory_enabled(user_id, body.memory_enabled)
    return {"ok": True, "memory_enabled": body.memory_enabled}


@app.delete("/api/users/{user_id}/memory")
async def clear_memory(user_id: str, memory_id: int | None = None):
    db.delete_memory(user_id, memory_id)
    return {"ok": True}
