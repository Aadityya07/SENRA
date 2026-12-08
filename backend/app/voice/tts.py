"""Text-to-Speech Adapter — SENRA's voice.

Provider-agnostic: the rest of the system asks for ``synthesize(text, voice, style)``
and gets MP3 bytes back. Providers:

* ``edge``        — Microsoft neural voices through the Edge read-aloud service
                    (``edge-tts``). Free, no key, natural and conversational. Default.
* ``elevenlabs``  — most expressive; needs ``ELEVENLABS_API_KEY``.
* ``openai``      — ``gpt-4o-mini-tts``; needs ``OPENAI_API_KEY``.

Voice style comes from the Companion Decision Engine (rate / pitch / energy)
and is applied *subtly*: SENRA should sound calmer or brighter, never theatrical.
"""
from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass

import httpx

from ..config import settings

log = logging.getLogger("senra.tts")


@dataclass(frozen=True)
class Voice:
    id: str
    label: str
    accent: str


# Curated female voices that sound natural in conversation (edge provider).
EDGE_VOICES = [
    Voice("en-US-AvaMultilingualNeural", "Ava", "Warm · American"),
    Voice("en-US-EmmaMultilingualNeural", "Emma", "Bright · American"),
    Voice("en-US-MichelleNeural", "Michelle", "Soft & Warm · American"),
    Voice("en-US-AriaNeural", "Aria", "Expressive · American"),
    Voice("en-IN-NeerjaExpressiveNeural", "Neerja", "Expressive · Indian"),
    Voice("en-GB-SoniaNeural", "Sonia", "Calm · British"),
    Voice("en-US-JennyNeural", "Jenny", "Friendly · American"),
]

_MD_CODE = re.compile(r"```[\s\S]*?```")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF️‍]+")
_STAGE_ACTION = re.compile(r"(?<!\*)\*(?!\*)([a-zA-Z][^*\n]{1,60})\*(?!\*)")


def speech_text(text: str) -> str:
    """Turn a chat reply into something that reads naturally aloud."""
    t = _MD_CODE.sub(" I've put the code in the chat. ", text)
    t = _MD_LINK.sub(r"\1", t)
    t = _URL.sub("the link", t)
    t = _EMOJI.sub("", t)
    t = _STAGE_ACTION.sub("", t)  # never read *smiles* / *hugs* stage directions out loud
    t = re.sub(r"^\s{0,3}(#{1,6}|[-*+]|\d+[.)])\s+", "", t, flags=re.M)  # headings / list markers
    t = re.sub(r"[*_`~|>]+", "", t)
    t = re.sub(r"\s*[—–]\s*", ", ", t)  # em-dash -> natural spoken breath pause
    t = re.sub(r"\buhh+\b", "uh", t, flags=re.I)
    t = re.sub(r"\bumm+\b", "um", t, flags=re.I)
    t = re.sub(r"\bhmm+\b", "hmm", t, flags=re.I)
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def prosody(style: dict | None) -> tuple[str, str, str]:
    """Decision-engine voice parameters -> expressive edge-tts rate / pitch / volume."""
    s = style or {}
    rate = max(-20, min(18, round((float(s.get("rate", 1.0)) - 1.0) * 100)))
    pitch = max(-14, min(14, round(float(s.get("pitch", 0.0)) * 80)))
    volume = max(-14, min(10, round((float(s.get("energy", 0.6)) - 0.6) * 35)))
    return f"{rate:+d}%", f"{pitch:+d}Hz", f"{volume:+d}%"


class TTSError(RuntimeError):
    pass


class TTSProvider:
    name = "base"
    default_voice = ""

    def voices(self) -> list[Voice]:
        return []

    async def synthesize(self, text: str, voice: str | None, style: dict | None) -> bytes:  # pragma: no cover
        raise NotImplementedError


class EdgeTTSProvider(TTSProvider):
    name = "edge"
    default_voice = EDGE_VOICES[0].id

    def voices(self) -> list[Voice]:
        return EDGE_VOICES

    async def synthesize(self, text: str, voice: str | None, style: dict | None) -> bytes:
        import edge_tts  # imported lazily so the backend runs without it

        allowed = {v.id for v in EDGE_VOICES}
        rate, pitch, volume = prosody(style)
        voice = voice if voice in allowed else self.default_voice
        error: Exception | None = None
        # The service occasionally drops a single request; one quick retry
        # avoids a robotic fallback sentence in the middle of a reply.
        for _ in range(2):
            audio = bytearray()
            try:
                async for chunk in edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume).stream():
                    if chunk["type"] == "audio":
                        audio.extend(chunk["data"])
            except Exception as exc:  # network / service errors
                error = exc
                continue
            if audio:
                return bytes(audio)
        raise TTSError(f"edge-tts failed: {error or 'no audio'}")


class ElevenLabsProvider(TTSProvider):
    name = "elevenlabs"

    def __init__(self, key: str, voice: str) -> None:
        self.key = key
        self.default_voice = voice

    def voices(self) -> list[Voice]:
        return [Voice(self.default_voice, "ElevenLabs voice", "Configured")]

    async def synthesize(self, text: str, voice: str | None, style: dict | None) -> bytes:
        energy = float((style or {}).get("energy", 0.6))
        body = {"text": text, "model_id": settings.elevenlabs_model,
                "voice_settings": {"stability": round(0.65 - energy * 0.3, 2), "similarity_boost": 0.8,
                                   "style": round(min(0.5, energy * 0.5), 2), "use_speaker_boost": True}}
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(f"https://api.elevenlabs.io/v1/text-to-speech/{self.default_voice}",
                                  headers={"xi-api-key": self.key, "accept": "audio/mpeg"}, json=body)
        if r.status_code != 200:
            raise TTSError(f"ElevenLabs error {r.status_code}")
        return r.content


class OpenAITTSProvider(TTSProvider):
    name = "openai"

    def __init__(self, key: str, voice: str) -> None:
        self.key = key
        self.default_voice = voice

    def voices(self) -> list[Voice]:
        return [Voice(v, v.title(), "OpenAI") for v in ("shimmer", "nova", "coral", "sage")]

    async def synthesize(self, text: str, voice: str | None, style: dict | None) -> bytes:
        s = style or {}
        tone = "softly and slowly, with gentle pauses" if s.get("rate", 1) < 0.9 else \
            "with bright, warm energy" if s.get("energy", 0.6) > 0.7 else "warmly and naturally, like a close friend"
        body = {"model": "gpt-4o-mini-tts", "voice": voice or self.default_voice, "input": text,
                "instructions": f"Speak {tone}. Conversational, never theatrical.", "response_format": "mp3"}
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post("https://api.openai.com/v1/audio/speech",
                                  headers={"Authorization": f"Bearer {self.key}"}, json=body)
        if r.status_code != 200:
            raise TTSError(f"OpenAI TTS error {r.status_code}")
        return r.content


def build_tts() -> TTSProvider:
    p = settings.tts_provider
    if p == "elevenlabs" and settings.elevenlabs_api_key:
        return ElevenLabsProvider(settings.elevenlabs_api_key, settings.elevenlabs_voice)
    if p == "openai" and settings.openai_api_key:
        return OpenAITTSProvider(settings.openai_api_key, settings.openai_tts_voice)
    if p not in ("edge", ""):
        log.warning("TTS provider %r is not configured (missing API key); using edge", p)
    return EdgeTTSProvider()


class SpeechService:
    """Cleans text, calls the provider and keeps a small cache of recent clips."""

    def __init__(self, provider: TTSProvider) -> None:
        self.provider = provider
        self._cache: OrderedDict[tuple, bytes] = OrderedDict()

    async def speak(self, text: str, voice: str | None, style: dict | None) -> bytes:
        clean = speech_text(text)
        if not clean:
            raise TTSError("nothing to say")
        key = (clean, voice, prosody(style))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        t = time.perf_counter()
        audio = await self.provider.synthesize(clean, voice, style)
        log.info("tts %s: %d chars -> %d bytes in %.0f ms", self.provider.name, len(clean), len(audio),
                 (time.perf_counter() - t) * 1000)
        self._cache[key] = audio
        while len(self._cache) > 64:
            self._cache.popitem(last=False)
        return audio
