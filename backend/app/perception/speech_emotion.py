"""Optional, local speech emotion evidence from a short PCM WAV utterance.

The IEMOCAP model has four broad labels. Its output is a cue, not a diagnosis,
and is deliberately given less weight than the user's words.
"""
from __future__ import annotations

import io
import logging
import threading
import wave

import numpy as np

log = logging.getLogger("senra.speech_emotion")
MODEL = "superb/wav2vec2-base-superb-er"
LABELS = {"neu": "neutral", "hap": "joy", "sad": "sadness", "ang": "anger"}


class SpeechEmotionAnalyzer:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self.status = "loading"

    def load(self) -> None:
        with self._lock:
            if self._model is not None or self.status == "unavailable":
                return
            try:
                from huggingface_hub import snapshot_download
                from transformers import pipeline

                path = snapshot_download(MODEL, local_files_only=True)
                self._model = pipeline("audio-classification", model=path, top_k=4, device=-1)
                # Warm up the inference graph so the first live utterance is fast.
                self._model({"array": np.zeros(8000, dtype=np.float32), "sampling_rate": 16000})
                self.status = "ready"
            except Exception as exc:
                self.status = "unavailable"
                log.warning("Speech emotion model unavailable: %s", exc)

    def analyze_wav(self, data: bytes) -> dict:
        if self._model is None:
            self.load()
        if self._model is None:
            raise RuntimeError("Speech emotion model is not installed")
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
                raise ValueError("Expected mono, 16 kHz, 16-bit PCM WAV")
            if not 4000 <= wav.getnframes() <= 160000:
                raise ValueError("Audio must be between 0.25 and 10 seconds")
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
        with self._lock:
            raw = self._model({"array": samples, "sampling_rate": 16000})
        scores = {LABELS[row["label"]]: round(float(row["score"]), 4) for row in raw if row["label"] in LABELS}
        emotion = max(scores, key=scores.get)
        return {"emotion": emotion, "confidence": scores[emotion], "scores": scores, "source": MODEL}
