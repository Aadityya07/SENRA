"""Companion Decision Engine.

Turns the fused emotional state, trend, safety assessment and conversational
intent into a *response policy*:

    strategy · response priority · length · tone
    avatar emotion · voice style · gesture · background (environment)

The LLM receives the policy as guidance; the actuation layer (voice / avatar /
environment) receives it as directives. Keeping these decisions outside the
LLM makes behaviour explainable, testable and model-independent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..context.state_tracker import EmotionalTrend
from ..fusion.fusion_engine import FusedEmotion
from ..safety.safety_layer import RiskAssessment

TASK_RX = re.compile(
    r"^\s*(what|what's|whats|how|why|when|where|which|who|can you|could you|would you|please|explain|write|"
    r"summari[sz]e|translate|define|list|give me|show me|tell me about|help me (with|write|understand|plan|study|learn|make|create|fix|solve)|"
    r"solve|calculate|compare|create|generate|make|plan|suggest|recommend|draft|fix|debug|teach|is it|are there|does|do you know)\b",
    re.IGNORECASE,
)
TASK_HINT_RX = re.compile(
    r"\b(code|python|java|javascript|sql|essay|email|resume|recipe|math|equation|algorithm|homework|assignment|"
    r"exam tips|study plan|difference between|example of|steps to|meaning of|in detail|step by step|bullet points)\b",
    re.IGNORECASE,
)
GREETING_RX = re.compile(
    r"^\s*(hi+|hey+|hello+|hola|yo|sup|good (morning|afternoon|evening|night)|namaste|hii+)"
    r"(?:\s+(?:there|senra|friend|you|how are you|how's it going|hru|what'?s up|wsup))?[\s!.?]*$",
    re.IGNORECASE,
)
META_RX = re.compile(r"\b(who|what) are you\b|\bare you (a |an )?(human|real|bot|ai|robot|person|therapist)\b|\byour name\b|\bwho (made|created|built) you\b", re.IGNORECASE)
FIRST_PERSON_FEELING_RX = re.compile(r"\b(i|i'm|im|i've|ive|me|my|myself)\b", re.IGNORECASE)
CLOSING_RX = re.compile(r"^\s*(bye|goodbye|good night|gn|see you|talk later|ttyl|thanks?,? bye)\b", re.IGNORECASE)
WELLBEING_RX = re.compile(
    r"\b(feel(?:ing)? (?:less )?(?:depressed|down|low|better|okay|ok|good)|"
    r"help (?:a |someone |anyone )?(?:who is )?(?:depressed|anxious|struggling|sad)|"
    r"cope with (?:my )?(?:anxiety|stress|depression)|"
    r"(?:depression|anxiety|stress) (?:is|has been) (?:getting|making)|"
    r"stop feeling (?:sad|anxious|depressed))\b", re.IGNORECASE,
)
PLAYFUL_RX = re.compile(r"\b(roast me|tease me|make fun of me|joke with me|say something funny|make me laugh|entertain me)\b", re.IGNORECASE)
COMFORT_RX = re.compile(r"\b(comfort me|need comfort|need a hug|hold me|stay with me|cheer me up)\b", re.IGNORECASE)

# Environment palette (Environmental Feedback Engine). Default is pure black.
BACKGROUNDS = {
    "neutral_black": {"from": "#000000", "to": "#050507", "accent": "#7c5cff"},
    "calm_dark_blue": {"from": "#02040d", "to": "#0a1a3a", "accent": "#4f7dff"},
    "soft_violet": {"from": "#05020b", "to": "#1d1036", "accent": "#a66bff"},
    "warm_amber": {"from": "#080402", "to": "#2a1606", "accent": "#ff9d4d"},
    "gentle_teal": {"from": "#010607", "to": "#06252a", "accent": "#3fd0c9"},
    "muted_indigo": {"from": "#030308", "to": "#141432", "accent": "#7b83ff"},
    "dim_slate": {"from": "#030405", "to": "#10161c", "accent": "#8fa3b8"},
}


@dataclass
class CompanionDecision:
    intent: str
    strategy: str
    priority: str
    length: str
    tone: str
    avatar_emotion: str
    voice_style: str
    voice: dict
    gesture: str
    background: str
    palette: dict
    guidance: list[str] = field(default_factory=list)
    wellbeing_nudge: bool = False

    def to_dict(self) -> dict:
        return {
            "intent": self.intent, "strategy": self.strategy, "priority": self.priority,
            "length": self.length, "tone": self.tone, "avatar_emotion": self.avatar_emotion,
            "voice_style": self.voice_style, "voice": self.voice, "gesture": self.gesture,
            "background": self.background, "palette": self.palette,
            "guidance": self.guidance, "wellbeing_nudge": self.wellbeing_nudge,
        }


VOICE_PRESETS = {
    "soft_slow": {"rate": 0.84, "pitch": -0.14, "pause_ms": 440, "energy": 0.36},
    "tender": {"rate": 0.88, "pitch": -0.07, "pause_ms": 340, "energy": 0.45},
    "calm_steady": {"rate": 0.91, "pitch": -0.05, "pause_ms": 290, "energy": 0.48},
    "warm": {"rate": 1.02, "pitch": 0.05, "pause_ms": 190, "energy": 0.62},
    "bright": {"rate": 1.09, "pitch": 0.12, "pause_ms": 130, "energy": 0.78},
    "excited": {"rate": 1.13, "pitch": 0.16, "pause_ms": 95, "energy": 0.88},
    "clear": {"rate": 1.02, "pitch": 0.02, "pause_ms": 180, "energy": 0.62},
}


def detect_intent(text: str, fused: FusedEmotion) -> str:
    t = text.strip()
    if CLOSING_RX.search(t):
        return "closing"
    if GREETING_RX.match(t):
        return "greeting"
    if META_RX.search(t):
        return "about_senra"
    if COMFORT_RX.search(t):
        return "emotional_share"
    if WELLBEING_RX.search(t):
        return "wellbeing_help"
    if (PLAYFUL_RX.search(t) or fused.emotion == "playful") and fused.valence >= -0.1:
        return "playful"
    emotional = fused.emotion != "neutral" and fused.intensity >= 0.35 and abs(fused.valence) >= 0.25
    is_task = bool(TASK_RX.search(t)) or bool(TASK_HINT_RX.search(t))
    if is_task and not (emotional and fused.valence < -0.3 and FIRST_PERSON_FEELING_RX.search(t) and not TASK_HINT_RX.search(t)):
        return "task_with_feeling" if emotional and fused.valence < -0.3 else "task"
    if emotional:
        return "emotional_share"
    return "conversation"


class CompanionDecisionEngine:
    def decide(self, text: str, fused: FusedEmotion, trend: EmotionalTrend,
               risk: RiskAssessment, user_turns: int, preferences: dict | None = None,
               nudge_after: int = 30) -> CompanionDecision:
        prefs = preferences or {}
        intent = detect_intent(text, fused)
        e, v, i = fused.emotion, fused.valence, fused.intensity
        guidance: list[str] = []
        prev_smoothed = trend.history[-2]["smoothed"] if len(trend.history) >= 2 else None
        wants_comfort = bool(COMFORT_RX.search(text))

        # ---- 1. Safety overrides everything --------------------------------
        if risk.level == "crisis":
            return CompanionDecision(
                intent=intent, strategy="crisis_support", priority="safety", length="moderate",
                tone="calm, steady, serious and caring", avatar_emotion="concerned",
                voice_style="soft_slow", voice=VOICE_PRESETS["soft_slow"], gesture="hand_to_chest",
                background="dim_slate", palette=BACKGROUNDS["dim_slate"],
                guidance=[
                    "The user may be in danger. Respond with calm, deeply caring seriousness. No jokes, no emojis, no lists of tips.",
                    "Acknowledge their pain warmly and thank them for telling you.",
                    "Clearly and gently urge them to call a crisis line (Tele-MANAS 14416, or 112 in an emergency) or reach out to someone they trust right now.",
                    "Ask gently and directly whether they are safe right now.",
                    "State honestly that you are an AI and cannot replace real human help, while staying right here with them.",
                    "Never tell them they are safe with you or that you can protect them.",
                ],
            )

        # ---- 2. Choose strategy by intent + affect --------------------------
        if intent == "task":
            strategy, priority, tone = "inform", "informational", "clear, warm and sharp"
            length = "detailed" if len(text) > 60 or re.search(r"\b(explain|in detail|step by step|essay|code|write)\b", text, re.I) else "moderate"
            avatar, voice, gesture, bg = "attentive", "clear", "open_palm", "neutral_black"
            guidance.append("Start directly with the answer. No stiff greeting, no fluff.")
        elif intent == "wellbeing_help":
            strategy, priority, tone = "supportive_help", "emotional", "warm, grounded and practical"
            length = "moderate"
            avatar, voice, gesture, bg = "soft_concern", "tender", "gentle_nod", "calm_dark_blue"
            guidance.extend([
                "Answer their actual question directly and warmly, without a robotic disclaimer or changing the subject.",
                "Offer one or two specific, doable ideas in natural, human prose — never a generic 5-bullet self-care article.",
                "Do not diagnose any condition. If pain has persisted or feels overwhelming, gently suggest talking with a trusted person or professional.",
            ])
        elif intent == "playful":
            strategy, priority, tone = "playful_banter", "conversational", "warm, witty, teasing and light"
            length, avatar, voice, gesture, bg = "brief", "happy", "bright", "head_tilt", "warm_amber"
            guidance.append("Match their playful energy! Be genuinely funny, lightly teasing, and warm — never mean, and never invent things like their shirt or outfit unless they mentioned it. Drop the teasing immediately if their tone turns serious.")
        elif intent == "task_with_feeling":
            strategy, priority, tone = "supportive_help", "emotional", "warm, reassuring and practical"
            length = "detailed"
            avatar, voice, gesture, bg = "soft_concern", "calm_steady", "gentle_nod", "calm_dark_blue"
            guidance.append("Briefly feel with them in one natural line, then help clearly with what they actually asked.")
        elif intent == "greeting":
            strategy, priority, tone = "welcome", "conversational", "warm, relaxed and genuine"
            length, avatar, voice, gesture, bg = "brief", "soft_smile", "warm", "small_wave", "neutral_black"
            guidance.append("Greet them back like a close friend picking up a chat — natural, relaxed, no formal welcome or therapy check-in. Do not drag an earlier heavy mood into a fresh greeting.")
        elif intent == "closing":
            strategy, priority, tone = "farewell", "conversational", "warm, affectionate and kind"
            length, avatar, voice, gesture, bg = "brief", "soft_smile", "warm", "small_wave", "neutral_black"
        elif intent == "about_senra":
            strategy, priority, tone = "self_disclosure", "conversational", "honest, warm and simple"
            length, avatar, voice, gesture, bg = "brief", "soft_smile", "warm", "head_tilt", "neutral_black"
            guidance.append("Be honest and warm: you are SENRA, an AI companion (not a human, not a therapist), while genuinely caring about being there with them.")
        elif wants_comfort or v <= -0.2:
            # Negative affect -> choose the comforting mode that fits the emotion.
            if e in {"angry", "frustrated", "upset"}:
                strategy, tone = "de_escalate", "calm, non-defensive, steady and real"
                avatar, voice, gesture, bg = "concerned", "calm_steady", "none", "dim_slate"
                guidance.append("Stay calm and real. Do not argue, get defensive, or over-apologize. If you got something wrong, own it simply and stay present.")
            elif e in {"anxious", "overwhelmed", "stressed", "uneasy"}:
                strategy, tone = "ground_and_reassure", "slow, tender, steady and comforting"
                avatar, voice, gesture, bg = "soft_concern", "soft_slow", "gentle_nod", "calm_dark_blue"
                guidance.append("Slow the pace down and help them feel held and steadier. Only offer a small grounding thought if it fits naturally — never preach.")
            elif e in {"lonely"}:
                strategy, tone = "companion_presence", "warm, close, gentle and present"
                avatar, voice, gesture, bg = "soft_concern", "tender", "head_tilt", "soft_violet"
                guidance.append("Be real company right now. Warm, unhurried, genuinely glad to be sitting with them.")
            elif e in {"exhausted"}:
                strategy, tone = "comfort", "soft, unhurried and deeply kind"
                avatar, voice, gesture, bg = "soft_concern", "soft_slow", "gentle_nod", "calm_dark_blue"
                guidance.append("Let them rest in the conversation. Zero productivity advice, zero pressure to explain everything.")
            elif e in {"grieving"}:
                strategy, tone = "comfort", "tender, quiet, patient and respectful"
                avatar, voice, gesture, bg = "concerned", "soft_slow", "hand_to_chest", "muted_indigo"
                guidance.append("Honor the loss gently. Do not try to fix it, silver-line it, or rush them.")
            else:
                strategy, tone = "comfort", "tender, soothing, heartfelt and human"
                avatar, voice, gesture, bg = "soft_concern", "tender" if wants_comfort else "soft_slow", "gentle_nod", "calm_dark_blue"
            priority = "emotional"
            if wants_comfort:
                length = "moderate"
                guidance.append("They are directly asking for comfort. Actually comfort them with warmth, softness, and genuine presence (3-4 unhurried sentences) — never brush them off with a cold 1-liner or an interrogation.")
            else:
                length = "detailed" if len(text) > 180 and re.search(r"\b(explain|help me understand|in detail|what should i do)\b", text, re.I) else "moderate"
                if len(text) < 55:
                    length = "brief"
            guidance.append("Speak to what they actually shared in plain, heartfelt words — never clinical templates like 'It sounds like' or 'That feels heavy'.")
            if prefs.get("comfort_style") == "listen":
                guidance.append("They prefer just being listened to: no advice unless asked.")
            elif prefs.get("comfort_style") == "advice":
                guidance.append("They appreciate practical help: after being there for them, share one or two gentle ideas.")
            else:
                guidance.append("Do not jump straight to advice. Only ask a question if it genuinely belongs here.")
        elif v >= 0.3 and prev_smoothed is not None and prev_smoothed < -0.15:
            # Mood lifting after a hard moment: gently glad, not over-excited.
            strategy, priority, tone = "gentle_uplift", "emotional", "warm, softly glad and grounded"
            length = "brief" if len(text) < 35 else "moderate"
            avatar, voice, gesture, bg = "soft_smile", "warm", "gentle_nod", "gentle_teal"
            guidance.append("Their mood is lifting after a rough stretch. Be genuinely glad with them without overdoing it.")
            guidance.append("If they thank you, receive it warmly and simply — no lecture.")
        elif v >= 0.3:
            is_excited = e in {"excited", "proud"} or v >= 0.65 or "!" in text
            strategy, priority = "celebrate", "emotional"
            tone = "lively, bright, delighted and affectionate" if is_excited else "warm, genuinely happy and playful"
            length = "brief" if len(text) < 40 else "moderate"
            avatar = "happy"
            voice = "excited" if is_excited else "bright"
            gesture, bg = "open_palm", "warm_amber"
            guidance.append("Light up with them naturally! React to what they actually said like a thrilled friend — no stiff 'That's wonderful news.' Keep it fresh and real.")
        elif trend.turns >= 2 and trend.smoothed_valence <= -0.25:
            # Neutral-sounding message, but the conversation is still emotionally heavy.
            strategy, priority, tone = "continue_support", "emotional", "gentle, attentive and warm"
            length = "moderate" if len(text) < 100 else "detailed"
            avatar, voice, gesture, bg = "soft_concern", "calm_steady", "head_tilt", "calm_dark_blue"
            guidance.append("They are still carrying something heavy from earlier. Stay close to what they just said without forcing solutions.")
        else:
            strategy, priority, tone = "converse", "conversational", "natural, warm, witty and curious"
            length = "brief" if len(text) < 40 else "moderate"
            avatar, voice, gesture, bg = "attentive", "warm", "head_tilt", "neutral_black"

        # ---- 3. Trend-aware adjustments ------------------------------------
        if trend.trend == "improving" and v > -0.6 and priority == "emotional" and strategy != "celebrate":
            guidance.append("Their mood feels a touch lighter than earlier; let that warmth show gently if it fits.")
            bg = "gentle_teal" if v > -0.2 else bg
        elif trend.trend == "worsening" and priority == "emotional":
            guidance.append("Things have been getting heavier in this chat; slow down and be extra gentle.")
        if risk.level == "elevated":
            priority = "safety"
            tone = "gentle, serious and caring"
            avatar, voice, bg = "concerned", "soft_slow", "dim_slate"
            guidance.append("There are signs of deep hopelessness. Check in kindly about how they are holding up, and mention softly that talking to someone they trust or a helpline like Tele-MANAS (14416) can really help.")

        # ---- 4. Responsible AI: gentle session nudge -----------------------
        nudge = user_turns > 0 and user_turns % nudge_after == 0
        if nudge:
            guidance.append("Near the end of your reply, gently remind them to take a breather or reach out to someone close in real life. Warm, never pushy.")

        return CompanionDecision(
            intent=intent, strategy=strategy, priority=priority, length=length, tone=tone,
            avatar_emotion=avatar, voice_style=voice, voice=VOICE_PRESETS[voice], gesture=gesture,
            background=bg, palette=BACKGROUNDS[bg], guidance=guidance, wellbeing_nudge=nudge,
        )
