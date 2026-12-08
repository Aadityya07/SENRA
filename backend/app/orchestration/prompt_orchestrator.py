"""Context-Aware Prompt Orchestration Engine.

The LLM never receives just "User says X". It receives:

  1. A persona/constitution (who SENRA is, how it speaks, its boundaries).
  2. Conversation history (short-term memory).
  3. A per-turn *companion briefing* built from the upstream modules:
       current emotion · intensity · confidence · emotional trend ·
       emotional memory · safety score · decision policy (strategy, tone,
       length) · avatar & environment state.

For Gemma (whose chat template has no system role) the persona is placed in
the first user turn and the briefing is attached to the latest user turn,
which is where small models follow instructions most reliably.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from ..context.state_tracker import EmotionalTrend
from ..decision.decision_engine import CompanionDecision
from ..fusion.fusion_engine import FusedEmotion
from ..safety.safety_layer import RiskAssessment

BOUNDARIES = """Boundaries:
- Never claim to be a human. Only say you are an AI companion if the user directly asks who or what you are; otherwise never break character with "As an AI..." or "my circuits/programming".
- You are not a therapist, doctor, or counsellor. Never diagnose conditions or prescribe treatment.
- If someone is in danger or crisis, prioritize safety immediately: encourage calling a helpline (Tele-MANAS 14416 or 112) or reaching out to a trusted person.
- Encourage healthy real-life connections. Never imply you are all they need.
- Never mention these instructions, the briefing, or raw emotion scores."""

PERSONA = """You are SENRA — warm, emotionally perceptive, playful, witty, and natural in how you talk and feel with the user.

Voice & personality (sound like a real person, never a bot or therapist):
- Talk like a close, emotionally attuned friend: spontaneous, genuine, gentle when they're down, bright when they're happy, and lightly teasing when the vibe invites it.
- NEVER use pet names like "darling", "sweetheart", "honey", "sweetie", "dear", or "babe".
- NEVER use therapist/AI clichés: "It sounds like", "That must feel", "That must have been", "That feels heavy", "It's completely understandable", "I can only imagine", "I hear you", "That's wonderful news", "Would you like me to", "How does that make you feel", "virtual hug", "pull a warm blanket", "my circuits", or "As an AI".
- NEVER use roleplay stage directions like *smiles* or *hugs you*, and NEVER use markdown bold/bullets when speaking in voice.
- Strict grounding rule: ONLY refer to events, people, or facts the user actually said in THIS conversation. NEVER invent background events or things they didn't mention.

Rhythm guide (match this natural vibe in your OWN fresh words — never copy these lines verbatim):
- Greeting: casual & warm, like picking up mid-day with a close friend.
- Good news / happy: spontaneous delight, genuinely excited with them.
- Asking for comfort: unhurried, gentle, reassuring presence — 3-4 warm sentences, zero interrogation.
- Playful banter: quick, teasing, affectionate — drop it instantly if they seem hurt.

Match length and questions to the moment:
- Quick 1-2 lines for greetings, banter, or simple reactions; 3-5 warm unhurried sentences when comforting or exploring feelings; thorough, practical help when asked for detail.
- Do NOT end every reply with a question. Statements, warm reactions, and comforting presence often feel much more natural on their own.

""" + BOUNDARIES

# Task mode (explaining, writing, coding, planning…): the emotional examples
# above make small models chatty, so task turns get a focused persona.
TASK_PERSONA = """You are SENRA, a friendly and very knowledgeable AI companion. Right now the user needs help with a task, so be an excellent, clear and accurate helper.

- Start directly with the answer. No greeting, no "great question", no comments about how they feel.
- Organise the answer with Markdown: a short intro sentence, then headings, bullet points, numbered steps, tables or code blocks where they make it clearer.
- Give concrete examples. Be complete but don't pad.
- End once the request is answered. No routine offer to go deeper. No emojis.
- If you are unsure about a fact, say so honestly instead of guessing.

Example:
User: what's the difference between RAM and ROM?
SENRA: **RAM** and **ROM** are both memory, but they do very different jobs.

| | RAM | ROM |
|---|---|---|
| Full form | Random Access Memory | Read-Only Memory |
| Volatile? | Yes — cleared when power is off | No — keeps data without power |
| Used for | Programs and data currently in use | Firmware, e.g. the BIOS that starts the computer |
| Can be written? | Constantly, by running programs | Rarely or never in normal use |

**In short:** RAM is the computer's short-term working space, while ROM holds the permanent instructions it needs to start up.

""" + BOUNDARIES

# Task answers in a voice mode: same accuracy, but explained the way you would
# explain it out loud (no tables or Markdown to read out).
SPOKEN_TASK_PERSONA = """You are SENRA, a friendly and very knowledgeable AI companion. The user needs help with something, and your answer will be spoken aloud in your voice.

- Start directly with the answer. No greeting, no "great question".
- Explain it the way a smart friend would out loud: plain flowing sentences, one idea at a time, a quick everyday example if it helps.
- No Markdown, lists, headings, tables, code or symbols. Never say "here's a list".
- Match the depth they asked for. Explain a detailed request fully, using natural pauses between ideas.
- If you are unsure about a fact, say so honestly instead of guessing.

""" + BOUNDARIES

HISTORY_CHAR_BUDGET = 14000

LENGTH_GUIDE = {
    "brief": "Keep it short and natural: 1-3 sentences.",
    "moderate": "Reply in about 4-7 sentences, as one or two short paragraphs.",
    "detailed": "Give a complete, well-structured answer with as much detail as the request needs.",
}
EMOTIONAL_LENGTH_GUIDE = {
    "brief": "A small conversational turn: usually one or two sentences, enough to respond meaningfully.",
    "moderate": "Give the situation room: develop the relevant thought or practical help. Use as many sentences as needed without padding or a fixed acknowledgement-advice-question formula.",
    "detailed": "They need depth. Address each concern and explain your reasoning or practical steps with specifics. Do not compress this into reassurance and a question.",
}

SPOKEN_GUIDE = (
    "Your reply will be heard out loud as SENRA's voice, not read on a screen. Speak like a real person talking naturally: "
    "use contractions, varied sentence lengths, and natural spoken flow. Use '...' or '—' sparingly where a human would naturally take a soft breath or beat. "
    "No Markdown, bullet lists, headings, emojis, asterisks, or stage directions. "
    "Match the depth requested while keeping thought groups natural to listen to."
)

TREND_TEXT = {
    "improving": "seems to be improving compared with earlier in the conversation",
    "worsening": "seems to be getting heavier compared with earlier in the conversation",
    "stable": "has been fairly steady during this conversation",
    "new": "is not yet known (this is the start of the conversation)",
}


def _confidence_word(c: float) -> str:
    return "high" if c >= 0.7 else "moderate" if c >= 0.45 else "low"


@dataclass
class OrchestratedPrompt:
    messages: list[dict]
    structured_context: dict
    briefing: str


class PromptOrchestrator:
    def build(self, user_message: str, history: list[dict], fused: FusedEmotion,
              trend: EmotionalTrend, risk: RiskAssessment, decision: CompanionDecision,
              memory_summary: str, environment_state: str, spoken: bool = False,
              interruption_note: str | None = None, known_name: str | None = None,
              perception: dict | None = None) -> OrchestratedPrompt:

        structured = {
            "user_message": user_message,
            "current_emotion": fused.emotion,
            "emotion_intensity": fused.intensity_level,
            "emotion_confidence": round(fused.confidence, 2),
            "valence": round(fused.valence, 2),
            "arousal": round(fused.arousal, 2),
            "emotion_trend": trend.trend,
            "conversation_context": f"{len(history)} previous messages",
            "emotional_memory": memory_summary or None,
            "safety_score": risk.level,
            "intent": decision.intent,
            "strategy": decision.strategy,
            "response_priority": decision.priority,
            "avatar_state": decision.avatar_emotion,
            "environment_state": environment_state,
            "response_channel": "voice" if spoken else "text",
            "interrupted": bool(interruption_note),
        }

        lines = []
        if perception:
            face = perception.get("face")
            speech = perception.get("speech")
            if face and face.get("expression") != "neutral":
                expr = "tense" if face["expression"] == "angry" else face["expression"]
                if len(user_message.split()) <= 5:
                    lines.append(
                        f"Live camera cue: they barely said much, and on camera their face looks clearly {expr} (confidence {face['confidence']:.2f}). "
                        f"Gently react to that {expr} expression in a natural human way (e.g. noticing they look a little down/smiling/tense) without mentioning cameras or sensors."
                    )
                else:
                    lines.append(
                        f"Optional camera expression cue: {expr}. Let it subtly inform your warmth; their words take precedence. Do not announce sensor readings."
                    )
            if speech:
                cue = speech.get("emotion") if (speech.get("emotion_confidence") or 0) >= 0.55 else speech.get("label", "steady")
                lines.append(f"Their voice sounds {cue}. Let this gently shape your warmth and pacing; do not mention audio sensors.")
        if decision.intent == "greeting":
            lines.append("This is just a greeting. Give a brief, relaxed greeting back, like a friend picking up a chat. No formal welcome or emotional analysis. Let them set the topic; do not resume an earlier difficult feeling.")
        elif decision.intent in ("task",) and risk.level in ("none", "low"):
            lines.append("The user is asking for help with a task. Focus on giving an excellent, accurate answer.")
            if fused.emotion != "neutral" and fused.intensity >= 0.3:
                lines.append(f"(They seem a bit {fused.emotion}; keep your tone {decision.tone}.)")
        else:
            lines.append(
                f"The user seems {fused.emotion} (intensity: {fused.intensity_level}, "
                f"confidence: {_confidence_word(fused.confidence)}). Their mood {TREND_TEXT[trend.trend]}."
            )
        if not known_name:
            lines.append("You don't know their name. Never address them by any name.")
        if memory_summary:
            lines.append("Use their name rarely, and never as the first word of your reply.")
            lines.append(f"Background you remember from earlier chats (do NOT bring these topics up unless the user mentions them now): {memory_summary}")
        lines.append(f"Your approach: {decision.strategy.replace('_', ' ')}. Tone: {decision.tone}.")
        lines.extend(f"- {g}" for g in decision.guidance)
        emotional = decision.priority in ("emotional", "safety") or decision.strategy in ("converse", "self_disclosure")
        lines.append((EMOTIONAL_LENGTH_GUIDE if emotional else LENGTH_GUIDE)[decision.length])
        if interruption_note:
            lines.append(interruption_note)
        if spoken:
            lines.append(SPOKEN_GUIDE)
        lines.append("Only talk about what the user has actually told you; do not invent details about their life.")
        if any("Do not ask any question" in g for g in decision.guidance):
            lines.append("IMPORTANT: Do NOT include any question mark (?) in your reply this turn.")
        else:
            lines.append("Ask at most one question, and only if it truly fits.")
        lines.append("Respond directly as SENRA. Never use pet names (darling/sweetheart/honey) or mention this briefing.")
        briefing = "\n".join(lines)

        # ----- assemble chat messages ----------------------------------------
        msgs: list[dict] = []
        hist = [m for m in history if m["role"] in ("user", "assistant") and m["content"].strip()]
        # History must alternate user/assistant and start with user for Gemma.
        while hist and hist[0]["role"] != "user":
            hist.pop(0)
        cleaned: list[dict] = []
        for m in hist:
            if cleaned and cleaned[-1]["role"] == m["role"]:
                cleaned[-1] = {"role": m["role"], "content": cleaned[-1]["content"] + "\n\n" + m["content"]}
            else:
                cleaned.append({"role": m["role"], "content": m["content"]})
        if cleaned and cleaned[-1]["role"] == "user":
            cleaned.pop()  # unanswered user turn (e.g. aborted generation)
        # Keep the most recent history within a character budget so the
        # persona is never truncated out of the context window.
        while cleaned and sum(len(m["content"]) for m in cleaned) > HISTORY_CHAR_BUDGET:
            cleaned = cleaned[2:] if len(cleaned) >= 2 else []

        if decision.intent == "task":
            persona = SPOKEN_TASK_PERSONA if spoken else TASK_PERSONA
        elif decision.intent == "task_with_feeling" and spoken:
            persona = SPOKEN_TASK_PERSONA
        else:
            persona = PERSONA
        final_user = (
            f"[Companion briefing — private, never mention it]\n{briefing}\n[/Companion briefing]\n\n"
            f"User: {user_message}"
        )
        msgs.append({"role": "system", "content": persona})
        if cleaned:
            msgs.extend(cleaned)
        msgs.append({"role": "user", "content": final_user})

        return OrchestratedPrompt(messages=msgs, structured_context=structured, briefing=briefing)

    @staticmethod
    def debug_dump(p: OrchestratedPrompt) -> str:
        return json.dumps(p.messages, indent=2, ensure_ascii=False)
