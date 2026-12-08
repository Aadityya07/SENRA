"""Conversation pacing based on the request and recent interaction."""
from __future__ import annotations

import re

from .decision_engine import CompanionDecision

DETAIL = re.compile(r"\b(in detail|detailed|explain fully|step by step|walk me through|elaborate|say more|tell me more|long answer)\b", re.I)
BRIEF = re.compile(r"\b(keep it short|briefly|short answer|one sentence|quick answer)\b", re.I)
NO_QUESTIONS = re.compile(r"\b(no (?:more )?questions|stop asking|don.t ask|just listen|just stay|just sit with me|comfort me)\b", re.I)
NO_ADVICE = re.compile(r"\b(no advice|don.t (?:want|need) advice|just (?:listen|vent)|not looking for (?:advice|solutions))\b", re.I)
_FILLER_RX = re.compile(r"\b(hmm+|umm?|uh+|mm+)\b", re.I)


def adapt_dialogue(text: str, history: list[dict], decision: CompanionDecision, spoken: bool) -> dict:
    """Adjust an existing safety/affect decision without an extra LLM call."""
    replies = [m["content"] for m in history if m["role"] == "assistant"][-3:]
    question_streak = 0
    for reply in reversed(replies):
        if "?" not in reply:
            break
        question_streak += 1
    safety = decision.priority == "safety"
    if not safety and decision.intent == "task" and re.search(r"\b(I|me|my)\b", text, re.I) and history:
        # Personal follow-up requests should not abruptly become a generic essay.
        decision.intent = "task_with_feeling"
        decision.priority = "emotional"
        decision.guidance.append("This is a personal follow-up. Tailor the answer to the situation already described. Do not restart with a general article or ask for details they already gave.")
    if not safety:
        if BRIEF.search(text):
            decision.length = "brief"
        elif DETAIL.search(text):
            decision.length = "detailed"
        elif decision.intent not in {"greeting", "closing", "playful"}:
            # Several concerns deserve room even without an explicit length request.
            concerns = len(re.findall(r"[.!?;]|\b(?:but|because|also)\b", text, re.I))
            if len(text.split()) >= 65 and concerns >= 3:
                decision.length = "detailed"
        if NO_ADVICE.search(text):
            decision.guidance.append("They want listening, not solutions. Respond to the specific experience; give no exercises, plans or advice.")

    no_q_fit = NO_QUESTIONS.search(text) or question_streak >= 1 or decision.strategy in {"farewell", "gentle_uplift"}
    questions = "needed_for_safety" if safety else "avoid" if no_q_fit else "optional"
    if questions == "avoid":
        decision.guidance.append("Do not ask any question this turn. End with warmth, humor, or grounded presence as a statement.")
    elif questions == "optional":
        decision.guidance.append("Do not end with a question out of habit. Only ask one if you are genuinely curious about a specific thing they brought up; otherwise let a warm statement land.")

    if replies:
        decision.guidance.append("Do not repeat your previous opener, phrasing, or reassurance. Vary how you start.")

    recent_filler = any(_FILLER_RX.search(reply) for reply in replies[-2:])
    filler_cue = "none"
    if spoken and not safety and decision.intent not in {"task", "closing"}:
        if recent_filler:
            decision.guidance.append("Recent replies already used a hesitation ('hmm'/'um'). Do not use any filler this turn.")
        elif decision.strategy in {"playful_banter", "converse", "supportive_help", "continue_support"} and (len(history) // 2) % 3 == 1:
            filler_cue = "ponder"
            decision.guidance.append(
                "For natural spoken rhythm, you may optionally use one light thinking cue like 'Hmm...' or 'Um,' if it genuinely fits mid-thought or before a playful/thoughtful shift. Never force it."
            )
        elif decision.strategy == "celebrate" and (len(history) // 2) % 2 == 0:
            filler_cue = "react"
            decision.guidance.append(
                "A quick natural reaction like 'Oh!' or 'Wait—' can open warmly if it fits."
            )

    if re.search(r"\b(that hurt|you hurt|stop joking|not funny|you.re not listening)\b", text, re.I):
        decision.guidance.append("Repair the moment simply: own the misstep briefly and gently without defending yourself or asking for reassurance.")
    if re.match(r"^\s*(thanks?|thank you)\b", text, re.I) and len(text.split()) < 12:
        decision.length = "brief"
        decision.guidance.append("Receive the thanks warmly and naturally without turning it into a lesson.")
    decision.guidance.append("Only reference things the user actually said in this conversation. Never invent events, people, applications, or reasons they didn't mention.")
    return {"length": decision.length, "questions": questions, "recent_question_streak": question_streak,
            "filler_cue": filler_cue, "channel": "voice" if spoken else "text"}
