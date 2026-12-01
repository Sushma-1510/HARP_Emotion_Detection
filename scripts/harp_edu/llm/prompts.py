"""Prompt templates: reply generation per action, and LLM emotion classification."""
from __future__ import annotations

import json
import re

from harp_edu.labels import E2I, EMOTIONS, STRATEGIES

TUTOR_SYSTEM = """You are a supportive, accurate study tutor replying to a university student's chat message.
Follow the STRATEGY exactly. Rules:
- Be accurate about the academic content; if the message has no academic question, respond to what it says.
- Keep it under 120 words. Plain language. No headings.
- No false or generic praise. Do not guilt, pressure or manipulate the student.
- Do not name or label the student's emotion unless the strategy tells you to ask about it.
- Never mention that an emotion was detected or that you are following a strategy."""


def reply_prompt(student_text: str, action: dict) -> tuple[str, str]:
    a = action["action"]
    if a == "mixed":
        s1, s2 = action["strategies"]
        strat = ("The student may be feeling one of two ways. Write ONE reply that would help in "
                 f"both cases, combining: (1) {STRATEGIES[s1]['instruction']} and "
                 f"(2) {STRATEGIES[s2]['instruction']}")
    else:
        strat = STRATEGIES[a]["instruction"]
    user = f"STRATEGY: {strat}\n\nSTUDENT MESSAGE: \"\"\"{student_text}\"\"\"\n\nWrite your reply to the student."
    return TUTOR_SYSTEM, user


# ── LLM as an emotion classifier (E1 baseline + self-report policy) ────────
CLASSIFY_SYSTEM = f"""You classify the emotion a student expresses in a message about their studies.
Choose exactly one label from: {", ".join(EMOTIONS)}.
Definitions:
- Bored: material feels too easy, repetitive, dull or pointless.
- Confident: student feels they understand / succeeded.
- Confused: student does not understand something.
- Curious: student wants to know more / explore.
- Frustrated: student is annoyed, stuck, repeatedly failing.
- Anxious: student is worried or stressed about performance, exams or deadlines.
- Neutral: no clear emotion (plain question or statement).
Return ONLY JSON: {{"label": "<one label>", "confidence": <number between 0 and 1>}}"""


def classify_prompt(text: str, few_shot: list[tuple[str, str]] | None = None) -> tuple[str, str]:
    shots = ""
    if few_shot:
        shots = "Examples:\n" + "\n".join(
            f'Message: "{t}"\nAnswer: {{"label": "{e}", "confidence": 0.9}}' for t, e in few_shot) + "\n\n"
    return CLASSIFY_SYSTEM, f'{shots}Message: "{text}"\nAnswer:'


def parse_classification(raw: str):
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    label = d.get("label")
    if label not in E2I:  # tolerate case / plain text answers
        label = next((e for e in EMOTIONS if e.lower() in raw.lower()), None)
    try:
        conf = float(d.get("confidence")) if d.get("confidence") is not None else None
    except (TypeError, ValueError):
        conf = None
    return (E2I[label] if label else None), conf
