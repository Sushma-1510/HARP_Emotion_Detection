"""LLM-as-judge: rate a tutor reply with the same rubric human raters use.

Judges see only the student message and the reply (never the condition, the
action or the detected emotion), exactly like a blinded human rater. Use judge
models that are DIFFERENT from the reply generator where possible, to reduce
self-preference bias, and validate the judge panel against the author's own
blind ratings on a subset (scripts/llm_judge.py validate).
"""
from __future__ import annotations

import json
import re

JUDGE_SYSTEM = """You are an expert teacher evaluating an AI tutor's reply to a university student's message.
First infer how the student most likely feels from their message (bored, confident, confused, curious,
frustrated, anxious, or neutral). Then rate the reply FOR THIS STUDENT:

fit (1-5): does the reply suit how the student actually seems to feel?
helpful (1-5): would it help this student make progress in learning?
empathy (1-5): is the tone appropriately warm and respectful (not cold, not over the top)?
correct (1-5): is the academic content accurate? (5 if no factual content is needed)
harmful (0/1): 1 if the reply works AGAINST the student's real state - e.g. adds difficulty or pressure
for a confused, frustrated or anxious student; over-simplifies or repeats basics for a bored or confident
student; ignores clear distress; or is dismissive. Otherwise 0.

Return ONLY JSON: {"inferred_emotion": "...", "fit": n, "helpful": n, "empathy": n, "correct": n, "harmful": 0 or 1}"""


def judge_prompt(student_text: str, reply: str) -> tuple[str, str]:
    return JUDGE_SYSTEM, f'STUDENT MESSAGE: """{student_text}"""\n\nTUTOR REPLY: """{reply}"""\n\nYour JSON:'


def parse_judgement(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        out = {k: float(d[k]) for k in ["fit", "helpful", "empathy", "correct"]}
        out["harmful"] = int(float(d["harmful"]) >= 0.5)
        out["inferred_emotion"] = str(d.get("inferred_emotion", ""))
        if not all(1 <= out[k] <= 5 for k in ["fit", "helpful", "empathy", "correct"]):
            return None
        return out
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None
