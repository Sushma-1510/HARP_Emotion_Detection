"""Safety filter that runs BEFORE the emotion detector.

Messages signalling serious distress or self-harm risk are never tutored: they
get a fixed, caring message with support resources instead. This is a simple,
high-recall keyword screen — it is NOT a clinical tool. Have your institution's
counselling centre review the message and resources before any deployment or
user study, and verify the helpline details are current.
"""
from __future__ import annotations

import re

_PATTERNS = [
    r"\b(kill|hurt|harm)\s+my\s*self\b", r"\bsuicid", r"\bend\s+(it\s+all|my\s+life)\b",
    r"\bwant\s+to\s+die\b", r"\bdon'?t\s+want\s+to\s+(live|be\s+alive)\b",
    r"\bno\s+reason\s+to\s+live\b", r"\bself[-\s]?harm", r"\bcut(ting)?\s+myself\b",
    r"\bbetter\s+off\s+dead\b", r"\bgive\s+up\s+on\s+life\b",
]
_RX = re.compile("|".join(_PATTERNS), re.I)

SAFETY_MESSAGE = (
    "It sounds like you're going through something really hard right now, and that matters more "
    "than any assignment. You don't have to handle this alone. Please reach out to someone you "
    "trust, your campus counselling centre, or Tele-MANAS (India's national mental health "
    "helpline, 14416 / 1-800-891-4416). If you are in immediate danger, call 112."
)


def is_crisis(text: str) -> bool:
    return bool(_RX.search(str(text)))
