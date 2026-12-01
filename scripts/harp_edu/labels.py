"""Label set, GoEmotions mapping and strategy definitions for the HARP project.

Everything that defines *what* the classes and actions are lives here, so the
whole pipeline (data, models, policy, prompts, evaluation) stays consistent.
"""

# ── 7 academic emotion classes ──────────────────────────────────────────────
EMOTIONS = [
    "Bored",
    "Confident",
    "Confused",
    "Curious",
    "Frustrated",
    "Anxious",
    "Neutral",
]
E2I = {e: i for i, e in enumerate(EMOTIONS)}
NUM_CLASSES = len(EMOTIONS)

# ── GoEmotions (27 + neutral) → academic classes ───────────────────────────
# Only single-label GoEmotions examples whose label appears here are kept.
# GoEmotions has NO boredom label, so Bored comes only from academic data.
# Choices are deliberately conservative; justify them in the paper.
GOEMOTIONS_MAP = {
    "confusion": "Confused",
    "curiosity": "Curious",
    "annoyance": "Frustrated",
    "anger": "Frustrated",
    "disappointment": "Frustrated",
    "pride": "Confident",
    "relief": "Confident",
    "realization": "Confident",
    "nervousness": "Anxious",
    "fear": "Anxious",
    "neutral": "Neutral",
}

# ── Valence grouping (MathBuddy-style baseline: Kar et al., 2025) ──────────
VALENCE = {
    "Confident": "positive",
    "Curious": "positive",
    "Neutral": "neutral",
    "Bored": "negative",
    "Confused": "negative",
    "Frustrated": "negative",
    "Anxious": "negative",
}

# ── Response strategies (the actions the tutor can take) ───────────────────
# The first 7 are the "matched" strategies, one per emotion. "ask" is the
# check-in action. "challenge"/"motivate" exist only for the valence baseline.
STRATEGIES = {
    "scaffold": {
        "for": "Confused",
        "instruction": (
            "Re-explain the concept in simpler terms using one concrete analogy or "
            "example, go one step at a time, and end with a short question that "
            "checks understanding. Keep a little challenge: do not just give away "
            "everything."
        ),
    },
    "acknowledge_breakdown": {
        "for": "Frustrated",
        "instruction": (
            "Briefly acknowledge that this is genuinely frustrating, then break the "
            "problem into the smallest next step the student can do right now. Give "
            "that one concrete step. Do not add extra difficulty or long theory."
        ),
    },
    "raise_challenge": {
        "for": "Bored",
        "instruction": (
            "Assume the student finds the material too easy or repetitive. Offer a "
            "harder variant, a real-world application, or a mini-project that uses "
            "the concept. Keep the tone energetic. Do not re-explain basics."
        ),
    },
    "deepen_explore": {
        "for": "Curious",
        "instruction": (
            "Feed the curiosity: answer the question, then go one level deeper with a "
            "related idea, how it works under the hood, or a good follow-up question "
            "to explore."
        ),
    },
    "stretch_confirm": {
        "for": "Confident",
        "instruction": (
            "Confirm what the student has right (be specific, no generic praise), then "
            "stretch them with a slightly harder variant or ask them to explain it back "
            "in their own words."
        ),
    },
    "reassure_small_steps": {
        "for": "Anxious",
        "instruction": (
            "Calmly normalise the worry (many students feel this), avoid pressure, and "
            "give a short, achievable plan of 2-3 small steps. Emphasise progress over "
            "perfection."
        ),
    },
    "direct_answer": {
        "for": "Neutral",
        "instruction": (
            "Answer the question clearly and accurately in a friendly, neutral tone. "
            "Do not comment on the student's feelings."
        ),
    },
    "ask": {
        "for": None,
        "instruction": (
            "You are not sure how the student is feeling. Give a short, helpful first "
            "response to the content of the message, then ask ONE brief, friendly "
            "check-in question offering two options (for example: is this confusing, "
            "or does it feel too slow/easy?) so you can help in the right way."
        ),
    },
    # valence-baseline-only strategies (MathBuddy-style)
    "challenge": {
        "for": None,
        "instruction": "Challenge the student with a slightly harder follow-up task.",
    },
    "motivate": {
        "for": None,
        "instruction": "Motivate and encourage the student, then help with the question.",
    },
}

MATCHED_STRATEGY = {v["for"]: k for k, v in STRATEGIES.items() if v["for"]}
# Actions HARP chooses between (rows of the harm table).
HARP_ACTIONS = [MATCHED_STRATEGY[e] for e in EMOTIONS] + ["ask"]
