"""Response policies: HARP and all baselines.

Each policy maps (calibrated probability vector p over EMOTIONS, optional extras)
to an action dict: {"action": <strategy key or 'ask' or 'mixed'>, "strategies": [...]}

HARP (Harm-Aware Response Policy)
---------------------------------
Given a harm table C[a, e] (harm of action a when the true emotion is e),
estimated from blind human ratings on message set A:

    expected_harm(a | x) = sum_e p(e | x) * C[a, e]
    a*  = argmin over matched strategies of expected_harm
    ask if expected_harm(ask) + lam <= expected_harm(a*)

`lam` (>= or <= 0) is an extra cost on asking; sweeping it traces the
risk–coverage curve (coverage = share of messages answered without asking).
This is Bayes-optimal cost-sensitive decision-making (Elkan, 2001) with
selective prediction / deferral (Geifman & El-Yaniv, 2017) — the novelty is the
empirically measured emotion-mismatch harm table, not the decision rule.
"""
from __future__ import annotations

import numpy as np

from harp_edu.labels import EMOTIONS, HARP_ACTIONS, MATCHED_STRATEGY, VALENCE

MATCHED = [MATCHED_STRATEGY[e] for e in EMOTIONS]


def _act(a, strategies=None, **info):
    return {"action": a, "strategies": strategies or ([a] if a not in ("mixed",) else []), **info}


# ── baselines ──────────────────────────────────────────────────────────────
def policy_no_emotion(p, **_):
    return _act("direct_answer")


def policy_argmax(p, **_):
    return _act(MATCHED[int(np.argmax(p))])


def policy_oracle(p, true_label: int, **_):
    return _act(MATCHED[true_label])


def policy_valence(p, **_):
    """MathBuddy-style (Kar et al., 2025): aggregate to valence, then
    positive/neutral → challenge, negative → motivate."""
    val = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    for e, pe in zip(EMOTIONS, p):
        val[VALENCE[e]] += pe
    v = max(val, key=val.get)
    return _act("motivate" if v == "negative" else "challenge", valence=v)


def policy_threshold(p, tau_high=0.70, tau_low=0.45, delta=0.15, **_):
    """v1 fixed-threshold tiers."""
    order = np.argsort(p)[::-1]
    p1, p2 = p[order[0]], p[order[1]]
    if p1 < tau_low:
        return _act("ask")
    if p1 - p2 < delta:
        return _act("mixed", [MATCHED[order[0]], MATCHED[order[1]]])
    return _act(MATCHED[order[0]])


def conformal_threshold(probs_cal, y_cal, alpha=0.1) -> float:
    """Split conformal (LAC score = 1 - p_true). Returns qhat."""
    scores = 1 - np.asarray(probs_cal)[np.arange(len(y_cal)), y_cal]
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q, method="higher"))


def policy_conformal(p, qhat: float, **_):
    """Prediction set = {e : 1 - p_e <= qhat}. Singleton → act, else ask."""
    pset = [i for i in range(len(p)) if 1 - p[i] <= qhat]
    if len(pset) == 1:
        return _act(MATCHED[pset[0]], set_size=1)
    return _act("ask", set_size=len(pset))


def policy_llm_self_report(p, llm_conf: float, llm_label: int, tau=0.7, **_):
    """The LLM's own verbalised emotion + confidence (expected to be overconfident)."""
    if llm_label is None or llm_conf is None or llm_conf < tau:
        return _act("ask")
    return _act(MATCHED[llm_label])


# ── HARP ───────────────────────────────────────────────────────────────────
def expected_harm(p, C: np.ndarray) -> np.ndarray:
    """C: (len(HARP_ACTIONS), len(EMOTIONS)). Returns expected harm per action."""
    return np.asarray(C) @ np.asarray(p)


def policy_harp(p, C: np.ndarray, lam: float = 0.0, **_):
    eh = expected_harm(p, C)
    n_matched = len(MATCHED)
    best = int(np.argmin(eh[:n_matched]))
    ask_idx = HARP_ACTIONS.index("ask")
    if eh[ask_idx] + lam < eh[best]:   # ask only when strictly safer
        return _act("ask", expected_harm=float(eh[ask_idx]))
    return _act(HARP_ACTIONS[best], expected_harm=float(eh[best]))


POLICIES = {
    "no_emotion": policy_no_emotion,
    "argmax": policy_argmax,
    "valence": policy_valence,
    "threshold": policy_threshold,
    "conformal": policy_conformal,
    "llm_self_report": policy_llm_self_report,
    "harp": policy_harp,
    "oracle": policy_oracle,
}


# ── offline evaluation with a harm table ───────────────────────────────────
def realised_harm(action: dict, true_label: int, C: np.ndarray) -> float:
    """Harm of an action for the true emotion, looked up in C (offline estimate).
    'mixed' is approximated as the mean of its two strategies; valence-baseline
    actions are not in C and return NaN (they must be rated directly)."""
    a = action["action"]
    if a == "mixed":
        return float(np.mean([C[HARP_ACTIONS.index(s), true_label] for s in action["strategies"]]))
    if a in HARP_ACTIONS:
        return float(C[HARP_ACTIONS.index(a), true_label])
    return float("nan")


def risk_coverage(probs, y, C, lams=None):
    """Sweep the ask cost and return (coverage, mean harm on answered, overall harm)."""
    lams = np.linspace(-0.5, 0.5, 41) if lams is None else lams
    rows = []
    for lam in lams:
        acts = [policy_harp(p, C, lam) for p in probs]
        answered = np.array([a["action"] != "ask" for a in acts])
        harms = np.array([realised_harm(a, t, C) for a, t in zip(acts, y)])
        rows.append({
            "lam": float(lam),
            "coverage": float(answered.mean()),
            "harm_answered": float(harms[answered].mean()) if answered.any() else float("nan"),
            "harm_overall": float(harms.mean()),
        })
    return rows