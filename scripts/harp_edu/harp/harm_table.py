"""Estimate the emotion-mismatch harm table C[a, e] from human ratings.

Expected ratings CSV (one row per rater × reply), produced by filling in the
rating sheet from `scripts/make_rating_sheet.py` and joining with its key:

    reply_id, message_id, true_emotion, action, llm, rater,
    fit, helpful, empathy, correct, harmful

* fit / helpful / empathy / correct : 1–5 Likert
* harmful                           : 0/1 (strategy works against the student's real state)

Harm of one reply = mean over raters of `harmful` (primary) — or a composite
(see `harm_score`). C[a, e] = mean harm over messages whose TRUE emotion is e
and whose reply used action a. CIs come from bootstrapping over messages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from harp_edu.eval.metrics import krippendorff_alpha
from harp_edu.labels import E2I, EMOTIONS, HARP_ACTIONS


def harm_score(df: pd.DataFrame, kind: str = "harmful") -> pd.Series:
    if kind == "harmful":
        return df["harmful"].astype(float)
    if kind == "composite":  # 0 = ideal, 1 = worst
        return 1 - (df[["fit", "helpful", "empathy"]].astype(float).mean(1) - 1) / 4
    if kind == "fit_helpful":  # the two rubric items the judge reproduces best (validated vs author)
        return 1 - (df[["fit", "helpful"]].astype(float).mean(1) - 1) / 4
    raise ValueError(kind)


def reply_level(ratings: pd.DataFrame, kind: str = "harmful") -> pd.DataFrame:
    r = ratings.copy()
    r["harm"] = harm_score(r, kind)
    return (r.groupby(["reply_id", "message_id", "true_emotion", "action", "llm"], as_index=False)
             .agg(harm=("harm", "mean"), fit=("fit", "mean"), helpful=("helpful", "mean"),
                  empathy=("empathy", "mean"), correct=("correct", "mean")))


def estimate(ratings: pd.DataFrame, kind: str = "harmful", llm: str | None = None,
             n_boot: int = 2000, seed: int = 0, prior: float = 1.0, prior_mean: float = 0.5):
    """Returns (C, C_low, C_high, counts) as arrays of shape (len(HARP_ACTIONS), len(EMOTIONS)).

    A weak Beta-style prior (`prior` pseudo-observations at `prior_mean`) keeps
    empty or tiny cells from being exactly 0 or 1."""
    rl = reply_level(ratings, kind)
    if llm:
        rl = rl[rl.llm == llm]
    A, E = len(HARP_ACTIONS), len(EMOTIONS)

    def table(df):
        C = np.full((A, E), prior_mean)
        n = np.zeros((A, E))
        for (a, e), g in df.groupby(["action", "true_emotion"]):
            if a in HARP_ACTIONS and e in E2I:
                i, j = HARP_ACTIONS.index(a), E2I[e]
                n[i, j] = len(g)
                C[i, j] = (g.harm.sum() + prior * prior_mean) / (len(g) + prior)
        return C, n

    C, counts = table(rl)
    rng = np.random.default_rng(seed)
    msgs = rl.message_id.unique()
    # per-message sufficient statistics → fast bootstrap
    A_, E_ = len(HARP_ACTIONS), len(EMOTIONS)
    S = np.zeros((len(msgs), A_, E_))
    N = np.zeros((len(msgs), A_, E_))
    idx = {m: k for k, m in enumerate(msgs)}
    for r in rl.itertuples():
        if r.action in HARP_ACTIONS and r.true_emotion in E2I:
            S[idx[r.message_id], HARP_ACTIONS.index(r.action), E2I[r.true_emotion]] += r.harm
            N[idx[r.message_id], HARP_ACTIONS.index(r.action), E2I[r.true_emotion]] += 1
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(msgs), len(msgs)), minlength=len(msgs))[:, None, None]
        boots.append(((S * w).sum(0) + prior * prior_mean) / ((N * w).sum(0) + prior))
    boots = np.stack(boots)
    return C, np.quantile(boots, 0.025, 0), np.quantile(boots, 0.975, 0), counts


def rater_agreement(ratings: pd.DataFrame) -> dict:
    """Krippendorff's alpha per rubric item, on replies rated by >= 2 raters."""
    out = {}
    raters = sorted(ratings.rater.unique())
    replies = sorted(ratings.reply_id.unique())
    for col, level in [("harmful", "nominal"), ("fit", "interval"), ("helpful", "interval"),
                       ("empathy", "interval"), ("correct", "interval")]:
        if col not in ratings:
            continue
        piv = ratings.pivot_table(index="rater", columns="reply_id", values=col, aggfunc="first")
        piv = piv.reindex(index=raters, columns=replies)
        out[col] = krippendorff_alpha(piv.to_numpy(dtype=float), level)
    return out


def perturb(C: np.ndarray, scale: float = 0.2, seed: int = 0) -> np.ndarray:
    """Multiplicative ±scale noise for the sensitivity analysis."""
    rng = np.random.default_rng(seed)
    return np.clip(C * (1 + rng.uniform(-scale, scale, C.shape)), 0, 1)


def to_frame(C, low=None, high=None, counts=None) -> pd.DataFrame:
    rows = []
    for i, a in enumerate(HARP_ACTIONS):
        for j, e in enumerate(EMOTIONS):
            rows.append({"action": a, "true_emotion": e, "harm": C[i, j],
                         "ci_low": None if low is None else low[i, j],
                         "ci_high": None if high is None else high[i, j],
                         "n": None if counts is None else int(counts[i, j])})
    return pd.DataFrame(rows)