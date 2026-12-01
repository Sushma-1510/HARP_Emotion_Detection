"""Classification metrics, calibration and annotator-agreement statistics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from harp_edu.labels import EMOTIONS


# ── classification ─────────────────────────────────────────────────────────
def classification_summary(y_true, probs, labels=None) -> dict:
    labels = labels if labels is not None else list(range(len(EMOTIONS)))
    y_pred = np.asarray(probs).argmax(1)
    # Macro-F1 over the classes that actually occur in the test set. (Including classes
    # that are only *predicted* would add spurious 0.0 F1 rows and make scores jump
    # between seeds depending on whether one stray prediction happens.)
    present = sorted(set(np.asarray(y_true).tolist()))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "per_class_f1": dict(zip([EMOTIONS[i] for i in labels],
                                 f1_score(y_true, y_pred, labels=labels, average=None,
                                          zero_division=0).round(4))),
        "ece": expected_calibration_error(y_true, probs),
        "nll": float(-np.mean(np.log(np.clip(np.asarray(probs)[np.arange(len(y_true)), y_true], 1e-12, 1)))),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "report": classification_report(y_true, y_pred, labels=present,
                                        target_names=[EMOTIONS[i] for i in present],
                                        zero_division=0),
    }


# ── calibration ────────────────────────────────────────────────────────────
def expected_calibration_error(y_true, probs, n_bins: int = 15) -> float:
    probs = np.asarray(probs)
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def softmax(z, T: float = 1.0):
    z = np.asarray(z, dtype=float) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits_val, y_val) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar T minimising val NLL."""
    y_val = np.asarray(y_val)

    def nll(logT):
        p = softmax(logits_val, np.exp(logT))
        return -np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-12, 1)))

    res = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def fit_temperature_in_domain(logits_val, y_val, val_csv, exclude_source="goemotions") -> float:
    """Temperature fitted only on validation rows from academic sources (the general-domain
    GoEmotions rows dominate val and give the wrong temperature for student text)."""
    import pandas as pd
    src = pd.read_csv(val_csv)["source"].to_numpy()
    mask = src != exclude_source
    if mask.sum() < 30:
        return fit_temperature(logits_val, y_val)
    return fit_temperature(np.asarray(logits_val)[mask], np.asarray(y_val)[mask])


def reliability_diagram(y_true, probs, ax, n_bins: int = 10, label: str = ""):
    probs = np.asarray(probs)
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.plot(xs, ys, "o-", label=f"{label} (ECE={expected_calibration_error(y_true, probs):.3f})")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.legend(fontsize=8)


# ── annotator agreement ────────────────────────────────────────────────────
def fleiss_kappa(counts: np.ndarray) -> float:
    """counts: (n_items, n_categories) number of raters choosing each category.
    Assumes the same number of raters per item."""
    if counts.size == 0 or counts.shape[0] == 0:
        return float("nan")
    n = counts.sum(1)[0]
    p_j = counts.sum(0) / counts.sum()
    P_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e))


def krippendorff_alpha(data: np.ndarray, level: str = "nominal") -> float:
    """data: (n_raters, n_units) with np.nan for missing. level: nominal | interval."""
    data = np.asarray(data, dtype=float)
    units = [data[:, u][~np.isnan(data[:, u])] for u in range(data.shape[1])]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    vals = np.concatenate(units)

    def delta(a, b):
        return (a != b).astype(float) if level == "nominal" else (a - b) ** 2

    Do_num, n_total = 0.0, sum(len(u) for u in units)
    for u in units:
        m = len(u)
        d = delta(u[:, None], u[None, :])
        Do_num += d.sum() / (m - 1)
    Do = Do_num / n_total
    De = delta(vals[:, None], vals[None, :]).sum() / (n_total * (n_total - 1))
    return float(1 - Do / De) if De > 0 else float("nan")


def bootstrap_ci(values, stat=np.mean, n: int = 2000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    boots = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n)]
    return float(stat(values)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
