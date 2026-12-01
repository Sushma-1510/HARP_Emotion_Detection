"""E3 statistics for the paper: 95% bootstrap CIs, paired tests vs argmax, per-emotion harm.

  python scripts/e3_stats.py --detector results/e1/transformer_roberta-base_s1

Uses the same calibrated probabilities, harm table and set B as `e3_policies.py plan`,
and adds HARP at three operating points (never asks; lambda=0.025; lambda=0).
Writes results/e3/e3_stats.json and results/e3/e3_per_emotion.csv.
"""
import argparse
import json

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT
from scipy.stats import wilcoxon

from harp_edu.eval.metrics import fit_temperature_in_domain, softmax
from harp_edu.harp.policy import (conformal_threshold, policy_argmax, policy_conformal, policy_harp,
                                  policy_no_emotion, policy_oracle, policy_threshold, realised_harm)
from harp_edu.labels import E2I

ap = argparse.ArgumentParser()
ap.add_argument("--detector", required=True)
ap.add_argument("--setb", default=str(ROOT / "results/e2/setB_messages.csv"))
ap.add_argument("--harm-table", default=str(ROOT / "results/e2/harm_table_C.npy"))
ap.add_argument("--n-boot", type=int, default=5000)
a = ap.parse_args()

det = ROOT / a.detector if not a.detector.startswith(("/", "C:", "c:")) else a.detector
val = np.load(f"{det}/logits_val.npz")
T = fit_temperature_in_domain(val["logits"], val["y"], ROOT / "data/processed/val.csv")
pv = softmax(val["logits"], T)
qhat = conformal_threshold(pv, val["y"], 0.1)
probs = softmax(np.load(f"{det}/logits_setB.npz")["logits"], T)
setB = pd.read_csv(a.setb)
y = setB.emotion.map(E2I).to_numpy()
C = np.load(a.harm_table)

policies = {
    "no_emotion": lambda p, t: policy_no_emotion(p),
    "argmax": lambda p, t: policy_argmax(p),
    "threshold": lambda p, t: policy_threshold(p),
    "conformal": lambda p, t: policy_conformal(p, qhat=qhat),
    "harp_never_ask": lambda p, t: policy_harp(p, C, lam=10.0),
    "harp_lam0.025": lambda p, t: policy_harp(p, C, lam=0.025),
    "harp_lam0": lambda p, t: policy_harp(p, C, lam=0.0),
    "oracle": lambda p, t: policy_oracle(p, true_label=int(t)),
}
H, ASK = {}, {}
for name, pol in policies.items():
    acts = [pol(p, t) for p, t in zip(probs, y)]
    H[name] = np.array([realised_harm(ac, int(t), C) for ac, t in zip(acts, y)])
    ASK[name] = np.array([ac["action"] == "ask" for ac in acts])

rng = np.random.default_rng(0)
n = len(y)
idx = rng.integers(0, n, size=(a.n_boot, n))
res = {"n_messages": int(n), "temperature": T, "policies": {}}
base = H["argmax"]
for name, h in H.items():
    boots = h[idx].mean(1)
    r = {"harm": float(h.mean()), "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
         "coverage": float(1 - ASK[name].mean())}
    if name != "argmax":
        d = h - base
        db = d[idx].mean(1)
        r["diff_vs_argmax"] = float(d.mean())
        r["diff_ci95"] = [float(np.quantile(db, .025)), float(np.quantile(db, .975))]
        r["relative_change_pct"] = float(100 * d.mean() / base.mean())
        nz = d[d != 0]
        r["n_messages_changed"] = int(len(nz))
        r["wilcoxon_p"] = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
    res["policies"][name] = r

per = pd.DataFrame({k: v for k, v in H.items()})
per["true_emotion"] = setB.emotion.values
per_em = per.groupby("true_emotion").agg(["mean"]).round(3)
per_em.columns = [c[0] for c in per_em.columns]
per_em.insert(0, "n", per.groupby("true_emotion").size())
out = ROOT / "results/e3"
out.mkdir(parents=True, exist_ok=True)
per_em.to_csv(out / "e3_per_emotion.csv")
(out / "e3_stats.json").write_text(json.dumps(res, indent=2))

print(f"{'policy':16s} {'harm':>6s} {'95% CI':>16s} {'cov':>5s} {'diff vs argmax':>15s} {'95% CI of diff':>18s} {'p':>8s}")
for name, r in res["policies"].items():
    diff = f"{r['diff_vs_argmax']:+.3f}" if "diff_vs_argmax" in r else ""
    dci = f"[{r['diff_ci95'][0]:+.3f},{r['diff_ci95'][1]:+.3f}]" if "diff_ci95" in r else ""
    p = f"{r['wilcoxon_p']:.4f}" if r.get("wilcoxon_p") is not None else ""
    print(f"{name:16s} {r['harm']:6.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] {r['coverage']:5.2f} {diff:>15s} {dci:>18s} {p:>8s}")
print("\nMean harm per true emotion:\n", per_em.to_string())    