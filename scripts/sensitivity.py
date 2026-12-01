"""Robustness of HARP to errors in the harm table (reviewers will ask for this).

  python scripts/sensitivity.py --detector results/e1/<best_model_dir> [--ratings results/e2/ratings_llm.csv]

1) Perturbation: multiply every cell of C by a random factor in [1-s, 1+s] (s = 0.1, 0.2, 0.3), 200 times.
2) Fewer ratings: rebuild C from a random 25/50/75% of set-A messages, 200 times.
Each time, choose actions on set B with the perturbed table, but score them with the ORIGINAL C,
and record HARP's offline harm minus argmax's. If HARP still beats argmax under noise, the result is robust.
"""
import argparse
import json

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT
from harp_edu.eval.metrics import fit_temperature_in_domain, softmax
from harp_edu.harp.harm_table import estimate, perturb
from harp_edu.harp.policy import policy_argmax, policy_harp, realised_harm
from harp_edu.labels import E2I

ap = argparse.ArgumentParser()
ap.add_argument("--detector", required=True)
ap.add_argument("--setb", default=str(ROOT / "results/e2/setB_messages.csv"))
ap.add_argument("--ratings", default=str(ROOT / "results/e2/ratings_llm.csv"))
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--kind", default="fit_helpful", help="harm definition used to build C (must match fit_harm_table)")
a = ap.parse_args()

det = ROOT / a.detector if not a.detector.startswith("/") else a.detector
val = np.load(f"{det}/logits_val.npz")
T = fit_temperature_in_domain(val["logits"], val["y"], ROOT / "data/processed/val.csv")
probs = softmax(np.load(f"{det}/logits_setB.npz")["logits"], T)
y = pd.read_csv(a.setb).emotion.map(E2I).to_numpy()
C = np.load(ROOT / "results/e2/harm_table_C.npy")


def gap(C_used):
    h = np.mean([realised_harm(policy_harp(p, C_used), t, C) for p, t in zip(probs, y)])
    b = np.mean([realised_harm(policy_argmax(p), t, C) for p, t in zip(probs, y)])
    return h - b


rng = np.random.default_rng(0)
res = {"base_gap_harp_minus_argmax": float(gap(C)), "perturb": {}, "subsample": {}}
for s in [0.1, 0.2, 0.3]:
    g = [gap(perturb(C, s, seed=int(rng.integers(1e9)))) for _ in range(a.reps)]
    res["perturb"][f"+-{int(s * 100)}%"] = {"mean_gap": float(np.mean(g)), "share_harp_better": float(np.mean(np.array(g) < 0))}
ratings = pd.read_csv(a.ratings)
msgs = ratings.message_id.unique()
for frac in [0.25, 0.5, 0.75]:
    g = []
    for _ in range(max(20, a.reps // 10)):
        keep = rng.choice(msgs, max(1, int(frac * len(msgs))), replace=False)
        Cs = estimate(ratings[ratings.message_id.isin(keep)], a.kind, n_boot=1)[0]
        g.append(gap(Cs))
    res["subsample"][f"{int(frac * 100)}%"] = {"mean_gap": float(np.mean(g)), "share_harp_better": float(np.mean(np.array(g) < 0))}
print(json.dumps(res, indent=2))
(ROOT / "results/e3/sensitivity.json").write_text(json.dumps(res, indent=2))