"""Live HARP demo: take one real CS1QA question from set B and show, step by step,
what the detector thinks, the expected harm of every action, and what each policy chooses.

  python scripts/demo_harp.py                  # a question where HARP and argmax disagree
  python scripts/demo_harp.py --row 12         # a specific row of set B (0-149)
  python scripts/demo_harp.py --any            # a random question

Uses only saved files (no internet, no API key, no GPU):
  results/e1/transformer_roberta-base_s1/logits_val.npz and logits_setB.npz
  results/e2/harm_table_C.npy, results/e2/setB_messages.csv, data/processed/val.csv
"""
import argparse

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT

from harp_edu.eval.metrics import fit_temperature_in_domain, softmax
from harp_edu.harp.policy import expected_harm, policy_argmax, policy_harp
from harp_edu.labels import E2I, EMOTIONS, HARP_ACTIONS

ap = argparse.ArgumentParser()
ap.add_argument("--detector", default="results/e1/transformer_roberta-base_s1")
ap.add_argument("--row", type=int, default=None)
ap.add_argument("--any", action="store_true")
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--list", action="store_true", help="list the questions where HARP gives lower harm than argmax")
a = ap.parse_args()

det = ROOT / a.detector
val = np.load(det / "logits_val.npz")
T = fit_temperature_in_domain(val["logits"], val["y"], ROOT / "data/processed/val.csv")
probs = softmax(np.load(det / "logits_setB.npz")["logits"], T)
setB = pd.read_csv(ROOT / "results/e2/setB_messages.csv")
C = np.load(ROOT / "results/e2/harm_table_C.npy")
text_col = next((c for c in ("text", "message", "question") if c in setB.columns), setB.columns[0])

if a.list:
    ys = setB.emotion.map(E2I).to_numpy()
    found = []
    for r, (q, ty) in enumerate(zip(probs, ys)):
        a1, a2 = policy_argmax(q)["action"], policy_harp(q, C, lam=10.0)["action"]
        h1, h2 = C[HARP_ACTIONS.index(a1), ty], C[HARP_ACTIONS.index(a2), ty]
        if h2 < h1:
            found.append((h1 - h2, r, setB.emotion.iloc[r], a1, h1, a2, h2))
    print(f"{'row':>4}  {'true emotion':<12} {'argmax choice':<22} {'harm':>5}   {'HARP choice':<22} {'harm':>5}")
    for _, r, e, a1, h1, a2, h2 in sorted(found, reverse=True):
        print(f"{r:>4}  {e:<12} {a1:<22} {h1:5.2f}   {a2:<22} {h2:5.2f}")
    print(f"\n{len(found)} questions where HARP gives lower harm (biggest difference first).")
    raise SystemExit

# choose which question to show
if a.row is not None:
    i = a.row
else:
    rng = np.random.default_rng(a.seed)
    rows = list(range(len(setB)))
    if not a.any:
        rows = [r for r in rows if policy_argmax(probs[r])["action"] != policy_harp(probs[r], C, lam=10.0)["action"]] or rows
    i = int(rng.choice(rows))

p = probs[i]
true = setB.emotion.iloc[i]
line = "-" * 70

print(line)
print(f"STUDENT QUESTION (set B row {i}):")
print(f"  {setB[text_col].iloc[i]}")
print(f"  True emotion (human label): {true}")
print(line)

print("STEP 1  Detector (RoBERTa) probabilities:")
for k in np.argsort(-p):
    print(f"  {EMOTIONS[k]:<11} {p[k]:5.2f}  {'#' * int(round(p[k] * 40))}")
print(line)

print("STEP 2  Expected harm of every action  EH(a) = sum_e p(e) * C[a, e]:")
eh = expected_harm(p, C)
for k in np.argsort(eh):
    print(f"  {HARP_ACTIONS[k]:<22} {eh[k]:.3f}")
print(line)

arg = policy_argmax(p)["action"]
never = policy_harp(p, C, lam=10.0)["action"]
lam0 = policy_harp(p, C, lam=0.0)["action"]
t = E2I[true]
print("STEP 3  What each policy chooses  (harm if the true emotion is " + true + "):")
for name, act in [("Argmax (top emotion)", arg), ("HARP, never asks", never), ("HARP, lambda = 0", lam0)]:
    h = C[HARP_ACTIONS.index(act), t]
    print(f"  {name:<22} -> {act:<22} harm {h:.2f}")
print(line)

# the overall picture across all of set B (HARP is better on average, not on every question)
ys = setB.emotion.map(E2I).to_numpy()
better = worse = differ = 0
for q, ty in zip(probs, ys):
    a1, a2 = policy_argmax(q)["action"], policy_harp(q, C, lam=10.0)["action"]
    if a1 != a2:
        differ += 1
        d = C[HARP_ACTIONS.index(a2), ty] - C[HARP_ACTIONS.index(a1), ty]
        better += d < 0
        worse += d > 0
print(f"ACROSS ALL {len(setB)} QUESTIONS: HARP (never asks) and argmax choose differently on {differ}.")
print(f"  HARP gives lower harm on {better}, higher on {worse}, equal on {differ - better - worse}.")
print(line)