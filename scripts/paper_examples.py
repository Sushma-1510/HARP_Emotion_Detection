"""Print a qualitative example for the paper: one set-A message whose true emotion is
Confused, with the replies (and judged harm) for the matched strategy and the worst mismatch.

  python scripts/paper_examples.py              # Confused, scaffold vs raise_challenge
  python scripts/paper_examples.py --emotion Frustrated --good acknowledge_breakdown --bad raise_challenge
"""
import argparse

import _path  # noqa: F401
import pandas as pd
from _path import ROOT

from harp_edu.harp.harm_table import reply_level

ap = argparse.ArgumentParser()
ap.add_argument("--emotion", default="Confused")
ap.add_argument("--good", default="scaffold")
ap.add_argument("--bad", default="raise_challenge")
ap.add_argument("--kind", default="fit_helpful")
a = ap.parse_args()

rep = pd.read_csv(ROOT / "results/e2/replies.csv")
rl = reply_level(pd.read_csv(ROOT / "results/e2/ratings_llm.csv"), a.kind)[["reply_id", "harm", "fit", "helpful"]]
df = rep.merge(rl, on="reply_id")
cand = df[df.true_emotion == a.emotion]
pairs = []
for mid, g in cand.groupby("message_id"):
    good, bad = g[g.action == a.good], g[g.action == a.bad]
    if len(good) and len(bad):
        pairs.append((bad.harm.iloc[0] - good.harm.iloc[0], mid, good.iloc[0], bad.iloc[0]))
if not pairs:
    raise SystemExit("No message with both strategies rated.")
pairs.sort(key=lambda x: -x[0])
_, mid, good, bad = pairs[0]
print(f"STUDENT ({a.emotion}): {good.text}\n")
for label, r in [(a.good, good), (a.bad, bad)]:
    print(f"--- {label}  (fit {r.fit:.0f}/5, helpful {r.helpful:.0f}/5, harm {r.harm:.2f})")
    print(r.reply, "\n")