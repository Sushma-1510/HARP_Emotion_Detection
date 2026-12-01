"""E2 step 2: filled rating sheets → harm table C (+95% CI), rater agreement, heatmap.

  python scripts/fit_harm_table.py --sheets results/e2/rating_sheets [--kind harmful|composite] [--llm gemini:...]
"""
import argparse
import json

import _path  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _path import ROOT
from harp_edu.harp.generate import collect_ratings
from harp_edu.harp.harm_table import estimate, rater_agreement, to_frame
from harp_edu.labels import EMOTIONS, HARP_ACTIONS

ap = argparse.ArgumentParser()
ap.add_argument("--sheets", default=str(ROOT / "results/e2/rating_sheets"))
ap.add_argument("--kind", default="harmful")
ap.add_argument("--llm", default=None)
ap.add_argument("--ratings", default=None, help="ratings CSV (e.g. results/e2/ratings_llm.csv) instead of sheets")
a = ap.parse_args()

import pandas as pd  # noqa: E402
ratings = pd.read_csv(a.ratings) if a.ratings else collect_ratings(__import__("pathlib").Path(a.sheets))
C, lo, hi, n = estimate(ratings, a.kind, a.llm)
out = ROOT / "results/e2"
np.save(out / "harm_table_C.npy", C)
to_frame(C, lo, hi, n).to_csv(out / "harm_table.csv", index=False)
agree = rater_agreement(ratings)
(out / "rater_agreement.json").write_text(json.dumps(agree, indent=2))
print("Krippendorff alpha:", json.dumps(agree, indent=2))

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(C, cmap="Reds", vmin=0, vmax=1)
ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=40, ha="right")
ax.set_yticks(range(len(HARP_ACTIONS)), HARP_ACTIONS)
for i in range(C.shape[0]):
    for j in range(C.shape[1]):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_xlabel("True emotion")
ax.set_ylabel("Tutor strategy")
ax.set_title(f"Emotion-mismatch harm table ({a.kind})")
fig.colorbar(im)
fig.tight_layout()
fig.savefig(out / "harm_table.png", dpi=200)
print("saved", out / "harm_table.png")
