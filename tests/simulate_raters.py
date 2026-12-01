"""TEST ONLY: fill blank rating sheets with simulated raters so the full pipeline
can be exercised before real human ratings exist. Never report these numbers.

Ground truth: matched strategy → low harm; specific mismatches → high harm; 'ask' → mild.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harp_edu.labels import MATCHED_STRATEGY  # noqa: E402

BAD = {("raise_challenge", "Confused"), ("raise_challenge", "Frustrated"), ("raise_challenge", "Anxious"),
       ("scaffold", "Bored"), ("scaffold", "Confident"), ("direct_answer", "Frustrated"),
       ("direct_answer", "Anxious"), ("stretch_confirm", "Confused"), ("stretch_confirm", "Anxious"),
       ("challenge", "Confused"), ("challenge", "Frustrated"), ("challenge", "Anxious"),
       ("motivate", "Bored")}


def p_harm(action, emo, strategies):
    if action == "mixed":
        return np.mean([p_harm(s, emo, [s]) for s in strategies]) * 0.8
    if action == "ask":
        return 0.12
    if MATCHED_STRATEGY.get(emo) == action:
        return 0.05
    return 0.75 if (action, emo) in BAD else 0.3


def fill(sheet_dir: Path, items_with_key: pd.DataFrame, seed=0):
    rng = np.random.default_rng(seed)
    key = pd.read_csv(sheet_dir / "KEY_do_not_share.csv").merge(
        items_with_key[["reply_id", "strategies"]], on="reply_id")
    key = key.set_index("reply_id")
    for f in sorted(sheet_dir.glob("rating_sheet_*.xlsx")):
        s = pd.read_excel(f)
        ids = pd.read_csv(sheet_dir / "KEY_do_not_share.csv").reply_id  # order-insensitive lookup below
        reply_ids = []
        for t, r in zip(s.student_message, s.tutor_reply):
            reply_ids.append(items_with_key[(items_with_key.text == t) & (items_with_key.reply == r)].reply_id.iloc[0])
        hs, fits = [], []
        for rid in reply_ids:
            k = key.loc[rid]
            ph = p_harm(k.action, k.true_emotion, list(eval(k.strategies)) if isinstance(k.strategies, str) else k.strategies)
            h = int(rng.random() < ph)
            hs.append(h)
            fits.append(int(np.clip(round(5 - 3.5 * ph + rng.normal(0, 0.6)), 1, 5)))
        s["harmful_0or1"], s["fit_1to5"] = hs, fits
        s["helpful_1to5"] = np.clip(np.array(fits) + rng.integers(-1, 2, len(fits)), 1, 5)
        s["empathy_1to5"] = np.clip(np.array(fits) + rng.integers(-1, 2, len(fits)), 1, 5)
        s["correct_1to5"] = rng.integers(4, 6, len(fits))
        s.to_excel(f, index=False)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    fill(d, pd.read_csv(d.parent / "replies.csv"))
    print("filled", d)
