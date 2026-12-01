"""E2 step 1: message set A × every HARP action → replies → blinded rating sheets.

  python scripts/e2_build_harm_items.py --source data/processed/test_real.csv --per-class 15 \
      --providers gemini openai_compat --raters r1 r2 r3
  (--dry-run writes the item list only, no LLM calls)

Set A and set B are disjoint and fixed by --seed; the split is saved so E3 uses set B.
"""
import argparse
import json

import _path  # noqa: F401
import pandas as pd
from _path import ROOT
from harp_edu.harp.generate import generate_replies, make_rating_sheet
from harp_edu.labels import HARP_ACTIONS
from harp_edu.llm.client import LLM
from harp_edu.safety import is_crisis

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--per-class", type=int, default=15)
ap.add_argument("--max-b", type=int, default=150, help="cap set B size (API budget)")
ap.add_argument("--setb-source", default=None, help="take set B from this CSV instead (e.g. real CS1QA)")
ap.add_argument("--providers", nargs="+", default=["gemini"])
ap.add_argument("--raters", nargs="+", default=["r1", "r2", "r3"])
ap.add_argument("--overlap", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

src = pd.read_csv(a.source)
src = src[~src.text.map(is_crisis)]
setA = pd.concat([g.sample(min(a.per_class, len(g)), random_state=a.seed)
                  for _, g in src.groupby("emotion")])
setB = src.drop(setA.index) if not a.setb_source else pd.read_csv(a.setb_source)
setB = setB[~setB.text.map(is_crisis)]
if len(setB) > a.max_b:
    setB = setB.sample(a.max_b, random_state=a.seed)
out = ROOT / "results/e2"
out.mkdir(parents=True, exist_ok=True)
setA.assign(message_id=[f"A{i:04d}" for i in range(len(setA))]).to_csv(out / "setA_messages.csv", index=False)
setB.drop(columns=["message_id"], errors="ignore").assign(message_id=[f"B{i:04d}" for i in range(len(setB))]).to_csv(out / "setB_messages.csv", index=False)
setA = pd.read_csv(out / "setA_messages.csv")

items = pd.DataFrame([{"message_id": r.message_id, "text": r.text, "true_emotion": r.emotion,
                       "condition": f"forced_{act}", "action": act, "strategies": [act]}
                      for r in setA.itertuples() for act in HARP_ACTIONS])
print(f"set A: {len(setA)} messages × {len(HARP_ACTIONS)} actions = {len(items)} items per LLM; "
      f"set B: {len(setB)} messages")
items.to_json(out / "items.jsonl", orient="records", lines=True)
if a.dry_run:
    raise SystemExit
replies = pd.concat([generate_replies(items, LLM(p, cache_path=ROOT / "results/llm_cache.jsonl"))
                     for p in a.providers], ignore_index=True)
replies["reply_id"] = [f"R{i:05d}" for i in range(len(replies))]
replies.to_csv(out / "replies.csv", index=False)
make_rating_sheet(replies, out / "rating_sheets", a.raters, a.overlap, a.seed)
print(json.dumps({"replies": len(replies), "sheets": str(out / "rating_sheets")}, indent=2))
