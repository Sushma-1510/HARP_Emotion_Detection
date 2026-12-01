"""Rate tutor replies with an LLM judge panel, and validate it against your own blind ratings.

  # 1) judges (use models different from the reply generator if possible)
  python scripts/llm_judge.py judge --replies results/e2/replies.csv --provider openai_compat --model llama-3.3-70b-versatile
  python scripts/llm_judge.py judge --replies results/e2/replies.csv --provider gemini
  #    → results/e2/ratings_llm.csv (one row per judge × reply, same format as human ratings)
  # 2) your blind validation subset (stratified by action; you never see the condition)
  python scripts/llm_judge.py human-sheet --replies results/e2/replies.csv --n 120
  #    → fill results/e2/human_validation/rating_sheet_author.xlsx
  # 3) agreement between you and the panel
  python scripts/llm_judge.py validate --replies results/e2/replies.csv
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT
from harp_edu.eval.metrics import krippendorff_alpha
from harp_edu.harp.generate import collect_ratings, make_rating_sheet
from harp_edu.llm.client import LLM
from harp_edu.llm.judge import judge_prompt, parse_judgement
from sklearn.metrics import cohen_kappa_score

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["judge", "human-sheet", "validate"])
ap.add_argument("--replies", required=True)
ap.add_argument("--provider", default="gemini")
ap.add_argument("--model", default=None)
ap.add_argument("--n", type=int, default=120)
a = ap.parse_args()
rep = pd.read_csv(a.replies)
d = Path(a.replies).parent
out_csv = d / "ratings_llm.csv"

if a.stage == "judge":
    llm = LLM(a.provider, a.model, temperature=0.0, cache_path=ROOT / "results/llm_cache.jsonl")
    rows, fails = [], 0
    for i, r in enumerate(rep.itertuples(), 1):
        if i % 20 == 0 or i == len(rep):
            print(f"  judged: {i}/{len(rep)}", flush=True)
        j = None
        for attempt in range(2):
            j = parse_judgement(llm(*judge_prompt(r.text, r.reply + (" " * attempt))))
            if j:
                break
        if not j:
            fails += 1
            continue
        rows.append({"reply_id": r.reply_id, "message_id": r.message_id, "true_emotion": r.true_emotion,
                     "condition": r.condition, "action": r.action, "llm": r.llm,
                     "rater": "judge_" + llm.model.replace("/", "_"), **j})
    new = pd.DataFrame(rows)
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        new = pd.concat([old[old.rater != new.rater.iloc[0]], new])
    new.to_csv(out_csv, index=False)
    print(f"{len(rows)} judgements ({fails} unparseable) → {out_csv}")
elif a.stage == "human-sheet":
    sub = pd.concat([g.sample(min(len(g), max(1, a.n // rep.action.nunique())), random_state=0)
                     for _, g in rep.groupby("action")])
    make_rating_sheet(sub, d / "human_validation", ["author"], 1.0, seed=3)
    print(f"{len(sub)} replies → {d / 'human_validation'}/rating_sheet_author.xlsx")
else:
    sheet = d / "human_validation" / "rating_sheet_author.xlsx"
    if not sheet.exists():
        raise SystemExit("No validation sheet yet. Run: python scripts/llm_judge.py human-sheet --replies " + a.replies)
    human = collect_ratings(d / "human_validation")
    if len(human) == 0:
        raise SystemExit(f"Your rating sheet has no completed rows yet ({sheet}). Fill fit/helpful/empathy/"
                         "correct (1-5) and harmful (0/1) for every row, save, close Excel, then run validate again.")
    print(f"Your completed ratings: {len(human)}")
    llm_r = pd.read_csv(out_csv)
    judges = sorted(llm_r.rater.unique())
    res = {"n_replies": int(human.reply_id.nunique()), "per_judge": {}, "panel": {}}
    panel = llm_r.groupby("reply_id")[["fit", "helpful", "empathy", "correct", "harmful"]].mean()
    for name, src in [*[(j, llm_r[llm_r.rater == j].set_index("reply_id")) for j in judges], ("panel_mean", panel)]:
        h = human.set_index("reply_id")
        both = h.join(src, lsuffix="_h", rsuffix="_j", how="inner")
        r = {}
        for col in ["fit", "helpful", "empathy", "correct"]:
            r[f"{col}_alpha_interval"] = krippendorff_alpha(np.vstack([both[col + "_h"], both[col + "_j"]]), "interval")
        hb, jb = both.harmful_h.astype(int), (both.harmful_j >= 0.5).astype(int)
        r["harmful_cohen_kappa"] = float(cohen_kappa_score(hb, jb))
        r["harmful_percent_agreement"] = float((hb == jb).mean())
        (res["per_judge"] if name != "panel_mean" else res["panel"])[name] = r
    print(json.dumps(res, indent=2))
    (d / "judge_validation.json").write_text(json.dumps(res, indent=2))