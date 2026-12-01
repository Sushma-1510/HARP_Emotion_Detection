"""Human validation of the AI-written sentences (required before using them in the paper).

  python scripts/synthetic_validation.py make --n 210 --annotators a1 a2 a3
     → results/synthetic_validation/sheet_a*.xlsx (shuffled, NO intended labels shown)
  python scripts/synthetic_validation.py score
     → agreement of each annotator with the intended label, Fleiss' kappa between annotators,
       and a list of sentences humans disagree with (drop or relabel them).
"""
import argparse
import json

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT
from harp_edu.eval.metrics import fleiss_kappa
from harp_edu.labels import E2I, EMOTIONS
from sklearn.metrics import cohen_kappa_score

OUT = ROOT / "results/synthetic_validation"
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["make", "score"])
ap.add_argument("--n", type=int, default=210)
ap.add_argument("--annotators", nargs="+", default=["a1", "a2", "a3"])
a = ap.parse_args()

if a.stage == "make":
    OUT.mkdir(parents=True, exist_ok=True)
    P = ROOT / "data/processed"
    syn = pd.concat([pd.read_csv(P / f"{s}.csv") for s in ["train", "val", "test_syn"]])
    syn = syn[syn.source == "synthetic_llm"]
    per = a.n // len(EMOTIONS)
    sample = pd.concat([g.sample(min(per, len(g)), random_state=0) for _, g in syn.groupby("emotion")])
    sample = sample.sample(frac=1, random_state=1).reset_index(drop=True)
    sample.insert(0, "item", range(1, len(sample) + 1))
    sample[["item", "text", "emotion"]].to_csv(OUT / "KEY_intended_labels.csv", index=False)
    for ann in a.annotators:
        sh = sample[["item", "text"]].copy()
        sh["label"] = ""
        sh["unsure_0or1"] = ""
        sh["comment"] = ""
        sh.to_excel(OUT / f"sheet_{ann}.xlsx", index=False)
    print(f"{len(sample)} items → {OUT}. Allowed labels: {', '.join(EMOTIONS)}")
else:
    key = pd.read_csv(OUT / "KEY_intended_labels.csv")
    labs = {}
    for f in sorted(OUT.glob("sheet_*.xlsx")):
        s = pd.read_excel(f)
        labs[f.stem.replace("sheet_", "")] = s.set_index("item").label.str.strip().str.capitalize()
    df = key.set_index("item").join(pd.DataFrame(labs))
    anns = list(labs)
    res = {"n": len(df), "agreement_with_intended": {}, "kappa_with_intended": {}}
    for ann in anns:
        ok = df[ann].isin(E2I)
        res["agreement_with_intended"][ann] = float((df[ann][ok] == df.emotion[ok]).mean())
        res["kappa_with_intended"][ann] = float(cohen_kappa_score(df.emotion[ok], df[ann][ok]))
    counts = np.zeros((len(df), len(EMOTIONS)))
    for ann in anns:
        for i, v in enumerate(df[ann]):
            if v in E2I:
                counts[i, E2I[v]] += 1
    full = counts.sum(1) == len(anns)
    res["fleiss_kappa_between_annotators"] = fleiss_kappa(counts[full])
    maj = [EMOTIONS[i] for i in counts.argmax(1)]
    df["majority"] = maj
    res["majority_agrees_with_intended"] = float((df.majority == df.emotion).mean())
    df[df.majority != df.emotion].to_csv(OUT / "disagreements.csv")
    print(json.dumps(res, indent=2))
    (OUT / "validation_results.json").write_text(json.dumps(res, indent=2))
