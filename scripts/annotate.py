"""Emotion annotation with ONE human (the author) + LLM annotators.

  # 1) LLM annotators (use 2+ different models)
  python scripts/annotate.py llm --csv data/raw/cs1qa/cs1qa_sample.csv --provider gemini
  python scripts/annotate.py llm --csv data/raw/cs1qa/cs1qa_sample.csv --provider openai_compat
  # 2) your own blind sheet (no model labels shown)
  python scripts/annotate.py sheet --csv data/raw/cs1qa/cs1qa_sample.csv
  #    → fill the 'label' column in results/annotation/<name>_sheet.xlsx
  # 3) merge: adds ann_human + ann_<llm> columns, agreement stats, final majority label
  python scripts/annotate.py merge --csv data/raw/cs1qa/cs1qa_sample.csv --out data/raw/cs1qa/cs1qa_annotated.csv

Final label rule: majority over {human, LLM_1, LLM_2}; ties are resolved by the HUMAN label.
Report Cohen's κ (human vs each LLM) and Fleiss' κ (all).
"""
import argparse
import json

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT
from harp_edu.eval.metrics import fleiss_kappa
from harp_edu.labels import E2I, EMOTIONS
from harp_edu.llm.client import LLM
from harp_edu.llm.prompts import classify_prompt, parse_classification
from sklearn.metrics import cohen_kappa_score

OUT = ROOT / "results/annotation"
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["llm", "sheet", "merge"])
ap.add_argument("--csv", required=True)
ap.add_argument("--provider", default="gemini")
ap.add_argument("--model", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(a.csv)
name = __import__("pathlib").Path(a.csv).stem

if a.stage == "llm":
    llm = LLM(a.provider, a.model, temperature=0.0, cache_path=ROOT / "results/llm_cache.jsonl")
    labs = []
    for t in df.text:
        lab, _ = parse_classification(llm(*classify_prompt(t)))
        labs.append(EMOTIONS[lab] if lab is not None else None)
    col = "ann_llm_" + llm.model.replace("/", "_").replace(":", "_")
    pd.DataFrame({"message_id": df.message_id, col: labs}).to_csv(OUT / f"{name}__{col}.csv", index=False)
    print(col, pd.Series(labs).value_counts(dropna=False).to_dict())
elif a.stage == "sheet":
    sh = df[["message_id", "text"]].sample(frac=1, random_state=7).reset_index(drop=True)
    sh["label"] = ""
    sh["unsure_0or1"] = ""
    sh["comment"] = ""
    sh.to_excel(OUT / f"{name}_sheet.xlsx", index=False)
    print(f"Fill 'label' with one of: {', '.join(EMOTIONS)}  → {OUT / (name + '_sheet.xlsx')}")
else:
    m = df.copy()
    human = pd.read_excel(OUT / f"{name}_sheet.xlsx")[["message_id", "label"]].rename(columns={"label": "ann_human"})
    human["ann_human"] = human.ann_human.astype(str).str.strip().str.capitalize()
    m = m.merge(human, on="message_id", how="left")
    for f in sorted(OUT.glob(f"{name}__ann_llm_*.csv")):
        m = m.merge(pd.read_csv(f), on="message_id", how="left")
    ann = [c for c in m.columns if c.startswith("ann_")]
    stats = {"n": len(m), "annotators": ann, "cohen_kappa_vs_human": {}}
    stats["valid_labels_per_annotator"] = {c: int(m[c].isin(E2I).sum()) for c in ann}
    print("Valid labels per annotator:", stats["valid_labels_per_annotator"])
    if stats["valid_labels_per_annotator"].get("ann_human", 0) == 0:
        raise SystemExit("Your 'label' column has no valid labels yet. Fill it with: "
                         + ", ".join(EMOTIONS) + " — then save, close Excel, and run merge again.")
    for c in ann:
        if c != "ann_human":
            ok = m.ann_human.isin(E2I) & m[c].isin(E2I)
            if ok.sum() == 0:
                print(f"Skipping {c}: no overlap with your labels (has the annotator run?)")
                continue
            stats["cohen_kappa_vs_human"][c] = float(cohen_kappa_score(m.ann_human[ok], m[c][ok]))
    counts = np.zeros((len(m), len(EMOTIONS)))
    for c in ann:
        for i, v in enumerate(m[c]):
            if v in E2I:
                counts[i, E2I[v]] += 1
    full = counts.sum(1) == len(ann)
    stats["fleiss_kappa_all"] = fleiss_kappa(counts[full])
    final = []
    for i in range(len(m)):
        top = counts[i].max()
        winners = [EMOTIONS[j] for j in range(len(EMOTIONS)) if counts[i, j] == top]
        h = m.ann_human.iloc[i]
        final.append(winners[0] if len(winners) == 1 else (h if h in winners or h in E2I else winners[0]))
    m["emotion"] = final
    stats["label_distribution"] = m.emotion.value_counts().to_dict()
    print(json.dumps(stats, indent=2))
    (OUT / f"{name}_agreement.json").write_text(json.dumps(stats, indent=2))
    m.to_csv(a.out or a.csv.replace(".csv", "_annotated.csv"), index=False)