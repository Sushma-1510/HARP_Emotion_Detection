"""E1 (part 3): LLM as emotion classifier, zero-shot and few-shot (5 per class from train).

  export GEMINI_API_KEY=...
  python scripts/run_llm_classifier.py --provider gemini --split test_seed --shots 0
  python scripts/run_llm_classifier.py --provider gemini --split test_seed --shots 5
Saves label + verbalised confidence per message (also used by the self-report policy).
"""
import argparse
import json

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT
from harp_edu.eval.metrics import expected_calibration_error
from harp_edu.labels import EMOTIONS
from harp_edu.llm.client import LLM
from harp_edu.llm.prompts import classify_prompt, parse_classification
from sklearn.metrics import classification_report, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--provider", default="gemini")
ap.add_argument("--model", default=None)
ap.add_argument("--split", default="test_seed")
ap.add_argument("--shots", type=int, default=0)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()

P = ROOT / "data/processed"
df = pd.read_csv(P / f"{a.split}.csv")
if a.limit:
    df = df.head(a.limit)
shots = None
if a.shots:
    tr = pd.read_csv(P / "train.csv")
    tr = tr[tr.source != "goemotions"] if (tr.source != "goemotions").sum() >= a.shots * 5 else tr
    shots = [(r.text, r.emotion) for e in EMOTIONS
             for r in tr[tr.emotion == e].sample(min(a.shots, (tr.emotion == e).sum()), random_state=0).itertuples()]
llm = LLM(a.provider, a.model, temperature=0.0, cache_path=ROOT / "results/llm_cache.jsonl")
labels, confs = [], []
for t in df.text:
    lab, conf = parse_classification(llm(*classify_prompt(t, shots)))
    labels.append(lab)
    confs.append(conf)
df["llm_label"], df["llm_conf"] = labels, confs
out = ROOT / f"results/e1/llm_{a.provider}_{a.shots}shot_{a.split}.csv"
df.to_csv(out, index=False)
ok = df.llm_label.notna()
y, yp = df.label[ok].astype(int), df.llm_label[ok].astype(int)
print(classification_report(y, yp, labels=sorted(set(y) | set(yp)),
                            target_names=[EMOTIONS[i] for i in sorted(set(y) | set(yp))], zero_division=0))
# verbalised-confidence ECE: treat conf as probability of the chosen label
c = df.llm_conf[ok].fillna(0.5).clip(0, 1).to_numpy()
probs = np.full((ok.sum(), 7), 0.0)
probs[np.arange(ok.sum()), yp] = c
for i in range(ok.sum()):
    probs[i, [j for j in range(7) if j != yp.iloc[i]]] = (1 - c[i]) / 6
summary = {"macro_f1": f1_score(y, yp, average="macro"), "parse_fail": int((~ok).sum()),
           "ece_verbalised": expected_calibration_error(y.to_numpy(), probs), "n": int(len(df))}
print(json.dumps(summary, indent=2))
(out.with_suffix(".json")).write_text(json.dumps(summary, indent=2))
