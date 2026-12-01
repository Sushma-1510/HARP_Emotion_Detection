"""E1 (part 1): TF-IDF + LR / SVM baselines, with temperature scaling. Runs on CPU in minutes."""
import argparse
import json

import _path  # noqa: F401
import numpy as np
import pandas as pd
from _path import ROOT
from harp_edu.eval.metrics import classification_summary, fit_temperature, softmax
from harp_edu.models.classical import predict_logits, tfidf_lr, tfidf_svm

P = ROOT / "data/processed"
tr, va = pd.read_csv(P / "train.csv"), pd.read_csv(P / "val.csv")
ap = argparse.ArgumentParser()
ap.add_argument("--extra-eval", nargs="*", default=[], help="name=path.csv")
a = ap.parse_args()
tests = {f.stem: pd.read_csv(f) for f in sorted(P.glob("test_*.csv"))}
from harp_edu.labels import E2I  # noqa: E402
for spec in a.extra_eval:
    name, path = spec.split("=", 1)
    d = pd.read_csv(path)
    d["label"] = d.emotion.map(E2I)
    tests[name] = d
out_dir = ROOT / "results/e1"
out_dir.mkdir(parents=True, exist_ok=True)
summary = {}
for name, make in [("tfidf_lr", tfidf_lr), ("tfidf_svm", tfidf_svm)]:
    m = make().fit(tr.text, tr.label)
    assert list(m.classes_) == list(range(7)), m.classes_
    lv = predict_logits(m, va.text)
    T = fit_temperature(lv, va.label)
    summary[name] = {"temperature": T}
    for tname, df in {"val": va, **tests}.items():
        lg = predict_logits(m, df.text)
        (out_dir / name).mkdir(exist_ok=True)
        np.savez(out_dir / name / f"logits_{tname}.npz", logits=lg, y=df.label.to_numpy())
        np.savez(out_dir / f"{name}_logits_{tname}.npz", logits=lg, y=df.label.to_numpy())
        raw = classification_summary(df.label.to_numpy(), softmax(lg))
        cal = classification_summary(df.label.to_numpy(), softmax(lg, T))
        summary[name][tname] = {"macro_f1": raw["macro_f1"], "accuracy": raw["accuracy"],
                                "ece_raw": raw["ece"], "ece_calibrated": cal["ece"],
                                "per_class_f1": raw["per_class_f1"]}
        print(f"\n### {name} on {tname} (n={len(df)})  T={T:.2f}  ECE {raw['ece']:.3f} -> {cal['ece']:.3f}")
        print(raw["report"])
(out_dir / "classical_summary.json").write_text(json.dumps(summary, indent=2))
