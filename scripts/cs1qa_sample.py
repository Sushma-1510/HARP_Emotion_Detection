"""Sample real CS1QA student questions for labelling (the real test set).

  python scripts/cs1qa_sample.py --n 300
→ data/raw/cs1qa/cs1qa_sample.csv

Sampling (state this in the paper): half are random; half are enriched with
emotion cues (e.g. "don't know", "stuck", "why", "wonder", or a Korean crying emoticon
ㅠ/ㅜ in the original) so that non-neutral emotions are represented. Machine
translation drops the ㅠㅠ emoticon, so ' :(' is appended to the English text when
the original had it (flag kept in `crying_emoticon`).
"""
import argparse
import re

import _path  # noqa: F401
import pandas as pd
from _path import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
src = ROOT / "data/raw/cs1qa/cs1qa_student_questions.csv"
df = pd.read_csv(src)
df = df[df.text.str.len().between(15, 400)]
cue = re.compile(r"(don'?t (know|understand|get)|not sure|confus|stuck|frustrat|annoy|wonder|curious|why|"
                 r"worr|nervous|scared|afraid|anxious|bored|boring|easy|finally|i (got|did) it|help)", re.I)
df["has_cue"] = df.text.str.contains(cue) | (df.crying_emoticon == 1)
half = a.n // 2
cued = df[df.has_cue].sample(half, random_state=a.seed)
rand = df.drop(cued.index).sample(a.n - half, random_state=a.seed)
s = pd.concat([cued.assign(sampled="cue_enriched"), rand.assign(sampled="random")])
s["text_translation"] = s.text
s["text"] = [t + " :(" if c else t for t, c in zip(s.text, s.crying_emoticon)]
s = s.sample(frac=1, random_state=a.seed).reset_index(drop=True)
s.insert(0, "message_id", [f"CS{i:04d}" for i in range(len(s))])
out = ROOT / "data/raw/cs1qa/cs1qa_sample.csv"
s.to_csv(out, index=False)
print(f"{len(s)} messages → {out}  (cue-enriched {half}, random {a.n - half})")
