"""Download the public datasets into data/raw/ (run once).

  python scripts/get_data.py
→ data/raw/goemotions/{train,dev,test}.tsv, emotions.txt
→ data/raw/cs1qa/cs1qa_student_questions.csv  (student questions only, from CS1QA, MIT licence)
Your own files go in by hand:
  data/raw/seed_emotion_text_dataset.xlsx   (your 250 sentences)
  data/raw/synthetic/part1.txt, part2.txt  (AcadEmo-Syn)
"""
import csv
import json
import re

import _path  # noqa: F401
import requests
from _path import ROOT

RAW = ROOT / "data/raw"
GO = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
(RAW / "goemotions").mkdir(parents=True, exist_ok=True)
for f in ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt"]:
    r = requests.get(GO + f, timeout=120)
    r.raise_for_status()
    (RAW / "goemotions" / f).write_bytes(r.content)
    print("GoEmotions", f, len(r.content), "bytes")

print("Downloading CS1QA files...")
CS = "https://raw.githubusercontent.com/cyoon47/CS1QA/main/"


def get_lines(name):
    r = requests.get(CS + "data/final/cleaned/equal/" + name, timeout=600)
    r.raise_for_status()
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


rows, seen = [], set()
for sp in ["train", "dev", "test"]:
    en = get_lines(f"{sp}_cleaned.jsonl")
    ko = get_lines(f"{sp}_cleaned_orig.jsonl")
    for e, k in zip(en, ko):
        if e["questioner"] == "TA":
            continue
        q = " ".join(e["question"].split())
        if q in seen or len(q) < 8:
            continue
        seen.add(q)
        orig = k["question"]
        rows.append({"text": q, "original": " ".join(orig.split()),
                     "orig_language": "en" if orig.strip() == e["question"].strip() else "ko",
                     "crying_emoticon": int(bool(re.search(r"[ㅠㅜ]", orig))),
                     "lab": e["labNo"], "task": e["taskNo"], "question_type": e.get("questionType"),
                     "cs1qa_split": sp})
(RAW / "cs1qa").mkdir(parents=True, exist_ok=True)
with open(RAW / "cs1qa/cs1qa_student_questions.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(RAW / "cs1qa/LICENSE").write_bytes(requests.get(CS + "LICENSE", timeout=60).content)
print("CS1QA:", len(rows), "student questions")
