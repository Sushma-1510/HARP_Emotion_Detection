"""Build data/processed/{train,val,test_go,test_seed[,test_real]}.csv

Usage:
  python scripts/build_data.py                       # GoEmotions + seed only (now)
  python scripts/build_data.py --academo data/raw/academo_annotated.csv   # after collection
"""
import argparse

import _path  # noqa: F401
from _path import ROOT
from harp_edu.data.build import build

ap = argparse.ArgumentParser()
ap.add_argument("--academo", default=None)
ap.add_argument("--neutral-cap", type=int, default=3000)
ap.add_argument("--real-test", default=None, help="annotated real test CSV, e.g. data/raw/cs1qa/cs1qa_annotated.csv")
a = ap.parse_args()
out = build(ROOT / "data/raw", ROOT / "data/processed", a.academo, a.neutral_cap, a.real_test)
for split, df in out.items():
    print(f"\n== {split}: {len(df)} rows")
    print(df.groupby(["emotion", "source"]).size().unstack(fill_value=0))
