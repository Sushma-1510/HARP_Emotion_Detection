"""Build the training / validation / test CSVs.

Sources
-------
* seed      : the 250 hand-written academic sentences (data/raw/seed_emotion_text_dataset.xlsx)
* goemotions: GoEmotions single-label examples mapped to academic classes
* academo   : (later) real student sentences from the Google Form, multi-annotator
* moocposts : (later, optional) Stanford MOOCPosts forum posts

Every output row has: text, emotion, label, source, split
Rule: synthetic / LLM-paraphrased text may appear ONLY in the train split.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from harp_edu.labels import E2I, EMOTIONS, GOEMOTIONS_MAP

SEED = 42


def _clean(t: str) -> str:
    t = str(t).replace("\n", " ").strip()
    t = re.sub(r"\s+", " ", t)
    return t


# ── GoEmotions ─────────────────────────────────────────────────────────────
def load_goemotions(raw_dir: Path, neutral_cap: int = 3000) -> pd.DataFrame:
    names = (raw_dir / "goemotions" / "emotions.txt").read_text().split()
    frames = []
    for split, out in [("train", "train"), ("dev", "val"), ("test", "test_go")]:
        df = pd.read_csv(raw_dir / "goemotions" / f"{split}.tsv", sep="\t",
                         header=None, names=["text", "labels", "id"], quoting=3)
        df = df[~df["labels"].astype(str).str.contains(",")]  # single-label only
        df["go"] = df["labels"].astype(int).map(lambda i: names[i])
        df["emotion"] = df["go"].map(GOEMOTIONS_MAP)
        df = df.dropna(subset=["emotion"])
        # cap Neutral so it does not swamp the academic classes
        cap = neutral_cap if out == "train" else max(1, neutral_cap // 6)
        neu = df[df.emotion == "Neutral"]
        if len(neu) > cap:
            df = pd.concat([df[df.emotion != "Neutral"],
                            neu.sample(cap, random_state=SEED)])
        df["split"] = out
        frames.append(df)
    go = pd.concat(frames, ignore_index=True)
    go["source"] = "goemotions"
    # Reddit text: strip the [NAME]/[RELIGION] placeholders' brackets
    go["text"] = go["text"].map(_clean)
    return go[["text", "emotion", "source", "split", "go"]]


# ── Seed academic sentences ────────────────────────────────────────────────
def load_seed(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_excel(raw_dir / "seed_emotion_text_dataset.xlsx")
    df = df[["text", "emotion"]].copy()
    df["text"] = df["text"].map(_clean)
    df["source"] = "seed_curated"
    # 60 / 20 / 20 stratified: train / val / test_seed (academic proxy test set)
    tr, rest = train_test_split(df, test_size=0.4, stratify=df.emotion, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest.emotion, random_state=SEED)
    tr["split"], va["split"], te["split"] = "train", "val", "test_seed"
    return pd.concat([tr, va, te], ignore_index=True)


# ── Synthetic academic sentences (written by an AI model, disclosed) ───────
def load_synthetic(raw_dir: Path) -> pd.DataFrame:
    """AI-written academic sentences (data/raw/synthetic/*.txt, 'Emotion|text' lines).

    Split 60/15/25 → train / val / test_syn. test_syn is an IN-DOMAIN SYNTHETIC
    test set: report it separately and never present it as real student data.
    """
    rows = []
    for f in sorted((raw_dir / "synthetic").glob("*.txt")):
        for line in f.read_text().splitlines():
            if "|" in line:
                e, t = line.split("|", 1)
                rows.append({"text": _clean(t), "emotion": e.strip()})
    df = pd.DataFrame(rows).drop_duplicates("text")
    assert set(df.emotion) <= set(EMOTIONS), set(df.emotion) - set(EMOTIONS)
    df["source"] = "synthetic_llm"
    tr, rest = train_test_split(df, test_size=0.40, stratify=df.emotion, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.625, stratify=rest.emotion, random_state=SEED)
    tr["split"], va["split"], te["split"] = "train", "val", "test_syn"
    return pd.concat([tr, va, te], ignore_index=True)


# ── Real student data (AcadEmo-Text) — multi-annotator ─────────────────────
def load_academo(path: Path, annotator_cols: list[str] | None = None,
                 test_frac: float = 0.5, val_frac: float = 0.15) -> pd.DataFrame:
    """Expected CSV columns: text, ann_1, ann_2, ann_3 (each an emotion name),
    optional writer_id (one per Google Form submission; MOOCPosts: post author/thread id),
    optional source (e.g. 'survey_elicited' or 'moocposts_spontaneous').

    Produces majority label + soft label distribution. Items with no majority
    (all annotators disagree) are kept with emotion = majority by first annotator
    order but flagged `no_majority=True` so they can be excluded or analysed.
    Most of this real data goes to the TEST split — that is the point of it.
    """
    df = pd.read_csv(path)
    ann = annotator_cols or [c for c in df.columns if c.startswith("ann_")]
    counts = np.zeros((len(df), len(EMOTIONS)))
    for c in ann:
        for i, v in enumerate(df[c]):
            if isinstance(v, str) and v in E2I:
                counts[i, E2I[v]] += 1
    df["emotion"] = [EMOTIONS[i] for i in counts.argmax(1)]
    df["no_majority"] = counts.max(1) < (len(ann) / 2)
    for j, e in enumerate(EMOTIONS):
        df[f"soft_{e}"] = counts[:, j] / counts.sum(1).clip(min=1)
    if "source" not in df:
        df["source"] = "academo"
    if "writer_id" in df:
        # WRITER-DISJOINT split: no student's sentences appear in two splits
        # (prevents the model scoring well by memorising one student's style).
        te_idx, rest_idx = _group_split(df, test_frac, "writer_id")
        te, rest = df.loc[te_idx], df.loc[rest_idx]
        va_idx, tr_idx = _group_split(rest, val_frac / (1 - test_frac), "writer_id")
        va, tr = rest.loc[va_idx], rest.loc[tr_idx]
    else:
        rest, te = train_test_split(df, test_size=test_frac, stratify=df.emotion, random_state=SEED)
        tr, va = train_test_split(rest, test_size=val_frac / (1 - test_frac),
                                  stratify=rest.emotion, random_state=SEED)
    tr["split"], va["split"], te["split"] = "train", "val", "test_real"
    return pd.concat([tr, va, te], ignore_index=True)


def _group_split(df: pd.DataFrame, frac: float, group_col: str):
    """Pick whole groups (writers) for a split of ~`frac` of rows, roughly stratified."""
    k = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    rest_i, pick_i = next(sgkf.split(df, df.emotion, df[group_col]))
    return df.index[pick_i], df.index[rest_i]


def load_real_test_only(path: Path) -> pd.DataFrame:
    """Annotated real messages used ONLY for testing (e.g. CS1QA). Needs `emotion` column."""
    df = pd.read_csv(path)
    df = df[df.emotion.isin(EMOTIONS)].copy()
    df["source"] = df.get("source", "cs1qa")
    df["split"] = "test_real"
    return df


def build(raw_dir: str | Path, out_dir: str | Path, academo_csv: str | None = None,
          neutral_cap: int = 3000, real_test_csv: str | None = None) -> dict[str, pd.DataFrame]:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [load_goemotions(raw_dir, neutral_cap), load_seed(raw_dir)]
    if (raw_dir / "synthetic").exists():
        parts.append(load_synthetic(raw_dir))
    if academo_csv:
        parts.append(load_academo(Path(academo_csv)))
    if real_test_csv:
        parts.append(load_real_test_only(Path(real_test_csv)))
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["text"])
    df["label"] = df.emotion.map(E2I).astype(int)
    out = {}
    for split, g in df.groupby("split"):
        g = g.sample(frac=1, random_state=SEED).reset_index(drop=True)
        g.to_csv(out_dir / f"{split}.csv", index=False)
        out[split] = g
    return out
