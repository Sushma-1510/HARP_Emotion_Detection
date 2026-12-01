"""Generate tutor replies for (message, action) pairs and build blinded rating sheets."""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from harp_edu.llm.client import LLM
from harp_edu.llm.prompts import reply_prompt


def generate_replies(items: pd.DataFrame, llm: LLM) -> pd.DataFrame:
    """items columns: message_id, text, true_emotion, condition, action, strategies(list)."""
    rows = []
    n = len(items)
    for i, r in enumerate(items.itertuples(index=False), 1):
        action = {"action": r.action, "strategies": list(r.strategies)}
        sys, user = reply_prompt(r.text, action)
        rows.append({**r._asdict(), "llm": llm.name, "reply": llm(sys, user)})
        if i % 20 == 0 or i == n:
            print(f"  replies: {i}/{n}", flush=True)
    out = pd.DataFrame(rows)
    out.insert(0, "reply_id", [f"R{i:05d}" for i in range(len(out))])
    return out


def make_rating_sheet(replies: pd.DataFrame, out_dir: Path, raters: list[str],
                      overlap_frac: float = 1.0, seed: int = 0):
    """Write one blinded, shuffled sheet per rater plus a hidden key file.

    Raters see only: item, student message, tutor reply, and empty rating columns.
    They never see the condition, action, model or detected emotion.
    overlap_frac=1.0 → everyone rates everything. Lower it to split the load;
    the overlapping share is used for agreement statistics.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    key_cols = ["reply_id", "message_id", "true_emotion", "condition", "action", "llm"]
    replies[key_cols].to_csv(out_dir / "KEY_do_not_share.csv", index=False)
    rng = random.Random(seed)
    ids = list(replies.reply_id)
    rng.shuffle(ids)
    n_overlap = int(len(ids) * overlap_frac)
    shared, rest = ids[:n_overlap], ids[n_overlap:]
    for k, rater in enumerate(raters):
        mine = shared + rest[k::len(raters)]
        rng.shuffle(mine)
        sheet = replies.set_index("reply_id").loc[mine, ["text", "reply"]].reset_index()
        sheet = sheet.rename(columns={"text": "student_message", "reply": "tutor_reply"})
        sheet.insert(0, "item", range(1, len(sheet) + 1))
        for c in ["fit_1to5", "helpful_1to5", "empathy_1to5", "correct_1to5", "harmful_0or1", "comment"]:
            sheet[c] = ""
        sheet.to_excel(out_dir / f"rating_sheet_{rater}.xlsx", index=False)


def collect_ratings(sheet_dir: Path) -> pd.DataFrame:
    """Join filled rating sheets with the key → long ratings table for harm_table.estimate."""
    key = pd.read_csv(sheet_dir / "KEY_do_not_share.csv")
    frames = []
    for f in sorted(sheet_dir.glob("rating_sheet_*.xlsx")):
        s = pd.read_excel(f)
        s["rater"] = f.stem.replace("rating_sheet_", "")
        frames.append(s)
    r = pd.concat(frames).rename(columns={"fit_1to5": "fit", "helpful_1to5": "helpful",
                                          "empathy_1to5": "empathy", "correct_1to5": "correct",
                                          "harmful_0or1": "harmful"})
    r = r.dropna(subset=["fit", "harmful"])
    return r.merge(key, on="reply_id")