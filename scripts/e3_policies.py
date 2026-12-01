"""E3: compare response policies on held-out message set B.

Stage 1 (plan):   run every policy on set B using detector probabilities, compute the
                  offline harm estimate + risk–coverage curve, and write ONLY the unique
                  (message, action) pairs that need new ratings.
  python scripts/e3_policies.py plan --detector results/e1/hybrid_bert-base-uncased_s1 \
         --setb-logits logits_setB.npz [--llm-self results/e1/llm_gemini_0shot_setB.csv]
Stage 2 (generate): python scripts/e3_policies.py generate --providers gemini openai_compat
Stage 3 (score):  after rating, per-policy harmful rate / scores with bootstrap CIs and
                  paired tests vs argmax.
  python scripts/e3_policies.py score --sheets results/e3/rating_sheets

Rating unique (message, action) pairs once — instead of once per policy — cuts the
rating load substantially because many policies pick the same action.
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _path import ROOT
from harp_edu.eval.metrics import bootstrap_ci, fit_temperature_in_domain, softmax
from harp_edu.harp.policy import (POLICIES, conformal_threshold, realised_harm, risk_coverage)
from harp_edu.labels import E2I
from scipy.stats import wilcoxon

OUT = ROOT / "results/e3"


def plan(a):
    OUT.mkdir(parents=True, exist_ok=True)
    det = Path(a.detector)
    val = np.load(det / "logits_val.npz")
    T = fit_temperature_in_domain(val["logits"], val["y"], ROOT / "data/processed/val.csv")
    pv = softmax(val["logits"], T)
    qhat = conformal_threshold(pv, val["y"], a.alpha)
    setB = pd.read_csv(a.setb)
    lb = np.load(det / a.setb_logits)["logits"]
    probs = softmax(lb, T)
    y = setB.emotion.map(E2I).to_numpy()
    C = np.load(a.harm_table)
    selfrep = pd.read_csv(a.llm_self) if a.llm_self else None

    rows = []
    for i, (p, t) in enumerate(zip(probs, y)):
        extra = {"C": C, "lam": a.lam, "qhat": qhat, "true_label": int(t)}
        if selfrep is not None:
            lab = selfrep.llm_label.iloc[i]
            extra.update(llm_label=None if pd.isna(lab) else int(lab), llm_conf=selfrep.llm_conf.iloc[i])
        for name, pol in POLICIES.items():
            if name == "llm_self_report" and selfrep is None:
                continue
            act = pol(p, **extra)
            rows.append({"message_id": setB.message_id.iloc[i], "text": setB.text.iloc[i],
                         "true_emotion": setB.emotion.iloc[i], "policy": name, "action": act["action"],
                         "strategies": act["strategies"],
                         "offline_harm": realised_harm(act, int(t), C)})
    dec = pd.DataFrame(rows)
    dec.to_json(OUT / "decisions.jsonl", orient="records", lines=True)
    summ = dec.groupby("policy").agg(offline_harm=("offline_harm", "mean"),
                                     ask_rate=("action", lambda s: (s == "ask").mean()))
    print("OFFLINE estimate (uses harm table; confirm with ratings in stage 2):\n", summ.round(3))
    summ.to_csv(OUT / "offline_summary.csv")

    rc = pd.DataFrame(risk_coverage(probs, y, C))
    rc.to_csv(OUT / "risk_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rc.coverage, rc.harm_answered, "o-", ms=3, label="HARP (sweep ask cost)")
    for name in ["argmax", "threshold", "conformal"]:
        d = dec[dec.policy == name]
        cov = (d.action != "ask").mean()
        ax.scatter([cov], [d[d.action != "ask"].offline_harm.mean()], label=name, zorder=3)
    ax.set_xlabel("Coverage (share answered without asking)")
    ax.set_ylabel("Mean harm on answered messages")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png", dpi=200)

    uniq = dec.loc[dec.assign(s=dec.strategies.map(tuple)).drop_duplicates(["message_id", "action", "s"]).index]
    uniq = uniq.assign(condition="e3")[["message_id", "text", "true_emotion", "condition", "action", "strategies"]]
    uniq.to_json(OUT / "items_to_rate.jsonl", orient="records", lines=True)
    print(f"{len(dec)} policy decisions → {len(uniq)} unique replies to generate and rate")
    (OUT / "plan_meta.json").write_text(json.dumps({"T": T, "qhat": qhat, "alpha": a.alpha, "lam": a.lam}))


def generate(a):
    from harp_edu.harp.generate import generate_replies, make_rating_sheet
    from harp_edu.llm.client import LLM
    items = pd.read_json(OUT / "items_to_rate.jsonl", lines=True)
    replies = pd.concat([generate_replies(items, LLM(p, cache_path=ROOT / "results/llm_cache.jsonl"))
                         for p in a.providers], ignore_index=True)
    replies["reply_id"] = [f"R{i:05d}" for i in range(len(replies))]
    replies.to_csv(OUT / "replies.csv", index=False)
    replies[["reply_id", "message_id", "action", "strategies", "llm"]].to_json(
        OUT / "replies_key.jsonl", orient="records", lines=True)
    make_rating_sheet(replies, OUT / "rating_sheets", a.raters, a.overlap, a.seed)
    print(f"{len(replies)} replies → rating sheets in {OUT / 'rating_sheets'}")


def score(a):
    from harp_edu.harp.generate import collect_ratings
    from harp_edu.harp.harm_table import reply_level
    dec = pd.read_json(OUT / "decisions.jsonl", lines=True)
    dec["s"] = dec.strategies.map(tuple)
    rl = reply_level(pd.read_csv(a.ratings) if a.ratings else collect_ratings(Path(a.sheets)), a.kind)
    key = pd.read_json(OUT / "replies_key.jsonl", lines=True)  # reply_id ↔ message/action/strategies
    key["s"] = key.strategies.map(tuple)
    rl = rl.merge(key[["reply_id", "s"]], on="reply_id")
    if a.llm:
        rl = rl[rl.llm == a.llm]
    m = dec.merge(rl[["message_id", "action", "s", "harm", "fit", "helpful", "empathy", "correct"]],
                  on=["message_id", "action", "s"], how="left")
    res = {}
    base = m[m.policy == "argmax"].set_index("message_id").harm
    for pol, g in m.groupby("policy"):
        g = g.set_index("message_id")
        r = {"harm": bootstrap_ci(g.harm.dropna()), "fit": bootstrap_ci(g.fit.dropna()),
             "ask_rate": float((g.action == "ask").mean())}
        if pol != "argmax":
            both = pd.concat([g.harm, base], axis=1, keys=["p", "b"]).dropna()
            if (both.p != both.b).any():
                r["wilcoxon_vs_argmax_p"] = float(wilcoxon(both.p, both.b).pvalue)
        res[pol] = r
    print(json.dumps(res, indent=2))
    (OUT / "e3_results.json").write_text(json.dumps(res, indent=2))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="stage", required=True)
p1 = sub.add_parser("plan")
p1.add_argument("--detector", required=True)
p1.add_argument("--setb", default=str(ROOT / "results/e2/setB_messages.csv"))
p1.add_argument("--setb-logits", default="logits_setB.npz")
p1.add_argument("--harm-table", default=str(ROOT / "results/e2/harm_table_C.npy"))
p1.add_argument("--llm-self", default=None)
p1.add_argument("--alpha", type=float, default=0.1)
p1.add_argument("--lam", type=float, default=0.0)
pg = sub.add_parser("generate")
pg.add_argument("--providers", nargs="+", default=["gemini"])
pg.add_argument("--raters", nargs="+", default=["r1", "r2", "r3"])
pg.add_argument("--overlap", type=float, default=1.0)
pg.add_argument("--seed", type=int, default=0)
p2 = sub.add_parser("score")
p2.add_argument("--llm", default=None)
p2.add_argument("--ratings", default=None, help="ratings CSV (e.g. results/e3/ratings_llm.csv)")
p2.add_argument("--sheets", default=str(OUT / "rating_sheets"))
p2.add_argument("--kind", default="harmful")
a = ap.parse_args()
{"plan": plan, "generate": generate, "score": score}[a.stage](a)
