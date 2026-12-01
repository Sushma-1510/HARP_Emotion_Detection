"""E1 (part 2): BiLSTM / BERT-family / Hybrid. Run on Colab or Kaggle GPU.

Examples:
  python scripts/train_neural.py --model bilstm --epochs 15 --seed 1
  python scripts/train_neural.py --model transformer --pretrained bert-base-uncased --seed 1
  python scripts/train_neural.py --model transformer --pretrained distilbert-base-uncased --seed 1
  python scripts/train_neural.py --model transformer --pretrained roberta-base --seed 1
  python scripts/train_neural.py --model hybrid --pretrained bert-base-uncased --seed 1
Run each with --seed 1..5 for the paper. Logits are saved for calibration/HARP.
  --smoke  : tiny random-weight model, no download (to test the code on CPU)
"""
import argparse
import json

import _path  # noqa: F401
import pandas as pd
from _path import ROOT
from harp_edu.eval.metrics import classification_summary, fit_temperature, softmax
from harp_edu.models.neural import (BiLSTMClassifier, HybridEncoder, TrainConfig, TransformerCLS,
                                    Vocab, make_collate, train)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="hybrid", choices=["bilstm", "transformer", "hybrid"])
ap.add_argument("--pretrained", default="bert-base-uncased")
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--extra-eval", nargs="*", default=[], help="name=path.csv (e.g. setA=results/e2/setA_messages.csv)")
ap.add_argument("--limit", type=int, default=None, help="subsample train (debugging)")
a = ap.parse_args()

P = ROOT / "data/processed"
tr, va = pd.read_csv(P / "train.csv"), pd.read_csv(P / "val.csv")
if a.limit:
    tr = pd.concat([g.head(a.limit // 7) for _, g in tr.groupby("label")]).reset_index(drop=True)
tests = {f.stem: pd.read_csv(f) for f in sorted(P.glob("test_*.csv"))}
from harp_edu.labels import E2I  # noqa: E402
for spec in a.extra_eval:
    name, path = spec.split("=", 1)
    d = pd.read_csv(path)
    d["label"] = d.emotion.map(E2I)
    tests[name] = d

cfg = TrainConfig(model=a.model, pretrained=a.pretrained, seed=a.seed, batch_size=a.batch_size,
                  lr=a.lr, epochs=a.epochs or (15 if a.model == "bilstm" else 6))
tag = f"{a.model}_{a.pretrained.split('/')[-1] if a.model != 'bilstm' else 'w2v'}_s{a.seed}"
if a.smoke:
    tag = "SMOKE_" + tag

if a.model == "bilstm":
    vocab = Vocab(tr.text)
    model = BiLSTMClassifier(len(vocab.itos))
    collate = make_collate("bilstm", vocab=vocab, max_len=cfg.max_len)
else:
    if a.smoke:
        import tempfile
        from collections import Counter
        from transformers import BertConfig, BertModel, BertTokenizerFast
        words = Counter(w for t in tr.text for w in t.lower().split())
        vocab_file = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        vocab_file.write("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] +
                                   [w for w, _ in words.most_common(3000)]))
        vocab_file.close()
        tok = BertTokenizerFast(vocab_file.name)
        enc = BertModel(BertConfig(vocab_size=tok.vocab_size, hidden_size=64, num_hidden_layers=2,
                                   num_attention_heads=2, intermediate_size=128))
    else:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.pretrained)
        enc = AutoModel.from_pretrained(a.pretrained)
    model = TransformerCLS(enc) if a.model == "transformer" else HybridEncoder(enc)
    collate = make_collate("hf", tokenizer=tok, max_len=cfg.max_len)

out_dir = ROOT / "results/e1" / tag
saved = train(model, cfg, collate, (tr.text, tr.label), (va.text, va.label),
              {k: (d.text, d.label) for k, d in tests.items()}, out_dir)
lv, yv = saved["val"]
T = fit_temperature(lv, yv)
res = {"temperature": T}
for name, (lg, y) in saved.items():
    raw, cal = classification_summary(y, softmax(lg)), classification_summary(y, softmax(lg, T))
    res[name] = {"macro_f1": raw["macro_f1"], "accuracy": raw["accuracy"], "ece_raw": raw["ece"],
                 "ece_calibrated": cal["ece"], "per_class_f1": raw["per_class_f1"]}
    print(f"\n### {tag} on {name}: macro-F1={raw['macro_f1']:.4f} ECE {raw['ece']:.3f}->{cal['ece']:.3f}")
    print(raw["report"])
(out_dir / "summary.json").write_text(json.dumps(res, indent=2))
