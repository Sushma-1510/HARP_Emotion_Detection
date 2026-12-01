"""Neural emotion detectors (PyTorch) and a shared training loop.

Models
------
* BiLSTMClassifier   : word-level BiLSTM + additive attention (vocab built from train)
* TransformerCLS     : BERT / DistilBERT / RoBERTa, linear head on the first token
* HybridEncoder      : proposed model — transformer [CLS] semantic branch
                       + token-level BiLSTM-attention temporal branch, concatenated
                       (adapted from the text branch of Shankar et al., 2026)

Training: AdamW, linear warm-up, class-balanced focal loss + label smoothing,
early stopping on validation macro-F1. Saves raw logits for calibration.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from harp_edu.labels import NUM_CLASSES


# ── losses ─────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """Class-balanced focal loss with optional label smoothing."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0,
                 smoothing: float = 0.1):
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else torch.tensor([]))
        self.gamma, self.smoothing = gamma, smoothing

    def forward(self, logits, y):
        n = logits.size(1)
        logp = F.log_softmax(logits, 1)
        target = torch.full_like(logp, self.smoothing / (n - 1))
        target.scatter_(1, y[:, None], 1 - self.smoothing)
        p_true = logp.gather(1, y[:, None]).exp().squeeze(1)
        loss = -(target * logp).sum(1) * (1 - p_true) ** self.gamma
        if self.alpha.numel():
            loss = loss * self.alpha[y]
        return loss.mean()


def class_balanced_weights(labels, beta: float = 0.999) -> torch.Tensor:
    """Cui et al. (2019) effective-number weights, normalised to mean 1."""
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
    eff = (1 - beta ** np.maximum(counts, 1)) / (1 - beta)
    w = 1.0 / eff
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float)


# ── attention pooling ──────────────────────────────────────────────────────
class AdditiveAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, 1, bias=False)

    def forward(self, h, mask):
        s = self.v(torch.tanh(self.proj(h))).squeeze(-1)
        s = s.masked_fill(mask == 0, -1e4)
        a = torch.softmax(s, -1)
        return (a.unsqueeze(-1) * h).sum(1), a


# ── BiLSTM ─────────────────────────────────────────────────────────────────
_TOK = re.compile(r"[a-z0-9']+|[^\sa-z0-9]")


def simple_tokenize(t: str):
    return _TOK.findall(str(t).lower())


class Vocab:
    def __init__(self, texts, min_freq: int = 2, max_size: int = 30000):
        c = Counter(w for t in texts for w in simple_tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, n in c.most_common(max_size) if n >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, t, max_len):
        ids = [self.stoi.get(w, 1) for w in simple_tokenize(t)][:max_len]
        return ids or [1]


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb=200, hidden=128, dropout=0.3, emb_matrix=None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        if emb_matrix is not None:
            self.emb.weight.data.copy_(torch.tensor(emb_matrix))
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.att = AdditiveAttention(2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, NUM_CLASSES)

    def forward(self, input_ids, attention_mask, **_):
        h, _ = self.lstm(self.drop(self.emb(input_ids)))
        pooled, _ = self.att(h, attention_mask)
        return self.out(self.drop(pooled))


# ── Transformers ───────────────────────────────────────────────────────────
class TransformerCLS(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.enc = encoder
        hid = encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hid, NUM_CLASSES)

    def forward(self, input_ids, attention_mask, **_):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.out(self.drop(h[:, 0]))


class HybridEncoder(nn.Module):
    """[CLS] semantic branch ‖ BiLSTM-attention over token states → classifier."""

    def __init__(self, encoder, lstm_hidden=128, dropout=0.2):
        super().__init__()
        self.enc = encoder
        hid = encoder.config.hidden_size
        self.sem = nn.Sequential(nn.Linear(hid, 256), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(hid, lstm_hidden, batch_first=True, bidirectional=True)
        self.att = AdditiveAttention(2 * lstm_hidden)
        self.temp = nn.Sequential(nn.Linear(2 * lstm_hidden, 256), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, NUM_CLASSES))

    def forward(self, input_ids, attention_mask, **_):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        s = self.sem(h[:, 0])
        seq, _ = self.lstm(h)
        t, _ = self.att(seq, attention_mask)
        return self.out(torch.cat([s, self.temp(t)], -1))


# ── data ───────────────────────────────────────────────────────────────────
class TextDS(Dataset):
    def __init__(self, texts, labels):
        self.t, self.y = list(texts), list(labels)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        return self.t[i], self.y[i]


def make_collate(kind: str, tokenizer=None, vocab: Vocab | None = None, max_len=128):
    def collate(batch):
        texts, ys = zip(*batch)
        y = torch.tensor(ys, dtype=torch.long)
        if kind == "bilstm":
            seqs = [vocab.encode(t, max_len) for t in texts]
            L = max(len(s) for s in seqs)
            ids = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, :len(s)] = torch.tensor(s)
            return {"input_ids": ids, "attention_mask": (ids != 0).long()}, y
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}, y
    return collate


# ── training ───────────────────────────────────────────────────────────────
@dataclass
class TrainConfig:
    model: str = "hybrid"            # bilstm | transformer | hybrid
    pretrained: str = "bert-base-uncased"
    max_len: int = 128
    batch_size: int = 32
    epochs: int = 6
    lr: float = 2e-5                 # encoder LR (bilstm uses head_lr for everything)
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup: float = 0.1
    gamma: float = 2.0
    smoothing: float = 0.1
    patience: int = 2
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _logits(model, loader, device):
    model.eval()
    out, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = {k: v.to(device) for k, v in x.items()}
            out.append(model(**x).float().cpu())
            ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def train(model, cfg: TrainConfig, collate, train_xy, val_xy, eval_sets: dict, out_dir: Path):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = cfg.device
    model.to(dev)
    tr_loader = DataLoader(TextDS(*train_xy), batch_size=cfg.batch_size, shuffle=True, collate_fn=collate)
    va_loader = DataLoader(TextDS(*val_xy), batch_size=64, collate_fn=collate)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("enc.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    groups = [{"params": head_params, "lr": cfg.head_lr}]
    if enc_params:
        groups.append({"params": enc_params, "lr": cfg.lr})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(tr_loader)
    warm = int(cfg.warmup * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, (total - s) / max(1, total - warm)))
    loss_fn = FocalLoss(class_balanced_weights(np.asarray(train_xy[1])).to(dev), cfg.gamma, cfg.smoothing)

    best, bad, history = -1.0, 0, []
    out_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(cfg.epochs):
        model.train()
        tot = 0.0
        for x, y in tr_loader:
            x, y = {k: v.to(dev) for k, v in x.items()}, y.to(dev)
            loss = loss_fn(model(**x), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        lv, yv = _logits(model, va_loader, dev)
        f1 = f1_score(yv, lv.argmax(1), average="macro")
        history.append({"epoch": ep + 1, "train_loss": tot / len(tr_loader), "val_macro_f1": f1})
        print(f"epoch {ep + 1}: loss={tot / len(tr_loader):.4f} val_macro_f1={f1:.4f}")
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev))
    saved = {}
    for name, xy in {"val": val_xy, **eval_sets}.items():
        loader = DataLoader(TextDS(*xy), batch_size=64, collate_fn=collate)
        lg, y = _logits(model, loader, dev)
        np.savez(out_dir / f"logits_{name}.npz", logits=lg, y=y)
        saved[name] = (lg, y)
    (out_dir / "train_log.json").write_text(json.dumps({"config": asdict(cfg), "history": history}, indent=2))
    return saved
