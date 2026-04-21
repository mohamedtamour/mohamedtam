"""Character-level BiLSTM gibberish-name classifier (PyTorch).

Exposes a scikit-learn-ish API (`fit`, `predict`, `predict_proba`) so it can be
compared against the classical pipeline with the same evaluation code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


PAD = 0
UNK = 1


class Vocab:
    def __init__(self, texts, min_count: int = 1):
        counts: dict[str, int] = {}
        for t in texts:
            for ch in str(t).lower():
                counts[ch] = counts.get(ch, 0) + 1
        chars = sorted([c for c, n in counts.items() if n >= min_count])
        self.stoi = {c: i + 2 for i, c in enumerate(chars)}
        self.stoi["<pad>"] = PAD
        self.stoi["<unk>"] = UNK
        self.itos = {i: c for c, i in self.stoi.items()}

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(ch, UNK) for ch in str(text).lower()[:max_len]]
        return ids + [PAD] * (max_len - len(ids))


class NameDataset(Dataset):
    def __init__(self, texts, labels, vocab: Vocab, max_len: int):
        self.x = np.array([vocab.encode(t, max_len) for t in texts], dtype=np.int64)
        self.y = np.asarray(labels, dtype=np.float32) if labels is not None else None

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        if self.y is None:
            return torch.from_numpy(self.x[i])
        return torch.from_numpy(self.x[i]), torch.tensor(self.y[i])


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, num_layers: int, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(
            emb_dim, hidden, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        mask = (x != PAD).float().unsqueeze(-1)
        emb = self.emb(x)
        out, _ = self.lstm(emb)
        out = out * mask
        pooled = out.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.head(self.dropout(pooled)).squeeze(-1)


@dataclass
class DeepHyperParams:
    emb_dim: int = 64
    hidden: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    epochs: int = 30
    patience: int = 4
    max_len: int = 60
    seed: int = 42


@dataclass
class DeepNameClassifier:
    hp: DeepHyperParams = field(default_factory=DeepHyperParams)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    vocab: Vocab | None = None
    model: BiLSTMClassifier | None = None
    best_val_f1: float = 0.0

    def _seed(self):
        torch.manual_seed(self.hp.seed)
        np.random.seed(self.hp.seed)

    def fit(self, texts, labels, val_split: float = 0.15):
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split

        self._seed()
        texts = np.asarray(texts)
        labels = np.asarray(labels).astype(np.float32)

        X_tr, X_va, y_tr, y_va = train_test_split(
            texts, labels, test_size=val_split, stratify=labels,
            random_state=self.hp.seed,
        )
        self.vocab = Vocab(X_tr)
        train_ds = NameDataset(X_tr, y_tr, self.vocab, self.hp.max_len)
        val_ds = NameDataset(X_va, y_va, self.vocab, self.hp.max_len)

        train_loader = DataLoader(
            train_ds, batch_size=self.hp.batch_size, shuffle=True, drop_last=False,
        )
        val_loader = DataLoader(val_ds, batch_size=self.hp.batch_size, shuffle=False)

        self.model = BiLSTMClassifier(
            vocab_size=len(self.vocab),
            emb_dim=self.hp.emb_dim,
            hidden=self.hp.hidden,
            num_layers=self.hp.num_layers,
            dropout=self.hp.dropout,
        ).to(self.device)

        pos_weight = torch.tensor(
            [(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0)],
            device=self.device, dtype=torch.float32,
        )
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optim = torch.optim.AdamW(
            self.model.parameters(), lr=self.hp.lr, weight_decay=self.hp.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="max", factor=0.5, patience=2,
        )

        best_state, stale = None, 0
        for epoch in range(1, self.hp.epochs + 1):
            self.model.train()
            running = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optim.zero_grad()
                logits = self.model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optim.step()
                running += loss.item() * xb.size(0)
            train_loss = running / len(train_ds)

            self.model.eval()
            with torch.no_grad():
                val_logits = []
                for xb, _ in val_loader:
                    val_logits.append(self.model(xb.to(self.device)).cpu())
                val_prob = torch.sigmoid(torch.cat(val_logits)).numpy()
            val_pred = (val_prob >= 0.5).astype(int)
            val_f1 = f1_score(y_va, val_pred, zero_division=0)
            scheduler.step(val_f1)

            print(f"  epoch {epoch:02d}  loss={train_loss:.4f}  val_f1={val_f1:.4f}")
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.hp.patience:
                    print(f"  early-stop at epoch {epoch}")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, texts) -> np.ndarray:
        if self.model is None or self.vocab is None:
            raise RuntimeError("Model has not been fitted yet.")
        self.model.eval()
        ds = NameDataset(np.asarray(texts), None, self.vocab, self.hp.max_len)
        loader = DataLoader(ds, batch_size=self.hp.batch_size, shuffle=False)
        probs = []
        for xb in loader:
            logits = self.model(xb.to(self.device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
        p1 = np.concatenate(probs)
        return np.stack([1.0 - p1, p1], axis=1)

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts)[:, 1] >= 0.5).astype(int)


def random_hp_search_space() -> list[DeepHyperParams]:
    """A small curated hyperparameter grid for the BiLSTM."""
    grid = []
    for emb in (48, 64, 96):
        for hidden in (96, 128, 192):
            for layers in (1, 2):
                for drop in (0.2, 0.4):
                    for lr in (5e-4, 1e-3):
                        grid.append(DeepHyperParams(
                            emb_dim=emb, hidden=hidden, num_layers=layers,
                            dropout=drop, lr=lr,
                        ))
    return grid
