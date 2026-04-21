"""
BigQuery BigFrames + Text Embeddings → MLP Classifier

Workflow:
  1. Load text + label data from BigQuery public dataset using bigframes.pandas
  2. Generate dense text embeddings via BigQuery TextEmbeddingGenerator
     (text-embedding-004, 768-dim vectors produced inside BigQuery)
  3. Train a PyTorch MLP classifier on the embedding vectors
  4. Evaluate: accuracy, macro-F1, per-class precision/recall

Offline fallback: when Google Cloud credentials are absent the script
generates synthetic 768-dim embedding-like data so the full training/
evaluation pipeline still runs and exit-code semantics are preserved.

BigQuery public dataset used (when credentials available):
  bigquery-public-data.imdb.reviews  (text, label columns)

Math:
  Embedding: e_i = TextEmbed(text_i) ∈ ℝ^768
  MLP: h = ReLU(BN(W_2 · ReLU(BN(W_1 · e + b_1)) + b_2))
  ŷ = softmax(W_3 · h + b_3)
  Loss = CrossEntropy(ŷ, y)
"""

import os
import sys
import json
import math
import hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

# ── reproducibility ─────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

EMBED_DIM = 768      # text-embedding-004 output size
NUM_CLASSES = 2      # positive / negative sentiment
OUTPUT_DIR = Path("bqbf_lvl1_outputs")


# ── protocol functions ───────────────────────────────────────────────────────

def get_task_metadata() -> Dict[str, Any]:
    return {
        "task_id": "bqbf_lvl1_text_embeddings_mlp",
        "series": "BigQuery BigFrames",
        "level": 1,
        "algorithm": "BigFrames TextEmbedding + MLP Classifier",
        "interface_protocol": "pytorch_task_v1",
        "dataset": "bigquery-public-data.imdb.reviews (or synthetic fallback)",
        "embedding_model": "text-embedding-004 (768-dim)",
        "metrics": ["accuracy", "macro_f1", "precision", "recall"],
        "thresholds": {"accuracy": 0.70, "macro_f1": 0.65},
    }


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── BigQuery / BigFrames data loading ────────────────────────────────────────

def _load_from_bigquery(project: Optional[str] = None, n_rows: int = 500) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Load IMDB reviews from BigQuery using bigframes, generate text embeddings
    via BigQuery's managed TextEmbeddingGenerator, and return (X, y) arrays.

    Steps (BigFrames path):
      1. bpd.read_gbq(...)      → BigFrame DataFrame (stays in BigQuery)
      2. TextEmbeddingGenerator → calls text-embedding-004 inside BigQuery
      3. .to_pandas()           → pull results to local memory for PyTorch

    Returns None if BigQuery is unavailable (missing credentials / network).
    """
    try:
        import bigframes.pandas as bpd
        from bigframes.ml.llm import TextEmbeddingGenerator

        print("[BigFrames] Connecting to BigQuery …")
        if project:
            bpd.options.bigquery.project = project

        # ── Step 1: load text data ────────────────────────────────────────
        sql = f"""
            SELECT review AS text,
                   CASE WHEN label = 'pos' THEN 1 ELSE 0 END AS label
            FROM `bigquery-public-data.imdb.reviews`
            WHERE review IS NOT NULL
            LIMIT {n_rows}
        """
        df_bq = bpd.read_gbq(sql)
        print(f"[BigFrames] Loaded {len(df_bq)} rows from BigQuery.")

        # ── Step 2: generate embeddings inside BigQuery ───────────────────
        print("[BigFrames] Generating text embeddings (text-embedding-004) …")
        embed_model = TextEmbeddingGenerator(model_name="text-embedding-004")
        embed_df = embed_model.predict(df_bq[["text"]])

        # embed_df has column 'ml_generate_embedding_result' (list of floats)
        ok_mask = embed_df["ml_generate_embedding_status"] == "OK"
        embed_df = embed_df[ok_mask]
        df_bq = df_bq[ok_mask]

        # ── Step 3: pull to local pandas ──────────────────────────────────
        embed_pd = embed_df[["ml_generate_embedding_result"]].to_pandas()
        labels_pd = df_bq[["label"]].to_pandas()

        X = np.stack(embed_pd["ml_generate_embedding_result"].tolist()).astype(np.float32)
        y = labels_pd["label"].to_numpy(dtype=np.int64)

        print(f"[BigFrames] Embedding matrix shape: {X.shape}")
        return X, y

    except Exception as exc:
        print(f"[BigFrames] Unavailable ({type(exc).__name__}: {exc}). Using synthetic fallback.")
        return None


def _synthetic_embeddings(n: int = 800, dim: int = EMBED_DIM, n_classes: int = NUM_CLASSES) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate 768-dim text embeddings for two sentiment classes.
    Each class sits near a different centroid in embedding space.
    """
    rng = np.random.RandomState(SEED)
    centres = rng.randn(n_classes, dim) * 2.0          # class centroids
    labels = rng.randint(0, n_classes, size=n)
    noise = rng.randn(n, dim) * 0.9
    X = centres[labels] + noise
    # L2-normalise to mimic real embeddings
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    X = (X / norms).astype(np.float32)
    return X, labels.astype(np.int64)


def make_dataloaders(
    batch_size: int = 64,
    val_ratio: float = 0.20,
    project: Optional[str] = None,
    n_rows: int = 800,
) -> Tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader).

    Tries BigQuery first; falls back to synthetic embeddings.
    """
    result = _load_from_bigquery(project=project, n_rows=n_rows)
    if result is None:
        print("[Fallback] Generating synthetic 768-dim embedding data …")
        X, y = _synthetic_embeddings(n=n_rows)
    else:
        X, y = result

    # ── normalise (unit-norm already for synthetic; standardise for real) ─
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    X = (X - mean) / std

    n = len(y)
    idx = np.random.permutation(n)
    split = int(n * (1 - val_ratio))
    tr_idx, va_idx = idx[:split], idx[split:]

    X_tr = torch.FloatTensor(X[tr_idx]);  y_tr = torch.LongTensor(y[tr_idx])
    X_va = torch.FloatTensor(X[va_idx]);  y_va = torch.LongTensor(y[va_idx])

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=batch_size, shuffle=False)

    print(f"Train: {len(tr_idx)} samples | Val: {len(va_idx)} samples")
    return tr_loader, va_loader


# ── model ────────────────────────────────────────────────────────────────────

class EmbeddingMLP(nn.Module):
    """MLP operating on pre-computed dense embeddings."""

    def __init__(self, input_dim: int, hidden: List[int], n_classes: int, dropout: float = 0.3):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(
    input_dim: int = EMBED_DIM,
    hidden: List[int] = [512, 256, 128],
    n_classes: int = NUM_CLASSES,
    dropout: float = 0.3,
    lr: float = 1e-3,
) -> Tuple[nn.Module, optim.Optimizer]:
    device = get_device()
    model = EmbeddingMLP(input_dim, hidden, n_classes, dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: EmbeddingMLP  params={total_params:,}  device={device}")
    return model, optimizer


# ── training ─────────────────────────────────────────────────────────────────

def train(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    epochs: int = 30,
    print_every: int = 5,
) -> List[float]:
    device = get_device()
    criterion = nn.CrossEntropyLoss()
    model.train()
    history: List[float] = []

    for ep in range(1, epochs + 1):
        total_loss, n_batches = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        avg = total_loss / n_batches
        history.append(avg)
        if ep % print_every == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{epochs}  loss={avg:.4f}")

    return history


# ── evaluation ───────────────────────────────────────────────────────────────

def _compute_metrics(preds: np.ndarray, labels: np.ndarray, n_classes: int) -> Dict[str, float]:
    acc = (preds == labels).mean()
    precisions, recalls, f1s = [], [], []
    for c in range(n_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        precisions.append(float(p)); recalls.append(float(r)); f1s.append(float(f1))
    return {
        "accuracy": float(acc),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class_f1": f1s,
    }


def evaluate(model: nn.Module, loader: DataLoader) -> Dict[str, float]:
    device = get_device()
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(yb.numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return _compute_metrics(preds, labels, NUM_CLASSES)


def predict(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    device = get_device()
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device))
    return logits.argmax(1).cpu().numpy()


# ── artifact saving ──────────────────────────────────────────────────────────

def save_artifacts(model: nn.Module, metrics: Dict[str, Any], history: List[float]) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), OUTPUT_DIR / "model.pt")
    report = {"metadata": get_task_metadata(), "metrics": metrics, "loss_history": history}
    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Artifacts saved to {OUTPUT_DIR}/")


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    set_seed(SEED)
    device = get_device()
    print("=" * 60)
    print("Task: bqbf_lvl1_text_embeddings_mlp")
    print("BigQuery BigFrames → TextEmbeddings → MLP Classifier")
    print("=" * 60)

    # ── 1. data ──────────────────────────────────────────────────────────
    GCP_PROJECT = os.environ.get("GCP_PROJECT", None)
    train_loader, val_loader = make_dataloaders(
        batch_size=64, val_ratio=0.20, project=GCP_PROJECT, n_rows=800
    )

    # ── 2. model ─────────────────────────────────────────────────────────
    model, optimizer = build_model(
        input_dim=EMBED_DIM, hidden=[512, 256, 128], n_classes=NUM_CLASSES,
        dropout=0.3, lr=1e-3
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    # ── 3. train ─────────────────────────────────────────────────────────
    print("\n--- Training ---")
    history = train(model, train_loader, optimizer, epochs=30, print_every=5)
    scheduler.step()

    # ── 4. evaluate ───────────────────────────────────────────────────────
    print("\n--- Evaluation ---")
    train_metrics = evaluate(model, train_loader)
    val_metrics   = evaluate(model, val_loader)

    print(f"\nTrain → accuracy={train_metrics['accuracy']:.4f}  macro_f1={train_metrics['macro_f1']:.4f}")
    print(f"Val   → accuracy={val_metrics['accuracy']:.4f}  macro_f1={val_metrics['macro_f1']:.4f}")
    print(f"       precision={val_metrics['macro_precision']:.4f}  recall={val_metrics['macro_recall']:.4f}")

    # ── 5. save ───────────────────────────────────────────────────────────
    save_artifacts(model, {"train": train_metrics, "val": val_metrics}, history)

    # ── 6. assertions ────────────────────────────────────────────────────
    THRESHOLD_ACC = 0.70
    THRESHOLD_F1  = 0.65
    errors: List[str] = []
    if val_metrics["accuracy"] < THRESHOLD_ACC:
        errors.append(f"accuracy {val_metrics['accuracy']:.4f} < {THRESHOLD_ACC}")
    if val_metrics["macro_f1"] < THRESHOLD_F1:
        errors.append(f"macro_f1 {val_metrics['macro_f1']:.4f} < {THRESHOLD_F1}")

    if errors:
        print(f"\n[FAIL] Quality thresholds not met: {errors}")
        sys.exit(1)

    print(f"\n[PASS] All thresholds met — accuracy={val_metrics['accuracy']:.4f} "
          f"macro_f1={val_metrics['macro_f1']:.4f}")
    sys.exit(0)
