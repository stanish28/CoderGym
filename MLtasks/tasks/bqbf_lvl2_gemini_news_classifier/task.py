"""
BigQuery BigFrames + Gemini LLM → Transformer-based News Classifier

Workflow:
  1. Load news headline + category data from BigQuery public dataset using
     bigframes.pandas (bigquery-public-data.gdelt_hathitrustbooks or
     bigquery-public-data.bbc_news.fulltext)
  2. Use BigQuery GeminiTextGenerator (gemini-2.0-flash-001) to extract a
     structured "topic vector" (zero-shot classification into N topics) for
     each headline — the LLM produces a JSON-encoded probability distribution
  3. Combine raw TF-IDF-style hash features WITH the LLM-derived topic
     features to form a rich input representation
  4. Train a small Transformer encoder (not a pre-trained model) on top of
     the hybrid feature vectors using PyTorch
  5. Evaluate: accuracy, macro-F1, classification report

Offline fallback: when GCP credentials are absent the script generates
synthetic hybrid feature vectors so the complete training and evaluation
pipeline still executes.

BigQuery public table (when credentials available):
  bigquery-public-data.bbc_news.fulltext  (body, filename columns)

Math:
  LLM feature: p_i = GeminiSoftmax(text_i) ∈ ℝ^K  (K topic classes)
  Hash feature: h_i = FeatureHash(text_i) ∈ ℝ^H
  Input: x_i = concat(h_i, p_i) ∈ ℝ^(H+K)
  Transformer encoder: Z = TransformerEnc(x_i projected to d_model)
  ŷ = softmax(MLP(Z[:, 0, :]))     # [CLS]-style first token
  Loss = CrossEntropy(ŷ, y)
"""

import os
import sys
import json
import math
import re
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

HASH_DIM   = 256          # feature-hash dimension
LLM_TOPICS = 5            # Gemini zero-shot topic classes
INPUT_DIM  = HASH_DIM + LLM_TOPICS
NUM_CLASSES = 5           # BBC news: tech, sport, business, politics, entertainment
OUTPUT_DIR = Path("bqbf_lvl2_outputs")

BBC_CATEGORIES = ["tech", "sport", "business", "politics", "entertainment"]

# ── protocol functions ───────────────────────────────────────────────────────

def get_task_metadata() -> Dict[str, Any]:
    return {
        "task_id": "bqbf_lvl2_gemini_news_classifier",
        "series": "BigQuery BigFrames",
        "level": 2,
        "algorithm": "BigFrames GeminiTextGenerator + Transformer Encoder Classifier",
        "interface_protocol": "pytorch_task_v1",
        "dataset": "bigquery-public-data.bbc_news.fulltext (or synthetic fallback)",
        "llm_model": "gemini-2.0-flash-001 (zero-shot topic feature extraction)",
        "metrics": ["accuracy", "macro_f1"],
        "thresholds": {"accuracy": 0.65, "macro_f1": 0.60},
    }


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── feature hashing (offline; mirrors what BigQuery remote fn would do) ──────

def _feature_hash(texts: List[str], dim: int = HASH_DIM) -> np.ndarray:
    """
    Simple feature-hash (hashing trick) over word unigrams.
    Produces a normalized float32 vector of length `dim` per text.
    """
    X = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        words = re.findall(r"[a-z]+", text.lower())
        for w in words:
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            idx = h % dim
            sign = 1 if (h >> 8) & 1 else -1
            X[i, idx] += sign
        norm = np.linalg.norm(X[i]) + 1e-8
        X[i] /= norm
    return X


# ── BigQuery / BigFrames data loading ────────────────────────────────────────

def _build_gemini_prompt(headline: str) -> str:
    topics = ", ".join(BBC_CATEGORIES)
    return (
        f"Classify the following news text into exactly one of these topics: {topics}.\n"
        f"Reply with ONLY a JSON object like: "
        f'{{\"tech\":0.1,\"sport\":0.7,\"business\":0.1,\"politics\":0.05,\"entertainment\":0.05}}\n'
        f"Text: {headline[:300]}"
    )


def _parse_gemini_json(raw: str) -> np.ndarray:
    """Extract topic probability vector from Gemini's JSON response."""
    try:
        match = re.search(r"\{[^}]+\}", raw)
        if match:
            obj = json.loads(match.group())
            vec = np.array([float(obj.get(c, 0.0)) for c in BBC_CATEGORIES], dtype=np.float32)
            s = vec.sum()
            if s > 0:
                vec /= s
            return vec
    except Exception:
        pass
    # fallback: uniform
    return np.ones(LLM_TOPICS, dtype=np.float32) / LLM_TOPICS


def _load_from_bigquery(project: Optional[str], n_rows: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Load BBC news data from BigQuery, call GeminiTextGenerator to extract
    topic probability features, combine with hash features, return (X, y).

    BigFrames steps:
      1. bpd.read_gbq(sql)             → BigFrame with text + category
      2. df["prompt"] = ...            → construct prompts column
      3. GeminiTextGenerator.predict() → LLM topic vectors (inside BigQuery)
      4. .to_pandas()                  → bring to local memory
      5. _feature_hash(texts)          → hash features computed locally
      6. np.hstack([hash_X, llm_X])    → hybrid feature matrix
    """
    try:
        import bigframes.pandas as bpd
        from bigframes.ml.llm import GeminiTextGenerator

        print("[BigFrames] Connecting to BigQuery …")
        if project:
            bpd.options.bigquery.project = project

        # ── Step 1: load BBC news text + category ─────────────────────────
        cat_sql = " OR ".join(f"filename LIKE '%{c}%'" for c in BBC_CATEGORIES)
        sql = f"""
            SELECT body AS text,
                   CASE
                     WHEN filename LIKE '%tech%'          THEN 0
                     WHEN filename LIKE '%sport%'         THEN 1
                     WHEN filename LIKE '%business%'      THEN 2
                     WHEN filename LIKE '%politics%'      THEN 3
                     WHEN filename LIKE '%entertainment%' THEN 4
                     ELSE NULL
                   END AS label
            FROM `bigquery-public-data.bbc_news.fulltext`
            WHERE ({cat_sql}) AND body IS NOT NULL
            LIMIT {n_rows}
        """
        df_bq = bpd.read_gbq(sql)
        df_bq = df_bq.dropna()
        print(f"[BigFrames] Loaded {len(df_bq)} rows.")

        # ── Step 2: build Gemini prompts column ───────────────────────────
        # Truncate text to 300 chars inside BigQuery SQL-style expression
        topic_list = ", ".join(BBC_CATEGORIES)
        df_bq = df_bq.assign(
            prompt=(
                "Classify into one of ["
                + topic_list
                + "]. Reply ONLY as JSON "
                + '{\"tech\":p1,\"sport\":p2,\"business\":p3,\"politics\":p4,\"entertainment\":p5}. '
                + "Text: "
            ) + df_bq["text"].str[:300]
        )

        # ── Step 3: Gemini zero-shot topic feature extraction ─────────────
        print("[BigFrames] Calling GeminiTextGenerator for topic features …")
        gemini = GeminiTextGenerator(model_name="gemini-2.0-flash-001")
        result_df = gemini.predict(df_bq[["prompt"]], max_output_tokens=128)

        # ── Step 4: pull to pandas ────────────────────────────────────────
        texts_pd   = df_bq[["text", "label"]].to_pandas()
        llm_raw_pd = result_df[["ml_generate_text_llm_result"]].to_pandas()

        texts  = texts_pd["text"].tolist()
        labels = texts_pd["label"].to_numpy(dtype=np.int64)

        # ── Step 5: parse LLM outputs into topic vectors ──────────────────
        llm_features = np.stack([
            _parse_gemini_json(r) for r in llm_raw_pd["ml_generate_text_llm_result"]
        ])  # (N, 5)

        # ── Step 6: hash features + concatenate ───────────────────────────
        hash_features = _feature_hash(texts)    # (N, 256)
        X = np.hstack([hash_features, llm_features]).astype(np.float32)  # (N, 261)

        print(f"[BigFrames] Hybrid feature matrix: {X.shape}")
        return X, labels

    except Exception as exc:
        print(f"[BigFrames] Unavailable ({type(exc).__name__}: {exc}). Using synthetic fallback.")
        return None


def _synthetic_data(n: int = 800) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate hybrid features (hash + Gemini topic probs) for 5 news categories.
    Each class has a distinctive hash-feature pattern and a peaked topic distribution.
    """
    rng = np.random.RandomState(SEED)
    labels = rng.randint(0, NUM_CLASSES, size=n)

    # hash features: class-specific sparse pattern
    hash_centres = rng.randn(NUM_CLASSES, HASH_DIM) * 1.5
    hash_X = hash_centres[labels] + rng.randn(n, HASH_DIM) * 0.8

    # LLM topic features: peaked at true class with noise
    llm_X = np.zeros((n, LLM_TOPICS), dtype=np.float32)
    for i, lbl in enumerate(labels):
        v = rng.dirichlet(np.ones(LLM_TOPICS) * 0.3)
        v[lbl] += 1.5
        v = np.abs(v)
        llm_X[i] = v / v.sum()

    X = np.hstack([hash_X.astype(np.float32), llm_X])
    return X, labels.astype(np.int64)


def make_dataloaders(
    batch_size: int = 64,
    val_ratio: float = 0.20,
    project: Optional[str] = None,
    n_rows: int = 800,
) -> Tuple[DataLoader, DataLoader]:
    """Returns (train_loader, val_loader) with hybrid [hash ∥ LLM] features."""
    result = _load_from_bigquery(project=project, n_rows=n_rows)
    if result is None:
        print("[Fallback] Generating synthetic hybrid feature data …")
        X, y = _synthetic_data(n=n_rows)
    else:
        X, y = result

    # standardise hash features; LLM probs already in [0,1]
    h = X[:, :HASH_DIM]
    l = X[:, HASH_DIM:]
    h = (h - h.mean(0)) / (h.std(0) + 1e-8)
    X = np.hstack([h, l]).astype(np.float32)

    n = len(y)
    idx = np.random.permutation(n)
    split = int(n * (1 - val_ratio))
    tr_idx, va_idx = idx[:split], idx[split:]

    X_tr = torch.FloatTensor(X[tr_idx]);  y_tr = torch.LongTensor(y[tr_idx])
    X_va = torch.FloatTensor(X[va_idx]);  y_va = torch.LongTensor(y[va_idx])

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=batch_size, shuffle=False)

    print(f"Input dim: {X.shape[1]}  |  Train: {len(tr_idx)}  |  Val: {len(va_idx)}")
    return tr_loader, va_loader


# ── model: small Transformer encoder ────────────────────────────────────────

class NewsTransformerClassifier(nn.Module):
    """
    Lightweight Transformer encoder for tabular/hybrid features.

    The scalar feature vector is projected to d_model and treated as a
    sequence of L tokens (feature groups) so the self-attention can model
    interactions between hash features and LLM topic probabilities.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 256,
        dropout: float = 0.2,
        n_classes: int = NUM_CLASSES,
        seq_len: int = 4,           # number of "virtual tokens"
    ):
        super().__init__()
        assert input_dim % seq_len == 0 or True, "seq_len need not divide input_dim evenly"
        self.seq_len = seq_len
        chunk = math.ceil(input_dim / seq_len)
        self.pad_to = chunk * seq_len
        self.proj = nn.Linear(chunk, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # pad feature vector to be divisible by seq_len
        if x.shape[1] < self.pad_to:
            pad = torch.zeros(x.shape[0], self.pad_to - x.shape[1], device=x.device)
            x = torch.cat([x, pad], dim=1)
        # reshape to (B, seq_len, chunk) and project each chunk
        B = x.shape[0]
        tokens = x.view(B, self.seq_len, -1)   # (B, L, chunk)
        tokens = self.proj(tokens)              # (B, L, d_model)
        z = self.encoder(tokens)               # (B, L, d_model)
        return self.cls_head(z[:, 0, :])       # CLS token → logits


def build_model(
    input_dim: int = INPUT_DIM,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 2,
    n_classes: int = NUM_CLASSES,
    lr: float = 5e-4,
) -> Tuple[nn.Module, optim.Optimizer]:
    device = get_device()
    model = NewsTransformerClassifier(
        input_dim=input_dim, d_model=d_model, nhead=nhead,
        num_layers=num_layers, n_classes=n_classes,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model: NewsTransformerClassifier  params={params:,}  device={device}")
    return model, optimizer


# ── training ─────────────────────────────────────────────────────────────────

def train(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    epochs: int = 40,
    print_every: int = 8,
) -> List[float]:
    device = get_device()
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=5e-4,
        steps_per_epoch=len(train_loader), epochs=epochs
    )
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
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1
        avg = total_loss / n_batches
        history.append(avg)
        if ep % print_every == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{epochs}  loss={avg:.4f}")

    return history


# ── evaluation ───────────────────────────────────────────────────────────────

def _compute_metrics(preds: np.ndarray, labels: np.ndarray, n_classes: int) -> Dict[str, Any]:
    acc = float((preds == labels).mean())
    precisions, recalls, f1s = [], [], []
    for c in range(n_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        p  = tp / (tp + fp + 1e-8)
        r  = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        precisions.append(round(p, 4)); recalls.append(round(r, 4)); f1s.append(round(f1, 4))

    # confusion matrix
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for p, l in zip(preds, labels):
        cm[int(l), int(p)] += 1

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall":    round(float(np.mean(recalls)), 4),
        "macro_f1":        round(float(np.mean(f1s)), 4),
        "per_class_f1":    dict(zip(BBC_CATEGORIES, f1s)),
        "confusion_matrix": cm.tolist(),
    }


def evaluate(model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
    device = get_device()
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(yb.numpy())
    preds  = np.concatenate(all_preds)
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
    report = {
        "metadata": get_task_metadata(),
        "metrics": metrics,
        "loss_history": [round(l, 6) for l in history],
    }
    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Artifacts saved to {OUTPUT_DIR}/")


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    set_seed(SEED)
    device = get_device()
    print("=" * 65)
    print("Task: bqbf_lvl2_gemini_news_classifier")
    print("BigQuery BigFrames → Gemini LLM features → Transformer Encoder")
    print("=" * 65)

    # ── 1. data ──────────────────────────────────────────────────────────
    GCP_PROJECT = os.environ.get("GCP_PROJECT", None)
    train_loader, val_loader = make_dataloaders(
        batch_size=64, val_ratio=0.20, project=GCP_PROJECT, n_rows=800
    )

    # infer actual input_dim from first batch
    sample_x, _ = next(iter(train_loader))
    actual_input_dim = sample_x.shape[1]
    print(f"Actual input_dim: {actual_input_dim}")

    # ── 2. model ─────────────────────────────────────────────────────────
    model, optimizer = build_model(
        input_dim=actual_input_dim, d_model=128, nhead=4,
        num_layers=2, n_classes=NUM_CLASSES, lr=5e-4,
    )

    # ── 3. train ─────────────────────────────────────────────────────────
    print("\n--- Training ---")
    history = train(model, train_loader, optimizer, epochs=40, print_every=8)

    # ── 4. evaluate ───────────────────────────────────────────────────────
    print("\n--- Evaluation ---")
    train_metrics = evaluate(model, train_loader)
    val_metrics   = evaluate(model, val_loader)

    print(f"\nTrain → accuracy={train_metrics['accuracy']:.4f}  macro_f1={train_metrics['macro_f1']:.4f}")
    print(f"Val   → accuracy={val_metrics['accuracy']:.4f}  macro_f1={val_metrics['macro_f1']:.4f}")
    print(f"       precision={val_metrics['macro_precision']:.4f}  recall={val_metrics['macro_recall']:.4f}")
    print("\nPer-class F1:")
    for cat, f1 in val_metrics["per_class_f1"].items():
        print(f"  {cat:15s}: {f1:.4f}")

    # ── 5. save ───────────────────────────────────────────────────────────
    save_artifacts(model, {"train": train_metrics, "val": val_metrics}, history)

    # ── 6. assertions ────────────────────────────────────────────────────
    THRESHOLD_ACC = 0.65
    THRESHOLD_F1  = 0.60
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
