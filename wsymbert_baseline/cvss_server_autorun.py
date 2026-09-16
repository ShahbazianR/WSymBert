from __future__ import annotations
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Autonomous Linux runner for CVSS-BERT, SecureBERT and CVEDrill.

- Installs required Python packages automatically.
- Uses GPU automatically when CUDA is available.
- Runs without input()/prompts.
- Saves each completed experiment immediately to comparison_results.csv.
- Saves a checkpoint after every epoch.
- Resumes interrupted experiments from checkpoints.
- Skips method/metric combinations already present in the CSV.

Put final.csv beside this script, then:
    python3 cvss_server_autorun.py
"""

import sys
import subprocess

INSTALL_PACKAGES = [
    "numpy==1.26.4",
    "scipy==1.13.1",
    "pandas==2.2.3",
    "scikit-learn==1.5.2",
    "nltk==3.9.1",
    "tqdm==4.67.1",
    "transformers>=4.44,<5",
    "torch",
    "safetensors",
]

print("Installing/checking Python packages ...", flush=True)
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "--no-cache-dir", *INSTALL_PACKAGES]
)
print("Package setup finished.", flush=True)





import gc
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


@dataclass
class Config:
    data_path: str = "final.csv"
    results_csv: str = "comparison_results.csv"
    checkpoint_dir: str = "checkpoints"

    id_column: str = "ID"
    text_column: str = "text"
    all_metrics: Tuple[str, ...] = ("av", "ac", "pr", "ui", "s", "c", "i", "a")

    seed: int = 42
    train_ratio: float = 0.80
    valid_ratio: float = 0.10
    test_ratio: float = 0.10
    drop_duplicate_ids: bool = True
    drop_duplicate_texts: bool = True

    max_length: int = 128
    num_workers: int = 0
    use_mixed_precision: bool = True

    # CVSS-BERT paper model: BERT-small, 4 layers, H=512.
    cvss_bert_model_name: str = "google/bert_uncased_L-4_H-512_A-8"
    cvss_bert_frozen_epochs: int = 3
    cvss_bert_finetune_epochs: int = 3
    cvss_bert_head_lr: float = 1e-3
    cvss_bert_encoder_lr: float = 2e-5
    cvss_bert_batch_size: int = 16

    # SecureBERT encoder baseline.
    securebert_model_name: str = "ehsanaghaei/SecureBERT"
    securebert_epochs: int = 10
    securebert_lr: float = 1e-5
    securebert_batch_size: int = 8

    # CVEDrill: SecureBERT + Customized TF-IDF + oversampling.
    cvedrill_epochs: int = 10
    cvedrill_lr: float = 1e-5
    cvedrill_batch_size: int = 8
    cvedrill_threshold: float = 0.85
    cvedrill_oversample: bool = True

    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    def validate(self):
        if abs(self.train_ratio + self.valid_ratio + self.test_ratio - 1.0) > 1e-9:
            raise ValueError("Train/validation/test ratios must sum to 1.")
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_enabled(cfg: Config) -> bool:
    return bool(cfg.use_mixed_precision and DEVICE.type == "cuda")


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_base_dataframe(cfg: Config) -> pd.DataFrame:
    cfg.validate()
    path = Path(cfg.data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put final.csv beside the notebook/script "
            "or change cfg.data_path."
        )

    df = pd.read_csv(path)
    required = [cfg.id_column, cfg.text_column, *cfg.all_metrics]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    df[cfg.id_column] = df[cfg.id_column].astype(str).str.strip()
    df[cfg.text_column] = df[cfg.text_column].fillna("").astype(str).str.strip()

    for metric in cfg.all_metrics:
        df[metric] = df[metric].astype("string").str.strip().str.upper()

    df = df[df[cfg.text_column].str.len() > 0].copy()

    if cfg.drop_duplicate_ids:
        df = df.drop_duplicates(subset=[cfg.id_column], keep="first")
    if cfg.drop_duplicate_texts:
        df = df.drop_duplicates(subset=[cfg.text_column], keep="first")

    return df.reset_index(drop=True)


def prepare_metric_df(base_df: pd.DataFrame, metric: str, cfg: Config) -> pd.DataFrame:
    if metric not in cfg.all_metrics:
        raise ValueError(f"Unknown metric: {metric}")

    df = base_df[[cfg.id_column, cfg.text_column, metric]].copy()
    df = df.dropna(subset=[metric])
    df[metric] = df[metric].astype(str).str.strip().str.upper()
    df = df[(df[metric] != "") & (df[metric] != "<NA>")].reset_index(drop=True)

    if df[metric].nunique() < 2:
        raise ValueError(f"{metric} has fewer than two classes.")
    return df


def _can_stratify(labels: pd.Series, test_size: float) -> bool:
    counts = labels.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return False
    return bool((counts * test_size >= 1).all() and (counts * (1 - test_size) >= 1).all())


def fixed_split(metric_df: pd.DataFrame, metric: str, cfg: Config):
    # Deterministic split: regenerating it with the same data + seed produces the same rows.
    stratify1 = metric_df[metric] if _can_stratify(metric_df[metric], cfg.test_ratio) else None

    train_valid, test_df = train_test_split(
        metric_df,
        test_size=cfg.test_ratio,
        random_state=cfg.seed,
        shuffle=True,
        stratify=stratify1,
    )

    relative_valid = cfg.valid_ratio / (cfg.train_ratio + cfg.valid_ratio)
    stratify2 = train_valid[metric] if _can_stratify(train_valid[metric], relative_valid) else None

    train_df, valid_df = train_test_split(
        train_valid,
        test_size=relative_valid,
        random_state=cfg.seed,
        shuffle=True,
        stratify=stratify2,
    )

    return (
        train_df.reset_index(drop=True),
        valid_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def fit_label_encoder(train_df: pd.DataFrame, metric: str) -> LabelEncoder:
    le = LabelEncoder()
    le.fit(train_df[metric].astype(str))
    return le


def encode_labels(df: pd.DataFrame, metric: str, le: LabelEncoder) -> np.ndarray:
    unknown = set(df[metric].astype(str)) - set(le.classes_)
    if unknown:
        raise ValueError(f"Unknown labels in split: {sorted(unknown)}")
    return le.transform(df[metric].astype(str)).astype(np.int64)


def random_oversample(train_df: pd.DataFrame, metric: str, seed: int) -> pd.DataFrame:
    counts = train_df[metric].value_counts()
    max_count = int(counts.max())
    parts = []

    for _, group in train_df.groupby(metric, sort=True):
        parts.append(
            group.sample(
                n=max_count,
                replace=len(group) < max_count,
                random_state=seed,
            )
        )

    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


class CustomizedTFIDF:
    """
    Reimplementation of the CVEDrill customized TF-IDF idea:
    signature words are selected from minority classes and converted to
    a class-sized vector. The paper does not expose the original source
    code, so this is a paper-faithful reimplementation rather than a
    line-by-line copy.
    """
    def __init__(self, threshold: float = 0.85):
        self.threshold = float(threshold)
        self.stemmer = PorterStemmer()
        self.stop_words = set(ENGLISH_STOP_WORDS)
        self.num_classes: Optional[int] = None
        self.majority_class: Optional[int] = None
        self.minority_classes = []
        self.signature_vectors = {}

    def clean_tokens(self, text: str):
        raw = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", str(text).lower())
        out = []
        for token in raw:
            token = token.strip("-")
            if not token or token in self.stop_words:
                continue
            stem = self.stemmer.stem(token)
            if len(stem) > 1:
                out.append(stem)
        return out

    def fit(self, texts, labels):
        labels = np.asarray(labels, dtype=np.int64)
        classes = sorted(np.unique(labels).tolist())
        self.num_classes = len(classes)

        counts = Counter(labels.tolist())
        self.majority_class = max(counts, key=counts.get)
        self.minority_classes = [c for c in classes if c != self.majority_class]

        cleaned = [" ".join(self.clean_tokens(t)) for t in tqdm(texts, desc="CVEDrill TF-IDF: cleaning")]

        vocab = set()
        for text, label in zip(cleaned, labels):
            if int(label) in self.minority_classes:
                vocab.update(text.split())

        if not vocab:
            raise ValueError("No minority-class vocabulary found for CVEDrill.")

        class_docs = []
        for c in classes:
            class_docs.append(
                " ".join(text for text, label in zip(cleaned, labels) if int(label) == int(c))
            )

        vectorizer = TfidfVectorizer(
            vocabulary=sorted(vocab),
            tokenizer=str.split,
            preprocessor=None,
            token_pattern=None,
            lowercase=False,
            norm=None,
            use_idf=True,
            smooth_idf=True,
        )
        matrix = vectorizer.fit_transform(class_docs).toarray()
        terms = vectorizer.get_feature_names_out()

        signatures = {}
        eps = 1e-12

        for term_idx, term in enumerate(terms):
            scores = matrix[:, term_idx].astype(np.float32)
            maximum = float(scores.max())
            if maximum <= 0:
                continue

            normalized = scores / (maximum + eps)
            best_pos = int(np.argmax(normalized))
            best_class = int(classes[best_pos])
            others = np.delete(normalized, best_pos)

            if (
                best_class in self.minority_classes
                and normalized[best_pos] > self.threshold
                and np.all(others < (1.0 - self.threshold))
            ):
                signatures[str(term)] = normalized.astype(np.float32)

        self.signature_vectors = signatures
        print(f"CVEDrill signature words: {len(signatures)}")
        return self

    def transform_one(self, text: str) -> np.ndarray:
        if self.num_classes is None:
            raise RuntimeError("TF-IDF builder is not fitted.")

        counts = Counter(self.clean_tokens(text))
        vectors, weights = [], []

        for token, count in counts.items():
            vec = self.signature_vectors.get(token)
            if vec is not None:
                vectors.append(vec)
                weights.append(float(count))

        if not vectors:
            return np.zeros(self.num_classes, dtype=np.float32)

        return np.average(
            np.vstack(vectors),
            axis=0,
            weights=np.asarray(weights, dtype=np.float32),
        ).astype(np.float32)

    def transform(self, texts):
        return np.vstack([
            self.transform_one(t)
            for t in tqdm(texts, desc="CVEDrill TF-IDF: vectors")
        ])


class CVEDataset(Dataset):
    def __init__(self, texts, labels, tfidf_vectors=None):
        self.texts = list(texts)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.tfidf_vectors = None if tfidf_vectors is None else np.asarray(tfidf_vectors, dtype=np.float32)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        item = {
            "text": self.texts[idx],
            "label": int(self.labels[idx]),
        }
        if self.tfidf_vectors is not None:
            item["tfidf"] = self.tfidf_vectors[idx]
        return item


def build_collate(tokenizer, cfg: Config):
    def collate(batch):
        encoded = tokenizer(
            [x["text"] for x in batch],
            padding=True,
            truncation=True,
            max_length=cfg.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        if "tfidf" in batch[0]:
            encoded["tfidf_vectors"] = torch.tensor(
                np.stack([x["tfidf"] for x in batch]),
                dtype=torch.float32,
            )
        return encoded
    return collate


def make_loader(dataset, tokenizer, batch_size, shuffle, cfg):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=build_collate(tokenizer, cfg),
        drop_last=False,
    )


class TextClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True

    def forward(self, input_ids, attention_mask, token_type_ids=None, tfidf_vectors=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        cls = out.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls))


class CVEDrillClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.pooler = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(0.1))
        self.neural_head = nn.Linear(hidden, num_labels)
        self.final_head = nn.Linear(num_labels * 2, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None, tfidf_vectors=None):
        if tfidf_vectors is None:
            raise ValueError("CVEDrill requires tfidf_vectors.")
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        cls = out.last_hidden_state[:, 0, :]
        neural_logits = self.neural_head(self.pooler(cls))
        fused = torch.cat([neural_logits, tfidf_vectors], dim=1)
        return self.final_head(fused)


def move_batch(batch):
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(DEVICE, non_blocking=True)
        else:
            out[key] = value
    return out


def forward_batch(model, batch):
    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        token_type_ids=batch.get("token_type_ids"),
        tfidf_vectors=batch.get("tfidf_vectors"),
    )


def checkpoint_path(method: str, metric: str, cfg: Config) -> Path:
    return Path(cfg.checkpoint_dir) / f"{method}__{metric}.pt"


def save_checkpoint(path: Path, model, optimizer, phase: str, phase_index: int, epoch: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "phase": phase,
            "phase_index": int(phase_index),
            "epoch": int(epoch),
        },
        temp,
    )
    os.replace(temp, path)


def load_checkpoint_if_any(path: Path, model):
    if not path.exists():
        return None
    data = torch.load(path, map_location=DEVICE)
    model.load_state_dict(data["model_state"])
    print(
        f"RESUME checkpoint: phase={data.get('phase')} "
        f"epoch={data.get('epoch')} from {path}"
    )
    return data


def train_epoch(model, loader, optimizer, cfg: Config, desc: str):
    model.train()
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled(cfg)) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=amp_enabled(cfg))
    running = 0.0

    progress = tqdm(loader, desc=desc)
    for step, batch in enumerate(progress, start=1):
        batch = move_batch(batch)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=amp_enabled(cfg),
        ):
            logits = forward_batch(model, batch)
            loss = criterion(logits, batch["labels"])

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            cfg.max_grad_norm,
        )
        scaler.step(optimizer)
        scaler.update()

        running += float(loss.detach().cpu())
        progress.set_postfix(loss=running / step)

    return running / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []

    for batch in tqdm(loader, desc="Test"):
        batch = move_batch(batch)
        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda"),
        ):
            logits = forward_batch(model, batch)

        pred = torch.argmax(logits, dim=1)
        y_true.extend(batch["labels"].detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(p),
        "Recall": float(r),
        "F1": float(f1),
    }


def build_experiment(method: str, metric: str, cfg: Config, base_df: pd.DataFrame):
    metric_df = prepare_metric_df(base_df, metric, cfg)
    train_df, valid_df, test_df = fixed_split(metric_df, metric, cfg)

    le = fit_label_encoder(train_df, metric)
    num_labels = len(le.classes_)

    effective_train = train_df.copy()
    tfidf_builder = None

    if method == "cvedrill":
        tfidf_builder = CustomizedTFIDF(cfg.cvedrill_threshold).fit(
            train_df[cfg.text_column].tolist(),
            encode_labels(train_df, metric, le),
        )
        if cfg.cvedrill_oversample:
            effective_train = random_oversample(train_df, metric, cfg.seed)

    if method == "cvss_bert":
        model_name = cfg.cvss_bert_model_name
        batch_size = cfg.cvss_bert_batch_size
    elif method in {"securebert", "cvedrill"}:
        model_name = cfg.securebert_model_name
        batch_size = (
            cfg.securebert_batch_size if method == "securebert"
            else cfg.cvedrill_batch_size
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    y_train = encode_labels(effective_train, metric, le)
    y_valid = encode_labels(valid_df, metric, le)
    y_test = encode_labels(test_df, metric, le)

    train_tfidf = valid_tfidf = test_tfidf = None
    if method == "cvedrill":
        train_tfidf = tfidf_builder.transform(effective_train[cfg.text_column].tolist())
        valid_tfidf = tfidf_builder.transform(valid_df[cfg.text_column].tolist())
        test_tfidf = tfidf_builder.transform(test_df[cfg.text_column].tolist())

    train_ds = CVEDataset(effective_train[cfg.text_column].tolist(), y_train, train_tfidf)
    valid_ds = CVEDataset(valid_df[cfg.text_column].tolist(), y_valid, valid_tfidf)
    test_ds = CVEDataset(test_df[cfg.text_column].tolist(), y_test, test_tfidf)

    train_loader = make_loader(train_ds, tokenizer, batch_size, True, cfg)
    valid_loader = make_loader(valid_ds, tokenizer, batch_size, False, cfg)
    test_loader = make_loader(test_ds, tokenizer, batch_size, False, cfg)

    if method == "cvedrill":
        model = CVEDrillClassifier(model_name, num_labels)
    else:
        model = TextClassifier(model_name, num_labels)

    model = model.to(DEVICE)

    return model, train_loader, valid_loader, test_loader, {
        "train_n": len(train_df),
        "valid_n": len(valid_df),
        "test_n": len(test_df),
        "classes": "|".join(map(str, le.classes_)),
    }


def train_cvss_bert(model, train_loader, metric: str, cfg: Config):
    path = checkpoint_path("cvss_bert", metric, cfg)
    ckpt = load_checkpoint_if_any(path, model)

    phases = [
        ("frozen", cfg.cvss_bert_frozen_epochs, cfg.cvss_bert_head_lr),
        ("finetune", cfg.cvss_bert_finetune_epochs, cfg.cvss_bert_encoder_lr),
    ]

    saved_phase_idx = -1 if ckpt is None else int(ckpt["phase_index"])
    saved_epoch = 0 if ckpt is None else int(ckpt["epoch"])

    for phase_idx, (phase_name, epochs, lr) in enumerate(phases):
        if phase_name == "frozen":
            model.freeze_encoder()
        else:
            model.unfreeze_encoder()

        if phase_idx < saved_phase_idx:
            continue

        start_epoch = 1
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=cfg.weight_decay,
        )

        if ckpt is not None and phase_idx == saved_phase_idx:
            start_epoch = saved_epoch + 1
            if start_epoch <= epochs:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state"])
                except Exception:
                    print("Optimizer state could not be restored; model state was restored.")

        if start_epoch > epochs:
            continue

        for epoch in range(start_epoch, epochs + 1):
            loss = train_epoch(
                model,
                train_loader,
                optimizer,
                cfg,
                f"CVSS-BERT {metric} | {phase_name} | {epoch}/{epochs}",
            )
            print(f"loss={loss:.6f}")
            save_checkpoint(path, model, optimizer, phase_name, phase_idx, epoch)

        # Important: only the model state is carried across phases.
        ckpt = None


def train_single_phase(method: str, model, train_loader, metric: str, epochs: int, lr: float, cfg: Config):
    path = checkpoint_path(method, metric, cfg)
    ckpt = load_checkpoint_if_any(path, model)

    optimizer_name = torch.optim.Adam if method in {"securebert", "cvedrill"} else torch.optim.AdamW
    optimizer = optimizer_name(
        model.parameters(),
        lr=lr,
        **({"weight_decay": cfg.weight_decay} if optimizer_name is torch.optim.AdamW else {}),
    )

    start_epoch = 1
    if ckpt is not None:
        start_epoch = int(ckpt["epoch"]) + 1
        if start_epoch <= epochs:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception:
                print("Optimizer state could not be restored; model state was restored.")

    if start_epoch > epochs:
        print(f"{method}/{metric}: training already completed in checkpoint; evaluating.")
        return

    for epoch in range(start_epoch, epochs + 1):
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            cfg,
            f"{method} {metric} | {epoch}/{epochs}",
        )
        print(f"loss={loss:.6f}")
        save_checkpoint(path, model, optimizer, "train", 0, epoch)


RESULT_COLUMNS = [
    "Method",
    "Metric",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Seed",
    "Train_N",
    "Validation_N",
    "Test_N",
    "Classes",
]


def read_results(cfg: Config) -> pd.DataFrame:
    path = Path(cfg.results_csv)
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    df = pd.read_csv(path)
    for col in RESULT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[RESULT_COLUMNS]


def result_exists(method: str, metric: str, cfg: Config) -> bool:
    df = read_results(cfg)
    if df.empty:
        return False
    mask = (
        df["Method"].astype(str).eq(method)
        & df["Metric"].astype(str).eq(metric)
        & pd.to_numeric(df["Seed"], errors="coerce").eq(cfg.seed)
    )
    return bool(mask.any())


def atomic_append_result(row: dict, cfg: Config):
    path = Path(cfg.results_csv)
    existing = read_results(cfg)

    # Replace any old row for the same method/metric/seed.
    if not existing.empty:
        keep = ~(
            existing["Method"].astype(str).eq(str(row["Method"]))
            & existing["Metric"].astype(str).eq(str(row["Metric"]))
            & pd.to_numeric(existing["Seed"], errors="coerce").eq(int(row["Seed"]))
        )
        existing = existing[keep]

    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    updated = updated[RESULT_COLUMNS]
    temp = path.with_suffix(path.suffix + ".tmp")
    updated.to_csv(temp, index=False)
    os.replace(temp, path)
    print(f"Saved result -> {path}")


def run_and_save(method: str, metric: str, cfg: Config, base_df: Optional[pd.DataFrame] = None):
    cfg.validate()
    set_seed(cfg.seed)

    if result_exists(method, metric, cfg):
        print(f"SKIP: {method}/{metric} already exists in {cfg.results_csv}")
        existing = read_results(cfg)
        mask = (
            existing["Method"].astype(str).eq(method)
            & existing["Metric"].astype(str).eq(metric)
            & pd.to_numeric(existing["Seed"], errors="coerce").eq(cfg.seed)
        )
        return existing.loc[mask].copy()

    if base_df is None:
        base_df = load_base_dataframe(cfg)

    print("\n" + "=" * 90)
    print(f"RUN: {method} | target={metric} | device={DEVICE}")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 90)

    model, train_loader, valid_loader, test_loader, meta = build_experiment(
        method, metric, cfg, base_df
    )

    if method == "cvss_bert":
        train_cvss_bert(model, train_loader, metric, cfg)
    elif method == "securebert":
        train_single_phase(
            "securebert",
            model,
            train_loader,
            metric,
            cfg.securebert_epochs,
            cfg.securebert_lr,
            cfg,
        )
    elif method == "cvedrill":
        train_single_phase(
            "cvedrill",
            model,
            train_loader,
            metric,
            cfg.cvedrill_epochs,
            cfg.cvedrill_lr,
            cfg,
        )
    else:
        raise ValueError(method)

    scores = evaluate(model, test_loader)

    row = {
        "Method": method,
        "Metric": metric,
        **scores,
        "Seed": cfg.seed,
        "Train_N": meta["train_n"],
        "Validation_N": meta["valid_n"],
        "Test_N": meta["test_n"],
        "Classes": meta["classes"],
    }
    atomic_append_result(row, cfg)

    # Once final result is safely stored in CSV, checkpoint is no longer needed.
    cp = checkpoint_path(method, metric, cfg)
    if cp.exists():
        cp.unlink()

    print(pd.DataFrame([row]).to_string(index=False))

    del model, train_loader, valid_loader, test_loader
    clear_memory()
    return pd.DataFrame([row])


def show_results(cfg: Config):
    df = read_results(cfg)
    if df.empty:
        print("No results yet.")
        return df
    return df.sort_values(["Metric", "F1"], ascending=[True, False]).reset_index(drop=True)



# =============================================================================
# SERVER CONFIGURATION
# =============================================================================

CFG = Config(
    data_path="final.csv",
    results_csv="comparison_results.csv",
    checkpoint_dir="checkpoints",

    seed=42,
    train_ratio=0.80,
    valid_ratio=0.10,
    test_ratio=0.10,

    max_length=128,
    use_mixed_precision=True,

    cvss_bert_batch_size=16,
    securebert_batch_size=8,
    cvedrill_batch_size=8,
    cvedrill_threshold=0.85,
    cvedrill_oversample=True,
)

# All eight CVSS Base metrics.
TARGET_METRICS = ["av", "ac", "pr", "ui", "s", "c", "i", "a"]

# All three implementations.
# For only the two direct published CVSS systems use:
# METHODS = ["cvss_bert", "cvedrill"]
METHODS = ["cvss_bert", "securebert", "cvedrill"]

# Set True if you want the Linux server run to stop when CUDA is unavailable.
REQUIRE_CUDA = True

ERROR_LOG = Path("errors.log")


def log_error(method, metric, exc):
    import traceback
    text = (
        f"\n{'='*80}\n"
        f"FAILED: {method}/{metric}\n"
        f"{type(exc).__name__}: {exc}\n"
        f"{traceback.format_exc()}\n"
    )
    with ERROR_LOG.open("a", encoding="utf-8") as f:
        f.write(text)
    print(text, flush=True)


def main():
    CFG.validate()

    print("\nEnvironment:", flush=True)
    print("Python:", sys.version, flush=True)
    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        print("PyTorch CUDA:", torch.version.cuda, flush=True)
    elif REQUIRE_CUDA:
        raise RuntimeError(
            "CUDA is not available. REQUIRE_CUDA=True, so training is stopped "
            "instead of silently running on CPU."
        )

    base_df = load_base_dataframe(CFG)
    print("Dataset rows after cleaning:", len(base_df), flush=True)

    for metric in TARGET_METRICS:
        for method in METHODS:
            try:
                if result_exists(method, metric, CFG):
                    print(f"SKIP completed: {method}/{metric}", flush=True)
                    continue

                run_and_save(method, metric, CFG, base_df)

            except KeyboardInterrupt:
                print("Interrupted by user. Checkpoint is preserved.", flush=True)
                raise
            except Exception as exc:
                # No question/prompt: log and continue with next combination.
                log_error(method, metric, exc)
                clear_memory()
                continue

    print("\nFinished all available runs.", flush=True)
    print(f"Results: {CFG.results_csv}", flush=True)
    print(show_results(CFG).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
