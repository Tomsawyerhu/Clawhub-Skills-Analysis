#!/usr/bin/env python3
"""
Train a submission-time binary risk classifier from the larger binary dataset.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MaxAbsScaler


DEFAULT_INPUT = "risk_submission_dataset/submission_risk_binary.jsonl"
DEFAULT_OUTPUT_DIR = "risk_submission_model"
RANDOM_STATE = 42

EN_TOKEN_RE = re.compile(r"[a-z][a-z0-9_+\-]{1,}", re.IGNORECASE)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

NUMERIC_COLUMNS = [
    "has_primary_doc",
    "has_text_content",
    "has_code_files",
    "has_examples",
    "file_count",
    "content_file_count",
    "content_coverage",
    "file_manifest_count",
    "directory_count",
    "script_file_count",
    "max_path_depth",
    "primary_doc_chars",
    "title_chars",
    "summary_chars",
    "submission_text_chars",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train submission-time skill risk classifier.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--max-features", type=int, default=40000)
    parser.add_argument("--c", type=float, default=1.0, help="Inverse regularization strength for LogisticRegression.")
    parser.add_argument(
        "--class-weight",
        default="balanced",
        choices=["balanced", "none"],
        help="Class weighting for LogisticRegression. Use 'balanced' for the larger imbalanced dataset.",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mixed_tokenizer(text: str) -> list[str]:
    text = (text or "").lower()
    tokens = EN_TOKEN_RE.findall(text)
    cjk_chars = [ch for ch in text if CJK_RE.match(ch)]
    for n in (2, 3):
        tokens.extend("".join(cjk_chars[i : i + n]) for i in range(max(0, len(cjk_chars) - n + 1)))
    return tokens


def build_numeric_matrix(frame: pd.DataFrame, scaler: Optional[MaxAbsScaler] = None) -> Tuple[sparse.csr_matrix, MaxAbsScaler]:
    numeric = frame[NUMERIC_COLUMNS].copy()
    for column in ["has_primary_doc", "has_text_content", "has_code_files", "has_examples"]:
        numeric[column] = numeric[column].astype(int)
    numeric = numeric.fillna(0.0).astype(float)
    matrix = sparse.csr_matrix(numeric.to_numpy(dtype=np.float32))
    if scaler is None:
        scaler = MaxAbsScaler()
        matrix = scaler.fit_transform(matrix)
    else:
        matrix = scaler.transform(matrix)
    return matrix, scaler


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics = {
        "eval_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    return metrics


def main() -> int:
    ns = parse_args()
    input_path = Path(ns.input)
    output_dir = Path(ns.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(iter_jsonl(input_path))
    if frame.empty:
        raise SystemExit("input dataset is empty")

    frame["submission_text"] = frame["submission_text"].fillna("")
    X_train, X_test, y_train, y_test, train_meta, test_meta = train_test_split(
        frame,
        frame["label"].astype(int),
        frame[["slug", "risk_label", "remaining_reason_codes", "label_text"]],
        test_size=ns.test_size,
        random_state=RANDOM_STATE,
        stratify=frame["label"].astype(int),
    )

    vectorizer = TfidfVectorizer(
        tokenizer=mixed_tokenizer,
        lowercase=False,
        token_pattern=None,
        min_df=ns.min_df,
        max_features=ns.max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_text = vectorizer.fit_transform(X_train["submission_text"])
    X_test_text = vectorizer.transform(X_test["submission_text"])

    X_train_num, scaler = build_numeric_matrix(X_train)
    X_test_num, _ = build_numeric_matrix(X_test, scaler=scaler)

    X_train_all = sparse.hstack([X_train_text, X_train_num], format="csr")
    X_test_all = sparse.hstack([X_test_text, X_test_num], format="csr")

    model = LogisticRegression(
        C=ns.c,
        max_iter=2000,
        solver="liblinear",
        class_weight=None if ns.class_weight == "none" else ns.class_weight,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_all, y_train)

    y_pred = model.predict(X_test_all)
    y_prob = model.predict_proba(X_test_all)[:, 1]
    metrics = compute_metrics(y_test.to_numpy(), y_pred, y_prob)

    predictions = test_meta.copy()
    predictions["prediction"] = y_pred
    predictions["prob_positive"] = y_prob
    predictions["gold"] = y_test.to_numpy()
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    artifact = {
        "model": model,
        "vectorizer": vectorizer,
        "numeric_scaler": scaler,
        "numeric_columns": NUMERIC_COLUMNS,
    }
    with (output_dir / "model.pkl").open("wb") as handle:
        pickle.dump(artifact, handle)

    summary = {
        "input_path": str(input_path),
        "dataset_size": int(len(frame)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "positive_rate": float(frame["label"].mean()),
        "negative_rate": float(1.0 - frame["label"].mean()),
        "class_weight": None if ns.class_weight == "none" else ns.class_weight,
        "tfidf_vocab_size": int(len(vectorizer.vocabulary_)),
        "numeric_feature_count": len(NUMERIC_COLUMNS),
        "metrics": metrics,
    }
    (output_dir / "evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
