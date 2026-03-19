#!/usr/bin/env python3
"""
Benchmark binary classifiers and leave-one-out ablations for submission-time
skill risk prediction.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Perceptron, RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from train_submission_risk_model import build_numeric_matrix, mixed_tokenizer


DEFAULT_INPUT = "risk_submission_dataset/submission_risk_binary.jsonl"
DEFAULT_OUTPUT_DIR = "risk_submission_benchmark"
RANDOM_STATE = 42

TEXT_COMPONENTS = [
    "name_text",
    "summary_text",
    "tags_text",
    "changelog_text",
    "file_paths_text",
    "primary_doc_text",
]

COMPONENT_MAX_FEATURES = {
    "name_text": 4000,
    "summary_text": 8000,
    "tags_text": 3000,
    "changelog_text": 5000,
    "file_paths_text": 5000,
    "primary_doc_text": 20000,
}

ABLATION_COMPONENTS = TEXT_COMPONENTS + ["structure"]


@dataclass
class ModelSpec:
    name: str
    estimator: Any
    representation: str
    family: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark binary submission-time risk models and ablations.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--max-features-scale", type=float, default=1.0, help="Scale factor applied to per-component max_features.")
    parser.add_argument("--svd-small", type=int, default=128)
    parser.add_argument("--svd-large", type=int, default=256)
    return parser.parse_args()


def iter_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_text_matrix(train_series: pd.Series, test_series: pd.Series, min_df: int, max_features: int) -> Tuple[sparse.csr_matrix, sparse.csr_matrix, int]:
    train_series = train_series.fillna("")
    test_series = test_series.fillna("")
    if train_series.str.len().sum() == 0:
        empty_train = sparse.csr_matrix((len(train_series), 0), dtype=np.float32)
        empty_test = sparse.csr_matrix((len(test_series), 0), dtype=np.float32)
        return empty_train, empty_test, 0

    vectorizer = TfidfVectorizer(
        tokenizer=mixed_tokenizer,
        lowercase=False,
        token_pattern=None,
        min_df=min_df,
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_series)
    X_test = vectorizer.transform(test_series)
    return X_train, X_test, len(vectorizer.vocabulary_)


def feature_sets() -> List[Tuple[str, List[str], bool]]:
    full_text = list(TEXT_COMPONENTS)
    sets: List[Tuple[str, List[str], bool]] = [("full_all", full_text, True)]
    for component in ABLATION_COMPONENTS:
        if component == "structure":
            sets.append(("drop_structure", full_text, False))
        else:
            sets.append(("drop_" + component.replace("_text", ""), [name for name in full_text if name != component], True))
    return sets


def combine_sparse_matrices(
    train_bank: Dict[str, Any],
    test_bank: Dict[str, Any],
    selected_text_components: List[str],
    include_structure: bool,
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    train_parts = [train_bank[name] for name in selected_text_components]
    test_parts = [test_bank[name] for name in selected_text_components]
    if include_structure:
        train_parts.append(train_bank["structure"])
        test_parts.append(test_bank["structure"])
    X_train = sparse.hstack(train_parts, format="csr") if train_parts else sparse.csr_matrix((train_bank["__row_count__"], 0))
    X_test = sparse.hstack(test_parts, format="csr") if test_parts else sparse.csr_matrix((test_bank["__row_count__"], 0))
    return X_train, X_test


def build_dense_view(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    n_components: int,
    standardize: bool,
) -> Tuple[np.ndarray, np.ndarray, int]:
    max_components = min(X_train.shape[0] - 1, X_train.shape[1] - 1, n_components)
    if max_components < 2:
        train_dense = X_train.toarray()
        test_dense = X_test.toarray()
        if standardize and train_dense.shape[1] > 0:
            scaler = StandardScaler()
            train_dense = scaler.fit_transform(train_dense)
            test_dense = scaler.transform(test_dense)
        return train_dense, test_dense, int(train_dense.shape[1])

    svd = TruncatedSVD(n_components=max_components, random_state=RANDOM_STATE)
    train_dense = svd.fit_transform(X_train)
    test_dense = svd.transform(X_test)
    if standardize:
        scaler = StandardScaler()
        train_dense = scaler.fit_transform(train_dense)
        test_dense = scaler.transform(test_dense)
    return train_dense, test_dense, int(train_dense.shape[1])


def get_model_specs() -> List[ModelSpec]:
    return [
        ModelSpec(
            name="logistic_regression_l2",
            estimator=LogisticRegression(C=1.0, max_iter=2000, solver="liblinear", class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="logistic_regression_l1",
            estimator=LogisticRegression(C=1.0, penalty="l1", max_iter=2000, solver="liblinear", class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="linear_svm_l2",
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="linear_svm_l1",
            estimator=LinearSVC(C=1.0, penalty="l1", loss="squared_hinge", dual=False, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="ridge_classifier",
            estimator=RidgeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="sgd_log_loss",
            estimator=SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=2000, tol=1e-3, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="sgd_modified_huber",
            estimator=SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=2000, tol=1e-3, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="sgd_hinge",
            estimator=SGDClassifier(loss="hinge", alpha=1e-5, max_iter=2000, tol=1e-3, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="sgd_pa1",
            estimator=SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0, max_iter=2000, tol=1e-3, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="sgd_pa2",
            estimator=SGDClassifier(loss="hinge", penalty=None, learning_rate="pa2", eta0=1.0, max_iter=2000, tol=1e-3, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="perceptron",
            estimator=Perceptron(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            representation="sparse",
            family="linear_sparse",
        ),
        ModelSpec(
            name="complement_nb",
            estimator=ComplementNB(alpha=1.0),
            representation="sparse_nonnegative",
            family="naive_bayes_sparse",
        ),
        ModelSpec(
            name="multinomial_nb",
            estimator=MultinomialNB(alpha=1.0),
            representation="sparse_nonnegative",
            family="naive_bayes_sparse",
        ),
        ModelSpec(
            name="bernoulli_nb",
            estimator=BernoulliNB(alpha=1.0, binarize=0.0),
            representation="sparse_binary",
            family="naive_bayes_sparse",
        ),
        ModelSpec(
            name="random_forest_svd256",
            estimator=RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE),
            representation="dense_svd_large",
            family="tree_dense",
        ),
        ModelSpec(
            name="extra_trees_svd256",
            estimator=ExtraTreesClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE),
            representation="dense_svd_large",
            family="tree_dense",
        ),
        ModelSpec(
            name="hist_gradient_boosting_svd256",
            estimator=HistGradientBoostingClassifier(max_depth=8, learning_rate=0.05, max_iter=300, random_state=RANDOM_STATE),
            representation="dense_svd_large",
            family="boosting_dense",
        ),
        ModelSpec(
            name="adaboost_svd128",
            estimator=AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=RANDOM_STATE),
            representation="dense_svd_small",
            family="boosting_dense",
        ),
        ModelSpec(
            name="knn_svd128_std",
            estimator=KNeighborsClassifier(n_neighbors=21, weights="distance"),
            representation="dense_svd_small_std",
            family="instance_dense",
        ),
        ModelSpec(
            name="mlp_svd128_std",
            estimator=MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, learning_rate_init=1e-3, max_iter=80, early_stopping=True, random_state=RANDOM_STATE),
            representation="dense_svd_small_std",
            family="neural_dense",
        ),
        ModelSpec(
            name="gaussian_nb_svd128_std",
            estimator=GaussianNB(),
            representation="dense_svd_small_std",
            family="naive_bayes_dense",
        ),
    ]


def get_scores(model: Any, X: Any) -> Optional[np.ndarray]:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if isinstance(proba, list):
            return np.asarray(proba)[:, 1]
        return proba[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    return None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: Optional[np.ndarray]) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    result: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    result["roc_auc"] = float(roc_auc_score(y_true, y_score)) if y_score is not None and len(np.unique(y_true)) > 1 else None
    return result


def make_representation_bank(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    svd_small: int,
    svd_large: int,
) -> Dict[str, Tuple[Any, Any, int]]:
    dense_small, dense_small_test, small_dim = build_dense_view(X_train, X_test, n_components=svd_small, standardize=False)
    dense_small_std, dense_small_std_test, small_std_dim = build_dense_view(X_train, X_test, n_components=svd_small, standardize=True)
    dense_large, dense_large_test, large_dim = build_dense_view(X_train, X_test, n_components=svd_large, standardize=False)
    bank = {
        "sparse": (X_train, X_test, int(X_train.shape[1])),
        "sparse_nonnegative": (X_train, X_test, int(X_train.shape[1])),
        "sparse_binary": ((X_train > 0).astype(np.float32), (X_test > 0).astype(np.float32), int(X_train.shape[1])),
        "dense_svd_small": (dense_small, dense_small_test, small_dim),
        "dense_svd_small_std": (dense_small_std, dense_small_std_test, small_std_dim),
        "dense_svd_large": (dense_large, dense_large_test, large_dim),
    }
    return bank


def summarize_ablation_delta(results: pd.DataFrame, baseline_model_name: str) -> pd.DataFrame:
    baseline_row = results[(results["feature_set"] == "full_all") & (results["model"] == baseline_model_name)]
    if baseline_row.empty:
        return pd.DataFrame()
    baseline_f1 = float(baseline_row.iloc[0]["f1"])
    subset = results[results["model"] == baseline_model_name][["feature_set", "f1", "roc_auc"]].copy()
    subset["f1_drop"] = baseline_f1 - subset["f1"]
    subset = subset.sort_values("f1_drop", ascending=False)
    return subset


def frame_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    rows = [[str(item) for item in row] for row in df.astype(object).values.tolist()]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, sep_line] + row_lines)


def write_report(
    output_dir: Path,
    summary: Dict[str, Any],
    full_all_leaderboard: pd.DataFrame,
    best_by_feature_set: pd.DataFrame,
    model_mean_scores: pd.DataFrame,
    ablation_delta: pd.DataFrame,
) -> None:
    lines: List[str] = []
    lines.append("# Submission Risk Benchmark Report")
    lines.append("")
    lines.append("## Dataset")
    lines.append("")
    lines.append(f"- Input: `{summary['input_path']}`")
    lines.append(f"- Dataset size: `{summary['dataset_size']}`")
    lines.append(f"- Train/Test: `{summary['train_size']}` / `{summary['test_size']}`")
    lines.append(f"- Positive rate: `{summary['positive_rate']:.4f}`")
    lines.append(f"- Text components: `{', '.join(summary['text_components'])}`")
    lines.append("")
    lines.append("## Model Coverage")
    lines.append("")
    lines.append(f"- Total models: `{len(summary['models'])}`")
    lines.append(f"- Feature sets: `{len(summary['feature_sets'])}`")
    lines.append(f"- Total experiments: `{len(summary['models']) * len(summary['feature_sets'])}`")
    lines.append("")
    lines.append("### Model Families")
    lines.append("")
    for family, count in model_mean_scores["family"].value_counts().sort_index().items():
        lines.append(f"- `{family}`: `{int(count)}` models")
    lines.append("")
    lines.append("## Full-Feature Leaderboard")
    lines.append("")
    lines.append(frame_to_markdown(full_all_leaderboard[["model", "family", "accuracy", "precision", "recall", "f1", "roc_auc"]].head(12).round(4)))
    lines.append("")
    lines.append("## Mean Performance Across All Ablations")
    lines.append("")
    lines.append(frame_to_markdown(model_mean_scores[["model", "family", "mean_f1", "mean_roc_auc"]].head(12).round(4)))
    lines.append("")
    lines.append("## Best Model Per Ablation")
    lines.append("")
    lines.append(frame_to_markdown(best_by_feature_set[["feature_set", "model", "family", "accuracy", "precision", "recall", "f1", "roc_auc"]].round(4)))
    lines.append("")
    if not ablation_delta.empty:
        baseline_model_name = str(full_all_leaderboard.iloc[0]["model"])
        lines.append(f"## Leave-One-Out Delta For `{baseline_model_name}`")
        lines.append("")
        lines.append(frame_to_markdown(ablation_delta.round(4)))
        lines.append("")
        lines.append("## Key Findings")
        lines.append("")
        top_model = full_all_leaderboard.iloc[0]
        worst_drop = ablation_delta.iloc[0]
        lines.append(
            f"- Best overall full-feature model is `{top_model['model']}` with `f1={top_model['f1']:.4f}` and `roc_auc={top_model['roc_auc']:.4f}`."
        )
        lines.append(
            f"- Largest leave-one-out degradation for that baseline comes from `{worst_drop['feature_set']}` with `f1_drop={worst_drop['f1_drop']:.4f}`."
        )
        helpful = ablation_delta[ablation_delta["f1_drop"] > 0]
        harmful = ablation_delta[ablation_delta["f1_drop"] < 0]
        if not helpful.empty:
            top_helpful = helpful.iloc[0]
            lines.append(
                f"- Most informative submission source appears to be `{top_helpful['feature_set']}` in reverse, since removing it causes the biggest loss."
            )
        if not harmful.empty:
            top_harmful = harmful.sort_values("f1_drop").iloc[0]
            lines.append(
                f"- `{top_harmful['feature_set']}` is slightly noisy for the baseline, because dropping it improved `f1` by `{abs(top_harmful['f1_drop']):.4f}`."
            )
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ns = parse_args()
    input_path = Path(ns.input)
    output_dir = Path(ns.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(iter_jsonl(input_path))
    if frame.empty:
        raise SystemExit("input dataset is empty")

    for field in TEXT_COMPONENTS:
        frame[field] = frame[field].fillna("") if field in frame.columns else ""

    train_df, test_df = train_test_split(
        frame,
        test_size=ns.test_size,
        random_state=RANDOM_STATE,
        stratify=frame["label"].astype(int),
    )
    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    train_bank: Dict[str, Any] = {"__row_count__": len(train_df)}
    test_bank: Dict[str, Any] = {"__row_count__": len(test_df)}
    component_vocab_sizes: Dict[str, int] = {}

    for field in TEXT_COMPONENTS:
        scaled_max_features = max(1000, int(COMPONENT_MAX_FEATURES[field] * ns.max_features_scale))
        X_train_text, X_test_text, vocab_size = build_text_matrix(
            train_df[field],
            test_df[field],
            min_df=ns.min_df,
            max_features=scaled_max_features,
        )
        train_bank[field] = X_train_text
        test_bank[field] = X_test_text
        component_vocab_sizes[field] = vocab_size

    X_train_num, scaler = build_numeric_matrix(train_df)
    X_test_num, _ = build_numeric_matrix(test_df, scaler=scaler)
    train_bank["structure"] = X_train_num
    test_bank["structure"] = X_test_num

    model_specs = get_model_specs()
    result_rows: List[Dict[str, Any]] = []

    for feature_set_name, text_fields, include_structure in feature_sets():
        X_train_sparse, X_test_sparse = combine_sparse_matrices(train_bank, test_bank, text_fields, include_structure)
        repr_bank = make_representation_bank(
            X_train_sparse,
            X_test_sparse,
            svd_small=ns.svd_small,
            svd_large=ns.svd_large,
        )
        for spec in model_specs:
            X_train_repr, X_test_repr, feature_dim = repr_bank[spec.representation]
            model = clone(spec.estimator)
            model.fit(X_train_repr, y_train)
            y_pred = model.predict(X_test_repr)
            y_score = get_scores(model, X_test_repr)
            metrics = compute_metrics(y_test, y_pred, y_score)
            result_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model": spec.name,
                    "family": spec.family,
                    "representation": spec.representation,
                    "feature_dim": feature_dim,
                    "text_components": " | ".join(text_fields),
                    "include_structure": include_structure,
                    **metrics,
                }
            )

    results = pd.DataFrame(result_rows).sort_values(["feature_set", "f1", "roc_auc", "precision"], ascending=[True, False, False, False])
    results.to_csv(output_dir / "benchmark_results.csv", index=False)

    best_by_feature_set = results.groupby("feature_set", as_index=False).first()
    best_by_feature_set.to_csv(output_dir / "benchmark_best_by_feature_set.csv", index=False)

    full_all_leaderboard = results[results["feature_set"] == "full_all"].sort_values(["f1", "roc_auc", "precision"], ascending=False)
    full_all_leaderboard.to_csv(output_dir / "benchmark_full_all_leaderboard.csv", index=False)

    model_mean_scores = (
        results.groupby(["model", "family"], as_index=False)
        .agg(mean_f1=("f1", "mean"), mean_roc_auc=("roc_auc", "mean"))
        .sort_values(["mean_f1", "mean_roc_auc"], ascending=False)
    )
    model_mean_scores.to_csv(output_dir / "benchmark_model_mean_scores.csv", index=False)

    baseline_model_name = str(full_all_leaderboard.iloc[0]["model"])
    ablation_delta = summarize_ablation_delta(results, baseline_model_name=baseline_model_name)
    if not ablation_delta.empty:
        ablation_delta.to_csv(output_dir / "benchmark_ablation_delta.csv", index=False)

    summary = {
        "input_path": str(input_path),
        "dataset_size": int(len(frame)),
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "positive_rate": float(frame["label"].mean()),
        "text_components": TEXT_COMPONENTS,
        "component_vocab_sizes": component_vocab_sizes,
        "models": [spec.name for spec in model_specs],
        "model_families": sorted({spec.family for spec in model_specs}),
        "feature_sets": [item[0] for item in feature_sets()],
        "svd_small": ns.svd_small,
        "svd_large": ns.svd_large,
        "best_full_all_model": baseline_model_name,
    }
    (output_dir / "benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_report(
        output_dir=output_dir,
        summary=summary,
        full_all_leaderboard=full_all_leaderboard,
        best_by_feature_set=best_by_feature_set,
        model_mean_scores=model_mean_scores,
        ablation_delta=ablation_delta,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nTop full_all models:")
    print(full_all_leaderboard.head(15).to_string(index=False))
    print("\nBest result for each ablation:")
    print(best_by_feature_set.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
