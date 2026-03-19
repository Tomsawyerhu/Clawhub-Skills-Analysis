#!/usr/bin/env python3
"""
Filter low-quality ClawHub skills and cluster higher-quality skills by language.

Pipeline:
1. Load normalized skill records from JSONL.
2. Build concise function-oriented text fields, excluding long template-heavy docs.
3. Filter out low-quality / incomplete skills with transparent heuristics.
4. Split remaining skills into Chinese and English subsets.
5. Remove language-specific template words and run elbow + silhouette KMeans per language.
6. Save filtered dataset, summaries, tables, and publication-style figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

CACHE_ROOT = Path(tempfile.gettempdir()) / "clawhub_quality_cluster_cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


DEFAULT_INPUT = "data/clawhub_all_normalized.jsonl"
DEFAULT_OUTPUT_DIR = "quality_clustered"
RANDOM_STATE = 42

EN_TEMPLATE_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from",
    "how", "if", "in", "into", "is", "it", "its", "of", "on", "onto", "or", "that",
    "the", "their", "them", "then", "there", "these", "this", "those", "to", "toward",
    "towards", "under", "until", "up", "upon", "via", "what", "when", "where", "which",
    "who", "why", "with", "within", "without", "you", "your", "yours", "yourself",
    "yourselves", "we", "our", "ours", "ourselves", "i", "me", "my", "mine", "myself",
    "he", "him", "his", "himself", "she", "her", "hers", "herself", "they", "their",
    "theirs", "themselves", "itself", "here", "there", "before", "after", "above",
    "below", "between", "through", "during", "over", "under", "again", "further",
    "once", "no", "not", "nor", "so", "than", "too", "very", "can", "could", "may",
    "might", "must", "shall", "should", "will", "would", "do", "does", "did", "doing",
    "done", "have", "has", "had", "having",
}

ZH_TEMPLATE_STOPWORDS = {
    "用户", "使用", "技能", "助手", "帮助", "支持", "提供", "用于", "可以", "能够",
    "实现", "完成", "进行", "通过", "相关", "内容", "功能", "工具", "处理", "信息",
    "平台", "系统", "服务", "工作", "任务", "方式", "快速", "高效", "自动", "自动化",
    "智能", "配置", "说明", "流程", "能力", "操作", "应用", "调用", "默认", "通用",
    "本技", "本技能", "指南",
}


@dataclass
class Config:
    input_path: Path
    output_dir: Path
    cluster_count: int
    cluster_min_k: int
    cluster_max_k: int
    cluster_features: int
    cluster_min_df: int
    sample_per_cluster_scatter: int


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Filter low-quality skills and cluster higher-quality ClawHub skills by language."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cluster-count", type=int, default=10)
    parser.add_argument("--cluster-min-k", type=int, default=4)
    parser.add_argument("--cluster-max-k", type=int, default=14)
    parser.add_argument("--cluster-features", type=int, default=5000)
    parser.add_argument("--cluster-min-df", type=int, default=5)
    parser.add_argument("--sample-per-cluster-scatter", type=int, default=250)
    ns = parser.parse_args()
    cluster_min_k = max(3, ns.cluster_min_k)
    cluster_max_k = max(cluster_min_k + 1, ns.cluster_max_k)
    return Config(
        input_path=Path(ns.input),
        output_dir=Path(ns.output_dir),
        cluster_count=max(4, ns.cluster_count),
        cluster_min_k=cluster_min_k,
        cluster_max_k=cluster_max_k,
        cluster_features=max(1000, ns.cluster_features),
        cluster_min_df=max(2, ns.cluster_min_df),
        sample_per_cluster_scatter=max(50, ns.sample_per_cluster_scatter),
    )


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    tables = output_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return {"root": output_dir, "figures": figures, "tables": tables}


def configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.family"] = [
        "PingFang HK",
        "Hiragino Sans GB",
        "Heiti TC",
        "Songti SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def ms_to_datetime(value: Any) -> pd.Timestamp:
    if value is None or value == "":
        return pd.NaT
    try:
        return pd.to_datetime(float(value), unit="ms", utc=False)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def extract_tag_values(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, dict):
        return [safe_text(key) for key in raw_tags.keys()]
    if isinstance(raw_tags, list):
        return [safe_text(item) for item in raw_tags]
    return []


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_function_text(normalized: dict[str, Any]) -> str:
    metadata = normalized.get("metadata") or {}
    content = normalized.get("content") or {}
    tags = extract_tag_values(metadata.get("tags") or content.get("tags"))
    parts = [
        safe_text(metadata.get("display_name")),
        safe_text(content.get("title")),
        safe_text(metadata.get("summary")),
        safe_text(content.get("summary")),
        " ".join(tags),
    ]
    return normalize_space("\n".join(part for part in parts if part))


def extract_quality_features(normalized: dict[str, Any]) -> dict[str, Any]:
    identity = normalized.get("identity") or {}
    metadata = normalized.get("metadata") or {}
    stats = metadata.get("stats") or {}
    content = normalized.get("content") or {}
    effectiveness = normalized.get("effectiveness") or {}
    primary_doc = content.get("primary_doc") or {}
    created_at = metadata.get("created_at")
    updated_at = metadata.get("updated_at")

    display_name = safe_text(metadata.get("display_name") or content.get("title"))
    summary = safe_text(metadata.get("summary") or content.get("summary"))
    function_text = build_function_text(normalized)
    signal_token_count = len(set(english_analyzer(function_text) + chinese_analyzer(function_text)))
    tags = extract_tag_values(metadata.get("tags") or content.get("tags"))
    comments = content.get("comment_bodies") or []

    return {
        "slug": identity.get("slug"),
        "owner_handle": identity.get("owner_handle"),
        "display_name": display_name,
        "summary": summary,
        "function_text": function_text,
        "function_text_chars": len(function_text),
        "signal_token_count": signal_token_count,
        "created_at": created_at,
        "updated_at": updated_at,
        "title_chars": len(display_name.strip()),
        "summary_chars": len(summary.strip()),
        "has_primary_doc": bool(content.get("has_primary_doc")),
        "has_text_content": bool(content.get("has_any_text_content")),
        "has_code_files": bool(content.get("has_code_files")),
        "has_examples": bool(content.get("has_examples")),
        "primary_doc_chars": len(safe_text(primary_doc.get("content"))),
        "primary_doc_path": primary_doc.get("path"),
        "file_count": int(effectiveness.get("file_count") or 0),
        "content_file_count": int(effectiveness.get("content_file_count") or 0),
        "content_coverage": float(effectiveness.get("content_coverage") or 0.0),
        "downloads": float(stats.get("downloads") or 0),
        "stars": float(stats.get("stars") or 0),
        "comments": float(stats.get("comments") or 0),
        "versions": float(stats.get("versions") or 0),
        "tag_count": len(tags),
        "tags_joined": " | ".join(tags),
        "comment_count_extracted": len(comments),
    }


def score_quality(row: pd.Series) -> tuple[int, list[str]]:
    reasons: list[str] = []
    score = 0

    if row["title_chars"] >= 4:
        score += 1
    else:
        reasons.append("missing_or_short_title")

    if row["summary_chars"] >= 20:
        score += 1
    else:
        reasons.append("missing_or_short_summary")

    if row["function_text_chars"] >= 40:
        score += 1
    else:
        reasons.append("too_little_function_text")

    if row["signal_token_count"] >= 5:
        score += 1
    else:
        reasons.append("too_few_signal_tokens")

    if row["tag_count"] >= 1:
        score += 1
    else:
        reasons.append("no_tags")

    if row["file_count"] >= 1 or row["content_file_count"] >= 1:
        score += 1
    else:
        reasons.append("no_files")

    if row["has_primary_doc"] or row["primary_doc_chars"] >= 80:
        score += 1
    else:
        reasons.append("no_primary_doc")

    if row["has_text_content"] or row["primary_doc_chars"] >= 80:
        score += 1
    else:
        reasons.append("no_text_content")

    if row["has_code_files"]:
        score += 1

    return score, reasons


def assign_quality_label(row: pd.Series) -> tuple[bool, str]:
    score, reasons = score_quality(row)

    hard_failures = {
        "missing_or_short_title",
        "missing_or_short_summary",
        "too_little_function_text",
        "too_few_signal_tokens",
    }
    has_hard_failure = len(hard_failures.intersection(reasons)) >= 2
    keep = score >= 5 and not has_hard_failure

    if keep:
        return True, "kept"
    if has_hard_failure:
        return False, "critical_metadata_missing"
    if "no_files" in reasons and "no_primary_doc" in reasons and "no_text_content" in reasons:
        return False, "almost_empty_content"
    if "no_tags" in reasons and "missing_or_short_summary" in reasons:
        return False, "weak_metadata"
    return False, "low_quality_score"


def detect_language(text: str) -> str:
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    latin_chars = re.findall(r"[A-Za-z]", text)
    cjk_count = len(cjk_chars)
    latin_count = len(latin_chars)

    if cjk_count >= 6 and cjk_count >= latin_count * 0.35:
        return "zh"
    if latin_count >= 20 and latin_count >= cjk_count * 1.5:
        return "en"
    if cjk_count >= 6 and latin_count >= 10:
        return "mixed"
    if latin_count >= 10:
        return "en"
    if cjk_count >= 4:
        return "zh"
    return "other"


def english_analyzer(text: str) -> list[str]:
    tokens = re.findall(r"[a-z][a-z0-9_+\-]{1,}", safe_text(text).lower())
    cleaned: list[str] = []
    for token in tokens:
        if token in EN_TEMPLATE_STOPWORDS:
            continue
        if token.isdigit():
            continue
        cleaned.append(token)
    return cleaned


def chinese_analyzer(text: str) -> list[str]:
    chunks = re.findall(r"[\u4e00-\u9fff]+", safe_text(text))
    tokens: list[str] = []
    for chunk in chunks:
        for n in (2, 3):
            if len(chunk) < n:
                continue
            for idx in range(len(chunk) - n + 1):
                token = chunk[idx : idx + n]
                if token in ZH_TEMPLATE_STOPWORDS:
                    continue
                tokens.append(token)
    return tokens


def make_cluster_label(cluster_id: int, top_terms: list[str], language: str) -> str:
    if language == "en":
        useful = [term for term in top_terms if term not in EN_TEMPLATE_STOPWORDS]
        if useful:
            return " / ".join(useful[:3])
    else:
        useful = [term for term in top_terms if term not in ZH_TEMPLATE_STOPWORDS]
        if useful:
            return " / ".join(useful[:3])
    return f"{language}-cluster-{cluster_id}"


def build_vectorizer(language: str, config: Config) -> TfidfVectorizer:
    analyzer = english_analyzer if language == "en" else chinese_analyzer
    return TfidfVectorizer(
        analyzer=analyzer,
        max_features=config.cluster_features,
        min_df=config.cluster_min_df,
        max_df=0.45,
    )


def detect_elbow_k(eval_df: pd.DataFrame) -> int:
    if len(eval_df) <= 2:
        return int(eval_df.iloc[0]["k"])

    x = eval_df["k"].to_numpy(dtype=float)
    y = eval_df["inertia"].to_numpy(dtype=float)
    x_norm = (x - x.min()) / max(1e-12, (x.max() - x.min()))
    y_norm = (y - y.min()) / max(1e-12, (y.max() - y.min()))
    start = np.array([x_norm[0], y_norm[0]])
    end = np.array([x_norm[-1], y_norm[-1]])
    line = end - start
    line_norm = np.linalg.norm(line)
    if line_norm == 0:
        return int(eval_df.iloc[0]["k"])

    distances = []
    for point in np.column_stack([x_norm, y_norm]):
        offset = point - start
        cross_value = line[0] * offset[1] - line[1] * offset[0]
        distances.append(np.abs(cross_value) / line_norm)
    best_idx = int(np.argmax(distances))
    return int(eval_df.iloc[best_idx]["k"])


def evaluate_cluster_counts(matrix: Any, config: Config) -> tuple[pd.DataFrame, dict[str, int]]:
    max_valid_k = min(config.cluster_max_k, matrix.shape[0] - 1)
    min_valid_k = min(config.cluster_min_k, max_valid_k)
    reduced_dims = max(2, min(100, matrix.shape[0] - 1, matrix.shape[1] - 1))
    selection_space = TruncatedSVD(n_components=reduced_dims, random_state=RANDOM_STATE).fit_transform(matrix)
    rows = []
    for k in range(min_valid_k, max_valid_k + 1):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(selection_space)
        sample_size = min(1500, selection_space.shape[0])
        silhouette = silhouette_score(selection_space, labels, sample_size=sample_size, random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(silhouette)})

    eval_df = pd.DataFrame(rows)
    elbow_k = detect_elbow_k(eval_df)
    window = eval_df["k"].between(max(min_valid_k, elbow_k - 2), min(max_valid_k, elbow_k + 2))
    local_best = eval_df[window].sort_values(["silhouette", "k"], ascending=[False, True])
    forced_k = min(max(config.cluster_count, min_valid_k), max_valid_k)
    best_silhouette_k = int(eval_df.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]["k"])
    return eval_df, {
        "selected_k": forced_k,
        "elbow_k": elbow_k,
        "best_silhouette_k": best_silhouette_k,
        "forced_k": forced_k,
    }


def pick_representatives(
    frame: pd.DataFrame,
    model_space: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    cluster_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster_id in cluster_df["cluster_id"]:
        idx = np.where(labels == cluster_id)[0]
        if len(idx) == 0:
            continue
        cluster_points = model_space[idx]
        distances = np.linalg.norm(cluster_points - centers[cluster_id], axis=1)
        best_local = idx[np.argsort(distances)[:5]]
        for rank, row_idx in enumerate(best_local, start=1):
            row = frame.iloc[row_idx]
            rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "representative_rank": rank,
                    "slug": row["slug"],
                    "display_name": row["display_name"],
                    "summary": row["summary"],
                }
            )
    return pd.DataFrame(rows)


def run_language_clustering(
    frame: pd.DataFrame, language: str, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    work = frame[frame["language"] == language].copy().reset_index(drop=True)
    if len(work) < max(20, config.cluster_min_k + 2):
        return work, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), np.empty((0, 2))

    vectorizer = build_vectorizer(language, config)
    matrix = vectorizer.fit_transform(work["function_text"])
    terms = np.asarray(vectorizer.get_feature_names_out())
    eval_df, selection = evaluate_cluster_counts(matrix, config)

    model_space_dims = max(2, min(100, matrix.shape[0] - 1, matrix.shape[1] - 1))
    model_space = TruncatedSVD(n_components=model_space_dims, random_state=RANDOM_STATE).fit_transform(matrix)
    model = KMeans(n_clusters=selection["selected_k"], random_state=RANDOM_STATE, n_init=20)
    labels = model.fit_predict(model_space)
    work["cluster_id"] = labels

    rows = []
    for cluster_id in range(selection["selected_k"]):
        cluster_points = np.where(labels == cluster_id)[0]
        if len(cluster_points) == 0:
            continue
        center_mean = np.asarray(matrix[cluster_points].mean(axis=0)).ravel()
        top_idx = np.argsort(center_mean)[::-1][:8]
        top_terms = [terms[idx] for idx in top_idx]
        rows.append(
            {
                "cluster_id": cluster_id,
                "cluster_label": make_cluster_label(cluster_id, top_terms, language),
                "top_terms": ", ".join(top_terms),
                "size": int(len(cluster_points)),
                "share": float(len(cluster_points) / len(work)),
            }
        )

    cluster_df = pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
    label_lookup = cluster_df.set_index("cluster_id")["cluster_label"].to_dict()
    work["cluster_label"] = work["cluster_id"].map(label_lookup)

    rep_df = pick_representatives(work, model_space, labels, model.cluster_centers_, cluster_df)
    eval_df = eval_df.assign(language=language)
    selection_df = pd.DataFrame([{"language": language, **selection}])
    eval_df = eval_df.merge(selection_df, on="language", how="left")

    embedding = TruncatedSVD(n_components=2, random_state=RANDOM_STATE).fit_transform(matrix)
    return work, cluster_df, eval_df, rep_df, embedding if len(embedding) else np.empty((0, 2))


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def save_figure(fig: plt.Figure, path_base: Path) -> None:
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_monthly_activity(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    monthly = (
        pd.concat(
            [
                frame["created_month"].value_counts().rename("created_count"),
                frame["updated_month"].value_counts().rename("updated_count"),
            ],
            axis=1,
        )
        .fillna(0)
        .sort_index()
        .reset_index()
        .rename(columns={"index": "month"})
    )
    monthly["created_count"] = monthly["created_count"].astype(int)
    monthly["updated_count"] = monthly["updated_count"].astype(int)

    plot_df = monthly.melt(id_vars="month", value_vars=["created_count", "updated_count"], var_name="event", value_name="count")
    fig, ax = plt.subplots(figsize=(12, 5.8))
    sns.lineplot(data=plot_df, x="month", y="count", hue="event", marker="o", linewidth=2.4, ax=ax)
    ax.set_title("Monthly Skill Activity")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of skills")
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, out_dir / "fig_03_monthly_activity")
    return monthly


def plot_filter_summary(filter_summary: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].bar(filter_summary["stage"], filter_summary["count"], color=["#4C72B0", "#C44E52", "#55A868"])
    axes[0].set_title("Filtering Funnel")
    axes[0].set_ylabel("Number of skills")
    axes[0].tick_params(axis="x", rotation=10)

    kept = filter_summary.loc[filter_summary["stage"] == "kept", "count"].iloc[0]
    dropped = filter_summary.loc[filter_summary["stage"] == "dropped", "count"].iloc[0]
    axes[1].pie([kept, dropped], labels=["kept", "dropped"], autopct="%1.1f%%", colors=["#55A868", "#C44E52"])
    axes[1].set_title("Kept vs Dropped")

    save_figure(fig, out_dir / "fig_01_filter_summary")


def plot_language_distribution(language_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.barplot(data=language_df, x="language", y="count", hue="language", palette="crest", dodge=False, legend=False, ax=ax)
    ax.set_title("Language Distribution After Quality Filtering")
    ax.set_xlabel("Language bucket")
    ax.set_ylabel("Number of skills")
    for patch, count in zip(ax.patches, language_df["count"]):
        ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height(), f"{count}", ha="center", va="bottom", fontsize=10)
    save_figure(fig, out_dir / "fig_02_language_distribution")


def plot_cluster_selection(eval_df: pd.DataFrame, out_dir: Path, language: str) -> None:
    if eval_df.empty:
        return
    selected_k = int(eval_df["selected_k"].iloc[0])
    elbow_k = int(eval_df["elbow_k"].iloc[0])
    best_silhouette_k = int(eval_df["best_silhouette_k"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    sns.lineplot(data=eval_df, x="k", y="inertia", marker="o", color="#4C72B0", linewidth=2.4, ax=axes[0])
    axes[0].axvline(elbow_k, linestyle="--", color="#C44E52", linewidth=1.6)
    axes[0].axvline(selected_k, linestyle=":", color="#55A868", linewidth=1.8)
    axes[0].set_title(f"{language.upper()} Elbow Curve")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))

    sns.lineplot(data=eval_df, x="k", y="silhouette", marker="o", color="#DD8452", linewidth=2.4, ax=axes[1])
    axes[1].axvline(best_silhouette_k, linestyle="--", color="#8172B2", linewidth=1.6)
    axes[1].axvline(selected_k, linestyle=":", color="#55A868", linewidth=1.8)
    axes[1].set_title(f"{language.upper()} Silhouette Curve")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle(
        f"{language.upper()} k selection: elbow={elbow_k}, best silhouette={best_silhouette_k}, selected={selected_k}",
        y=1.02,
        fontsize=15,
    )
    save_figure(fig, out_dir / f"fig_04_cluster_selection_{language}")


def build_cluster_palette(cluster_df: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    labels = cluster_df["cluster_label"].tolist()
    palette = sns.color_palette("tab10", n_colors=max(3, len(labels)))
    return {label: palette[idx] for idx, label in enumerate(labels)}


def build_cluster_legend_handles(cluster_df: pd.DataFrame, palette_map: dict[str, tuple[float, float, float]]) -> list[Line2D]:
    handles: list[Line2D] = []
    for row in cluster_df.sort_values("size", ascending=False).itertuples(index=False):
        label = row.top_terms
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=8,
                markerfacecolor=palette_map[row.cluster_label],
                markeredgecolor=palette_map[row.cluster_label],
                label=label,
            )
        )
    return handles


def plot_cluster_overview(cluster_df: pd.DataFrame, out_dir: Path, language: str) -> None:
    if cluster_df.empty:
        return
    plot_df = cluster_df.sort_values("size", ascending=True)
    palette_map = build_cluster_palette(cluster_df)
    fig, ax = plt.subplots(figsize=(12, 6.8))
    bar_colors = [palette_map[label] for label in plot_df["cluster_label"]]
    bars = ax.barh(plot_df["cluster_label"], plot_df["size"], color=bar_colors)
    ax.set_title(f"{language.upper()} Cluster Overview")
    ax.set_xlabel("Number of skills")
    ax.set_ylabel("Cluster label")
    for bar, size in zip(bars, plot_df["size"]):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2, f"{size}", va="center", fontsize=10)
    save_figure(fig, out_dir / f"fig_05_cluster_overview_{language}")


def plot_cluster_scatter(
    frame: pd.DataFrame,
    embedding: np.ndarray,
    cluster_df: pd.DataFrame,
    out_dir: Path,
    language: str,
    sample_per_cluster: int,
) -> None:
    if frame.empty or len(embedding) == 0:
        return
    plot_frame = frame.copy()
    plot_frame["svd_x"] = embedding[:, 0]
    plot_frame["svd_y"] = embedding[:, 1]

    sampled_parts = []
    for _, group in plot_frame.groupby("cluster_id"):
        sampled_parts.append(group.sample(n=min(sample_per_cluster, len(group)), random_state=RANDOM_STATE))
    sampled = pd.concat(sampled_parts, ignore_index=True)

    palette_map = build_cluster_palette(cluster_df)
    legend_handles = build_cluster_legend_handles(cluster_df, palette_map)
    fig, ax = plt.subplots(figsize=(18, 8.8))
    sns.scatterplot(
        data=sampled,
        x="svd_x",
        y="svd_y",
        hue="cluster_label",
        s=28,
        alpha=0.74,
        linewidth=0,
        palette=palette_map,
        ax=ax,
        legend=False,
    )
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = ax.legend(
        handles=legend_handles,
        title="",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        borderaxespad=0.0,
        fontsize=9.5,
        title_fontsize=11,
        fancybox=True,
        framealpha=0.96,
        edgecolor="#CBD5E1",
        facecolor="#F8FAFC",
        handletextpad=0.8,
        labelspacing=0.9,
        borderpad=1.0,
    )
    if legend is not None:
        legend.get_frame().set_linewidth(1.2)
    save_figure(fig, out_dir / f"fig_06_cluster_scatter_{language}")


def write_filtered_jsonl(filtered: pd.DataFrame, raw_rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for _, row in filtered.iterrows():
            payload = dict(raw_rows[int(row["source_index"])])
            payload["_preprocess"] = {
                "quality_keep": bool(row["quality_keep"]),
                "quality_bucket": row["quality_bucket"],
                "quality_score": int(row["quality_score"]),
                "language": row["language"],
                "function_text": row["function_text"],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def build_report(summary: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# ClawHub Quality Filter and Language Clustering",
        "",
        "## Filtering",
        f"- Raw skills: `{summary['filtering']['raw_count']}`",
        f"- Kept skills: `{summary['filtering']['kept_count']}`",
        f"- Dropped skills: `{summary['filtering']['dropped_count']}`",
        f"- Keep rate: `{summary['filtering']['keep_rate']:.2%}`",
        "",
        "## Language Distribution",
    ]
    for item in summary["language_distribution"]:
        lines.append(f"- `{item['language']}`: `{item['count']}`")
    lines.extend(
        [
            "",
            "## Monthly Activity",
            f"- Creation month range: `{summary['monthly_activity']['created_month_start']}` to `{summary['monthly_activity']['created_month_end']}`",
            f"- Update month range: `{summary['monthly_activity']['updated_month_start']}` to `{summary['monthly_activity']['updated_month_end']}`",
        ]
    )
    lines.extend(["", "## Cluster Selection"])
    for language, item in summary["cluster_selection"].items():
        lines.append(
            f"- `{language}`: selected `k={item['selected_k']}`, elbow `k={item['elbow_k']}`, best silhouette `k={item['best_silhouette_k']}`"
        )
    lines.extend(["", "## Top Clusters"])
    for language, items in summary["top_clusters"].items():
        lines.append(f"- `{language}`:")
        for cluster in items[:5]:
            lines.append(
                f"  Cluster `{cluster['cluster_id']}` (`{cluster['cluster_label']}`): `{cluster['size']}` skills, top terms `{cluster['top_terms']}`"
            )
    lines.extend(
        [
            "",
            "## Outputs",
            "- `filtered_skills.jsonl`: filtered dataset with preprocess annotations",
            "- `tables/filter_reason_counts.csv`: why skills were filtered out",
            "- `tables/language_distribution.csv`: language bucket counts after filtering",
            "- `tables/monthly_activity.csv`: monthly creation and update counts",
            "- `tables/cluster_summary_{lang}.csv`: language-specific cluster summaries",
            "- `tables/cluster_representatives_{lang}.csv`: representative skills per cluster",
            "- `tables/cluster_selection_{lang}.csv`: elbow + silhouette metrics per language",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    config = parse_args()
    paths = ensure_dirs(config.output_dir)
    configure_plot_style()

    raw_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    with config.input_path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            normalized = raw.get("normalized") or {}
            row = extract_quality_features(normalized)
            row["source_index"] = index
            raw_rows.append(raw)
            feature_rows.append(row)

    frame = pd.DataFrame(feature_rows)
    quality_outputs = frame.apply(lambda row: pd.Series(score_quality(row), index=["quality_score", "quality_reasons"]), axis=1)
    frame = pd.concat([frame, quality_outputs], axis=1)
    quality_labels = frame.apply(lambda row: pd.Series(assign_quality_label(row), index=["quality_keep", "quality_bucket"]), axis=1)
    frame = pd.concat([frame, quality_labels], axis=1)
    frame["language"] = frame["function_text"].map(detect_language)
    frame["created_dt"] = frame["created_at"].map(ms_to_datetime)
    frame["updated_dt"] = frame["updated_at"].map(ms_to_datetime)
    frame["created_month"] = frame["created_dt"].dt.to_period("M").astype("string")
    frame["updated_month"] = frame["updated_dt"].dt.to_period("M").astype("string")

    filtered = frame[frame["quality_keep"]].copy().reset_index(drop=True)
    reason_counts = Counter(frame.loc[~frame["quality_keep"], "quality_bucket"])
    language_df = filtered["language"].value_counts().rename_axis("language").reset_index(name="count")

    filter_summary = pd.DataFrame(
        [
            {"stage": "raw", "count": int(len(frame))},
            {"stage": "dropped", "count": int((~frame["quality_keep"]).sum())},
            {"stage": "kept", "count": int(filtered.shape[0])},
        ]
    )
    plot_filter_summary(filter_summary, paths["figures"])
    plot_language_distribution(language_df, paths["figures"])
    monthly_df = plot_monthly_activity(filtered, paths["figures"])

    write_filtered_jsonl(filtered, raw_rows, paths["root"] / "filtered_skills.jsonl")

    cluster_selection_summary: dict[str, Any] = {}
    top_clusters_summary: dict[str, list[dict[str, Any]]] = {}

    for language in ("en", "zh"):
        clustered, cluster_df, eval_df, rep_df, embedding = run_language_clustering(filtered, language, config)
        if cluster_df.empty:
            continue
        plot_cluster_selection(eval_df, paths["figures"], language)
        plot_cluster_overview(cluster_df, paths["figures"], language)
        plot_cluster_scatter(clustered, embedding, cluster_df, paths["figures"], language, config.sample_per_cluster_scatter)

        save_dataframe(cluster_df, paths["tables"] / f"cluster_summary_{language}.csv")
        save_dataframe(eval_df, paths["tables"] / f"cluster_selection_{language}.csv")
        save_dataframe(rep_df, paths["tables"] / f"cluster_representatives_{language}.csv")

        cluster_selection_summary[language] = {
            "selected_k": int(eval_df["selected_k"].iloc[0]),
            "elbow_k": int(eval_df["elbow_k"].iloc[0]),
            "best_silhouette_k": int(eval_df["best_silhouette_k"].iloc[0]),
        }
        top_clusters_summary[language] = cluster_df.to_dict(orient="records")

    reason_df = pd.DataFrame(
        [{"reason": reason, "count": count} for reason, count in sorted(reason_counts.items(), key=lambda x: (-x[1], x[0]))]
    )
    save_dataframe(frame, paths["tables"] / "quality_features.csv")
    save_dataframe(reason_df, paths["tables"] / "filter_reason_counts.csv")
    save_dataframe(language_df, paths["tables"] / "language_distribution.csv")
    save_dataframe(monthly_df, paths["tables"] / "monthly_activity.csv")

    summary = {
        "filtering": {
            "raw_count": int(len(frame)),
            "kept_count": int(len(filtered)),
            "dropped_count": int((~frame["quality_keep"]).sum()),
            "keep_rate": float(len(filtered) / len(frame)) if len(frame) else 0.0,
        },
        "language_distribution": language_df.to_dict(orient="records"),
        "monthly_activity": {
            "created_month_start": str(filtered["created_month"].dropna().min()) if filtered["created_month"].notna().any() else None,
            "created_month_end": str(filtered["created_month"].dropna().max()) if filtered["created_month"].notna().any() else None,
            "updated_month_start": str(filtered["updated_month"].dropna().min()) if filtered["updated_month"].notna().any() else None,
            "updated_month_end": str(filtered["updated_month"].dropna().max()) if filtered["updated_month"].notna().any() else None,
        },
        "cluster_selection": cluster_selection_summary,
        "top_clusters": top_clusters_summary,
    }
    json_dump(paths["root"] / "summary.json", summary)
    build_report(summary, paths["root"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
