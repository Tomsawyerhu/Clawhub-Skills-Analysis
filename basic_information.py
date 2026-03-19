#!/usr/bin/env python3
"""
Basic dataset analysis for ClawHub skills.

This script produces publication-style summary figures, tables, and a short
markdown report under the target output directory (default: ./basic).

Main outputs:
- descriptive statistics and CSV tables
- heuristic function taxonomy distribution
- engagement / popularity distributions
- time distributions
- owner concentration analysis
- content structure analysis
- unsupervised TF-IDF + KMeans function clusters

Example:
    /Library/Frameworks/Python.framework/Versions/3.10/bin/python3 basic_information.py \
      --input ./data/clawhub_all_normalized.jsonl \
      --output-dir ./basic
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

CACHE_ROOT = Path(tempfile.gettempdir()) / "clawhub_basic_cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


DEFAULT_INPUT = "data/clawhub_all_normalized.jsonl"
DEFAULT_OUTPUT_DIR = "basic"
DEFAULT_CLUSTER_COUNT = 10
DEFAULT_CLUSTER_MIN_K = 6
DEFAULT_CLUSTER_MAX_K = 20
DEFAULT_CLUSTER_FEATURES = 6000
DEFAULT_CLUSTER_MIN_DF = 5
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


FUNCTION_RULES: dict[str, list[str]] = {
    "Developer Tools": [
        "github",
        "gitlab",
        "code",
        "coding",
        "programming",
        "developer",
        "software engineer",
        "repo",
        "pull request",
        "terminal",
        "shell",
        "ci/cd",
        "devops",
        "docker",
        "kubernetes",
        "infra",
        "api",
        "sdk",
        "database",
        "sql",
        "debug",
        "测试",
        "代码",
        "开发",
        "编程",
        "脚本",
        "数据库",
    ],
    "Data & Analytics": [
        "analytics",
        "dashboard",
        "report",
        "bi",
        "metrics",
        "excel",
        "spreadsheet",
        "etl",
        "data pipeline",
        "warehouse",
        "insight",
        "visualization",
        "pdf parser",
        "document parser",
        "ocr",
        "数据",
        "分析",
        "报表",
        "统计",
        "洞察",
        "解析",
    ],
    "Search & Retrieval": [
        "search",
        "retrieval",
        "lookup",
        "find",
        "rag",
        "index",
        "semantic",
        "knowledge base",
        "faq",
        "browser",
        "web search",
        "query",
        "检索",
        "搜索",
        "查询",
        "查找",
    ],
    "Productivity & Docs": [
        "document",
        "docs",
        "notion",
        "confluence",
        "slack",
        "workspace",
        "calendar",
        "todo",
        "meeting",
        "notes",
        "summarize",
        "summary",
        "pdf",
        "word",
        "ppt",
        "office",
        "文档",
        "笔记",
        "待办",
        "会议",
        "日程",
        "总结",
    ],
    "Marketing & Social": [
        "marketing",
        "campaign",
        "social",
        "facebook",
        "instagram",
        "xhs",
        "xiaohongshu",
        "rednote",
        "wechat",
        "douyin",
        "tiktok",
        "content marketing",
        "seo",
        "ad",
        "copywriting",
        "品牌",
        "营销",
        "推广",
        "文案",
        "小红书",
        "抖音",
        "微信",
    ],
    "E-commerce & Sales": [
        "shopify",
        "amazon",
        "store",
        "marketplace",
        "crm",
        "sales",
        "lead",
        "customer success",
        "售后",
        "订单",
        "店铺",
        "客服",
        "电商",
        "商品",
        "销售",
        "客户",
    ],
    "Finance & Crypto": [
        "finance",
        "financial",
        "accounting",
        "invoice",
        "payment",
        "bank",
        "stock",
        "trading",
        "crypto",
        "wallet",
        "blockchain",
        "defi",
        "token",
        "polymarket",
        "nansen",
        "财务",
        "金融",
        "发票",
        "支付",
        "股票",
        "加密",
        "钱包",
    ],
    "Media & Design": [
        "image",
        "video",
        "audio",
        "music",
        "design",
        "photo",
        "avatar",
        "poster",
        "editing",
        "generation",
        "generator",
        "thumbnail",
        "art",
        "图像",
        "图片",
        "视频",
        "音频",
        "海报",
        "设计",
        "生成",
    ],
    "Communication": [
        "email",
        "mail",
        "message",
        "messaging",
        "whatsapp",
        "telegram",
        "sms",
        "客服消息",
        "邮件",
        "消息",
        "通知",
        "沟通",
    ],
    "Operations & Automation": [
        "automation",
        "workflow",
        "scraper",
        "scraping",
        "crawler",
        "monitor",
        "alert",
        "ops",
        "governance",
        "install",
        "deployment",
        "monitoring",
        "治理",
        "安装",
        "部署",
        "监控",
        "自动化",
        "流程",
    ],
    "Legal & Compliance": [
        "legal",
        "law",
        "contract",
        "policy",
        "compliance",
        "regulation",
        "privacy",
        "gdpr",
        "法律",
        "合规",
        "合同",
        "隐私",
        "政策",
    ],
    "Education & Research": [
        "education",
        "learning",
        "study",
        "quiz",
        "research",
        "paper",
        "academic",
        "teacher",
        "课程",
        "学习",
        "教育",
        "研究",
        "论文",
        "教学",
    ],
    "Lifestyle & Entertainment": [
        "travel",
        "recipe",
        "food",
        "horoscope",
        "fortune",
        "game",
        "entertainment",
        "fitness",
        "health",
        "旅游",
        "美食",
        "星座",
        "运势",
        "游戏",
        "娱乐",
    ],
}


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Analyze ClawHub skill dataset and produce publication-style figures.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cluster-count", type=int, default=DEFAULT_CLUSTER_COUNT)
    parser.add_argument("--cluster-min-k", type=int, default=DEFAULT_CLUSTER_MIN_K)
    parser.add_argument("--cluster-max-k", type=int, default=DEFAULT_CLUSTER_MAX_K)
    parser.add_argument("--cluster-features", type=int, default=DEFAULT_CLUSTER_FEATURES)
    parser.add_argument("--cluster-min-df", type=int, default=DEFAULT_CLUSTER_MIN_DF)
    parser.add_argument("--sample-per-cluster-scatter", type=int, default=250)
    ns = parser.parse_args()
    cluster_min_k = max(4, ns.cluster_min_k)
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
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "font.family": [
                "PingFang HK",
                "Hiragino Sans GB",
                "Heiti TC",
                "Songti SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.titlesize": 15,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def ms_to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, unit="ms", utc=True, errors="coerce").dt.tz_convert(None)


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def combine_text_fields(normalized: dict[str, Any]) -> str:
    metadata = normalized.get("metadata") or {}
    content = normalized.get("content") or {}
    primary_doc = content.get("primary_doc") or {}
    parts = [
        safe_text(metadata.get("display_name")),
        safe_text(metadata.get("summary")),
        safe_text(content.get("summary")),
        safe_text(content.get("changelog")),
        safe_text(primary_doc.get("content"))[:8000],
    ]
    return "\n".join(part for part in parts if part)


def flatten_record(row: dict[str, Any]) -> dict[str, Any]:
    normalized = row.get("normalized") or {}
    identity = normalized.get("identity") or {}
    metadata = normalized.get("metadata") or {}
    stats = metadata.get("stats") or {}
    content = normalized.get("content") or {}
    risk = normalized.get("risk") or {}
    effectiveness = normalized.get("effectiveness") or {}
    primary_doc = content.get("primary_doc") or {}
    comment_bodies = content.get("comment_bodies") or []
    tags = metadata.get("tags")

    if isinstance(tags, dict):
        tag_count = len(tags)
        tag_values = [safe_text(k) for k in tags.keys()]
    elif isinstance(tags, list):
        tag_count = len(tags)
        tag_values = [safe_text(item) for item in tags]
    else:
        tag_count = 0
        tag_values = []

    return {
        "slug": identity.get("slug"),
        "owner_handle": identity.get("owner_handle"),
        "display_name": metadata.get("display_name"),
        "summary": metadata.get("summary"),
        "combined_text": combine_text_fields(normalized),
        "created_at": metadata.get("created_at"),
        "updated_at": metadata.get("updated_at"),
        "downloads": float(stats.get("downloads") or 0),
        "installs_current": float(stats.get("installsCurrent") or 0),
        "installs_all_time": float(stats.get("installsAllTime") or 0),
        "stars": float(stats.get("stars") or 0),
        "comments": float(stats.get("comments") or 0),
        "versions": float(stats.get("versions") or 0),
        "risk_label": risk.get("label") or "null",
        "scan_status": risk.get("scan_status") or "null",
        "llm_verdict": risk.get("llm_verdict") or "null",
        "llm_confidence": risk.get("llm_confidence") or "null",
        "file_count": int(effectiveness.get("file_count") or 0),
        "content_file_count": int(effectiveness.get("content_file_count") or 0),
        "content_coverage": float(effectiveness.get("content_coverage") or 0.0),
        "has_primary_doc": bool(content.get("has_primary_doc")),
        "has_text_content": bool(content.get("has_any_text_content")),
        "has_code_files": bool(content.get("has_code_files")),
        "has_examples": bool(content.get("has_examples")),
        "primary_doc_path": primary_doc.get("path"),
        "primary_doc_chars": len(safe_text(primary_doc.get("content"))),
        "comment_count_extracted": len(comment_bodies),
        "tag_count": tag_count,
        "tag_values": tag_values,
    }


def load_dataset(path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(flatten_record(json.loads(line)))
    frame = pd.DataFrame(rows)
    frame["created_dt"] = ms_to_datetime(frame["created_at"])
    frame["updated_dt"] = ms_to_datetime(frame["updated_at"])
    frame["created_week"] = frame["created_dt"].dt.to_period("W").astype("string")
    frame["updated_week"] = frame["updated_dt"].dt.to_period("W").astype("string")
    frame["log_downloads"] = np.log1p(frame["downloads"])
    frame["log_stars"] = np.log1p(frame["stars"])
    frame["log_comments"] = np.log1p(frame["comments"])
    frame["log_versions"] = np.log1p(frame["versions"])
    frame["cluster_language"] = frame["combined_text"].map(detect_language)
    return frame


def assign_rule_based_function(text: str) -> str:
    lowered = text.lower()
    best_label = "Other"
    best_score = 0
    for label, patterns in FUNCTION_RULES.items():
        score = 0
        for pattern in patterns:
            if pattern in lowered:
                score += 1
        if score > best_score:
            best_label = label
            best_score = score
    return best_label


def build_rule_taxonomy(frame: pd.DataFrame) -> pd.Series:
    labels = frame["combined_text"].fillna("").map(assign_rule_based_function)
    return labels.rename("function_rule")


def detect_language(text: str) -> str:
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", safe_text(text))
    latin_chars = re.findall(r"[A-Za-z]", safe_text(text))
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


def custom_analyzer(text: str) -> list[str]:
    text = safe_text(text).lower()
    ascii_tokens = [
        token
        for token in re.findall(r"[a-z][a-z0-9_+\-]{1,}", text)
        if token not in EN_TEMPLATE_STOPWORDS and not token.isdigit()
    ]
    cjk_chunks = re.findall(r"[\u4e00-\u9fff]+", text)
    cjk_tokens: list[str] = []
    for chunk in cjk_chunks:
        if len(chunk) == 1:
            if chunk not in ZH_TEMPLATE_STOPWORDS:
                cjk_tokens.append(chunk)
            continue
        for n in (2, 3):
            if len(chunk) < n:
                continue
            for i in range(len(chunk) - n + 1):
                token = chunk[i : i + n]
                if token in ZH_TEMPLATE_STOPWORDS:
                    continue
                cjk_tokens.append(token)
    return ascii_tokens + cjk_tokens


def make_cluster_display_label(cluster_id: int, top_terms: list[str]) -> str:
    ascii_terms = [
        term
        for term in top_terms
        if re.fullmatch(r"[a-z0-9_+\-]+", term) and term not in EN_TEMPLATE_STOPWORDS
    ]
    if len(ascii_terms) >= 3:
        return " / ".join(ascii_terms[:3])
    if len(ascii_terms) >= 1:
        return f"cluster-{cluster_id}: " + " / ".join(ascii_terms[:3])
    zh_terms = [term for term in top_terms if re.search(r"[\u4e00-\u9fff]", term) and term not in ZH_TEMPLATE_STOPWORDS]
    if len(zh_terms) >= 3:
        return " / ".join(zh_terms[:3])
    if len(zh_terms) >= 1:
        return f"cluster-{cluster_id}: " + " / ".join(zh_terms[:3])
    return f"cluster-{cluster_id}"


def build_text_matrix(frame: pd.DataFrame, config: Config) -> tuple[Any, np.ndarray]:
    corpus = frame["combined_text"].fillna("")
    vectorizer = TfidfVectorizer(
        analyzer=custom_analyzer,
        max_features=config.cluster_features,
        min_df=config.cluster_min_df,
        max_df=0.5,
    )
    matrix = vectorizer.fit_transform(corpus)
    terms = np.asarray(vectorizer.get_feature_names_out())
    return matrix, terms


def detect_elbow_k(eval_df: pd.DataFrame) -> int:
    if len(eval_df) <= 2:
        return int(eval_df.iloc[0]["k"])

    x = eval_df["k"].to_numpy(dtype=float)
    y = eval_df["inertia"].to_numpy(dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())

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
        distance = np.abs(cross_value) / line_norm
        distances.append(distance)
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
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette),
            }
        )

    eval_df = pd.DataFrame(rows)
    elbow_k = detect_elbow_k(eval_df)
    forced_k = min(max(config.cluster_count, min_valid_k), max_valid_k)
    best_silhouette_k = int(eval_df.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]["k"])
    selection = {
        "selected_k": forced_k,
        "elbow_k": elbow_k,
        "best_silhouette_k": best_silhouette_k,
        "forced_k": forced_k,
    }
    return eval_df, selection


def run_text_clustering(
    frame: pd.DataFrame, config: Config
) -> tuple[pd.Series, pd.DataFrame, np.ndarray, pd.DataFrame, dict[str, int]]:
    work = frame[frame["cluster_language"] == "en"].copy()
    if work.empty:
        empty_labels = pd.Series(np.nan, index=frame.index, name="function_cluster")
        return empty_labels, pd.DataFrame(), np.empty((0, 2)), pd.DataFrame(), {
            "selected_k": config.cluster_count,
            "elbow_k": config.cluster_count,
            "best_silhouette_k": config.cluster_count,
            "forced_k": config.cluster_count,
            "language_scope": "en_only",
        }

    matrix, terms = build_text_matrix(work, config)
    cluster_eval_df, selection = evaluate_cluster_counts(matrix, config)
    model = KMeans(n_clusters=selection["selected_k"], random_state=RANDOM_STATE, n_init=20)
    labels = model.fit_predict(matrix)
    rows = []
    for cluster_id, center in enumerate(model.cluster_centers_):
        top_idx = np.argsort(center)[::-1][:8]
        top_terms = [terms[idx] for idx in top_idx]
        rows.append(
            {
                "cluster_id": cluster_id,
                "cluster_label": make_cluster_display_label(cluster_id, top_terms),
                "top_terms": ", ".join(top_terms),
                "size": int((labels == cluster_id).sum()),
            }
        )

    svd = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)
    embedding = svd.fit_transform(matrix)
    cluster_frame = pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
    all_labels = pd.Series(np.nan, index=frame.index, name="function_cluster")
    all_labels.loc[work.index] = labels
    selection["language_scope"] = "en_only"
    return all_labels, cluster_frame, embedding, cluster_eval_df, selection


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def save_figure(fig: plt.Figure, path_base: Path) -> None:
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def make_color_palette(n: int) -> list[Any]:
    return sns.color_palette("tab20", n)


def plot_time_distribution(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    created = frame.groupby("created_week").size().rename("created_count")
    updated = frame.groupby("updated_week").size().rename("updated_count")
    weekly = pd.concat([created, updated], axis=1).fillna(0).sort_index()
    weekly.index = weekly.index.astype(str)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(weekly.index, weekly["created_count"], marker="o", linewidth=2.4, label="Created skills")
    ax.plot(weekly.index, weekly["updated_count"], marker="s", linewidth=2.0, label="Updated skills")
    ax.set_title("Temporal Distribution of Skill Creation and Update Activity")
    ax.set_xlabel("Week")
    ax.set_ylabel("Number of skills")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper left")
    save_figure(fig, out_dir / "fig_01_time_distribution")
    return weekly.reset_index(names="week")


def plot_weekly_created_updated_install(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    created = frame.groupby("created_week").size().rename("created_count")
    updated = frame.groupby("updated_week").size().rename("updated_count")
    installs = frame.groupby("created_week")["installs_current"].sum().rename("installs_current_sum")
    weekly = pd.concat([created, updated, installs], axis=1).fillna(0).sort_index()
    weekly.index = weekly.index.astype(str)
    weekly = weekly.reset_index(names="week")
    weekly["created_cumulative"] = weekly["created_count"].cumsum()
    weekly["updated_cumulative"] = weekly["updated_count"].cumsum()
    weekly["installs_current_cumulative"] = weekly["installs_current_sum"].cumsum()

    plot_df = weekly.melt(
        id_vars="week",
        value_vars=["created_cumulative", "updated_cumulative", "installs_current_cumulative"],
        var_name="metric",
        value_name="value",
    )
    metric_labels = {
        "created_cumulative": "Cumulative created skills",
        "updated_cumulative": "Cumulative updated skills",
        "installs_current_cumulative": "Cumulative current installs",
    }
    plot_df["metric_label"] = plot_df["metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(13, 6.6))
    palette = {
        "Cumulative created skills": "#4C72B0",
        "Cumulative updated skills": "#55A868",
        "Cumulative current installs": "#C44E52",
    }
    sns.lineplot(
        data=plot_df,
        x="week",
        y="value",
        hue="metric_label",
        style="metric_label",
        markers=True,
        dashes=False,
        linewidth=2.4,
        palette=palette,
        ax=ax,
    )
    ax.set_title("Cumulative Creation, Update, and Install Trends")
    ax.set_xlabel("Week")
    ax.set_ylabel("Cumulative value")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper left")
    save_figure(fig, out_dir / "fig_02_weekly_created_updated_install")
    return weekly


def plot_engagement_distribution(frame: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    metrics = [
        ("downloads", "Downloads"),
        ("stars", "Stars"),
        ("comments", "Comments"),
        ("versions", "Versions"),
    ]
    for ax, (column, title) in zip(axes.flat, metrics):
        values = np.log1p(frame[column].astype(float))
        sns.histplot(values, bins=35, kde=True, color="#4C72B0", ax=ax)
        ax.set_title(f"{title} Distribution (log1p scale)")
        ax.set_xlabel(f"log(1 + {column})")
        ax.set_ylabel("Count")
    save_figure(fig, out_dir / "fig_03_engagement_distribution")


def plot_download_distribution(frame: pd.DataFrame, out_dir: Path) -> None:
    values = np.log1p(frame["downloads"].astype(float))
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    sns.histplot(values, bins=45, kde=True, color="#2E86AB", ax=ax)
    ax.set_title("Downloads Distribution (log1p scale)")
    ax.set_xlabel("log(1 + downloads)")
    ax.set_ylabel("Count")
    save_figure(fig, out_dir / "fig_04_download_distribution")


def plot_function_distribution(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    counts = (
        frame["function_rule"]
        .value_counts()
        .rename_axis("function")
        .reset_index(name="count")
        .sort_values("count", ascending=True)
    )
    counts["share"] = counts["count"] / counts["count"].sum()

    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    bars = ax.barh(counts["function"], counts["count"], color=sns.color_palette("crest", len(counts)))
    ax.set_title("Rule-based Functional Distribution of Skills")
    ax.set_xlabel("Number of skills")
    ax.set_ylabel("")
    for bar, share in zip(bars, counts["share"]):
        ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2, f"{share:.1%}", va="center", fontsize=10)
    save_figure(fig, out_dir / "fig_04_function_distribution")
    return counts.sort_values("count", ascending=False).reset_index(drop=True)


def plot_function_engagement_heatmap(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    grouped = (
        frame.groupby("function_rule")[["downloads", "stars", "comments", "versions"]]
        .median()
        .round(3)
        .sort_values("downloads", ascending=False)
    )
    heat = np.log1p(grouped)

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(heat, annot=grouped, fmt=".1f", cmap="YlGnBu", linewidths=0.5, cbar_kws={"label": "log1p median"}, ax=ax)
    ax.set_title("Median Engagement by Functional Category")
    ax.set_xlabel("")
    ax.set_ylabel("")
    save_figure(fig, out_dir / "fig_05_function_engagement_heatmap")
    return grouped.reset_index()


def plot_owner_concentration(frame: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    owner_counts = (
        frame.groupby("owner_handle").size().rename("skill_count").sort_values(ascending=False)
    )
    owner_counts = owner_counts[owner_counts.index.notna()]
    owner_df = owner_counts.reset_index()

    counts = owner_counts.to_numpy(dtype=float)
    if len(counts) == 0:
        lorenz_x = np.array([0.0, 1.0])
        lorenz_y = np.array([0.0, 1.0])
    else:
        sorted_counts = np.sort(counts)
        cumulative = np.cumsum(sorted_counts)
        lorenz_y = np.insert(cumulative / cumulative[-1], 0, 0.0)
        lorenz_x = np.linspace(0.0, 1.0, len(lorenz_y))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    axes[0].plot(lorenz_x, lorenz_y, color="#C44E52", linewidth=2.5, label="Owner Lorenz curve")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1.2, label="Equality line")
    axes[0].set_title("Owner Contribution Concentration")
    axes[0].set_xlabel("Cumulative share of owners")
    axes[0].set_ylabel("Cumulative share of skills")
    axes[0].legend(loc="lower right")

    top_owners = owner_df.head(15).sort_values("skill_count", ascending=True)
    axes[1].barh(top_owners["owner_handle"].astype(str), top_owners["skill_count"], color=sns.color_palette("flare", len(top_owners)))
    axes[1].set_title("Top Owners by Number of Skills")
    axes[1].set_xlabel("Skill count")
    axes[1].set_ylabel("")
    save_figure(fig, out_dir / "fig_06_owner_concentration")
    return owner_df, top_owners.sort_values("skill_count", ascending=False).reset_index(drop=True)


def plot_content_structure(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    feature_rates = pd.DataFrame(
        {
            "feature": [
                "Has primary doc",
                "Has text content",
                "Has code files",
                "Has examples",
            ],
            "share": [
                frame["has_primary_doc"].mean(),
                frame["has_text_content"].mean(),
                frame["has_code_files"].mean(),
                frame["has_examples"].mean(),
            ],
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    sns.barplot(data=feature_rates, y="feature", x="share", hue="feature", palette="viridis", dodge=False, legend=False, ax=axes[0])
    axes[0].set_title("Content Structure Coverage")
    axes[0].set_xlabel("Share of skills")
    axes[0].set_ylabel("")
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))

    bins = [0, 1, 2, 5, 10, 20, 50, 100, np.inf]
    labels = ["0", "1", "2-5", "6-10", "11-20", "21-50", "51-100", "100+"]
    bucket = pd.cut(frame["file_count"], bins=bins, labels=labels, include_lowest=True, right=True)
    bucket_counts = bucket.value_counts().sort_index().reset_index()
    bucket_counts.columns = ["file_count_bucket", "count"]
    sns.barplot(data=bucket_counts, x="file_count_bucket", y="count", color="#55A868", ax=axes[1])
    axes[1].set_title("Distribution of File Counts per Skill")
    axes[1].set_xlabel("File count bucket")
    axes[1].set_ylabel("Number of skills")
    save_figure(fig, out_dir / "fig_07_content_structure")
    return feature_rates


def build_top_star_skills(frame: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    top_df = (
        frame.sort_values(["stars", "downloads", "installs_all_time"], ascending=[False, False, False])
        [["slug", "display_name", "owner_handle", "stars", "downloads", "installs_current", "installs_all_time", "risk_label", "function_rule"]]
        .head(top_n)
        .reset_index(drop=True)
    )
    return top_df


def build_category_risk_stats(frame: pd.DataFrame, category_col: str, category_name: str) -> pd.DataFrame:
    work = frame.copy()
    work["is_risky"] = work["risk_label"].isin(["suspicious", "malicious"])
    grouped = (
        work.groupby(category_col)
        .agg(
            skill_count=("slug", "count"),
            risky_skill_count=("is_risky", "sum"),
        )
        .reset_index()
        .rename(columns={category_col: category_name})
    )
    grouped["risky_share"] = grouped["risky_skill_count"] / grouped["skill_count"]
    grouped = grouped.sort_values(["risky_share", "risky_skill_count", "skill_count"], ascending=[False, False, False]).reset_index(drop=True)
    return grouped


def plot_category_risk_stats(category_df: pd.DataFrame, category_name: str, out_dir: Path, filename: str, top_n: int = 12) -> None:
    plot_df = category_df.head(top_n).sort_values("risky_share", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    sns.barplot(data=plot_df, y=category_name, x="risky_skill_count", hue=category_name, dodge=False, palette="rocket", legend=False, ax=axes[0])
    axes[0].set_title(f"Risky Skill Count by {category_name.replace('_', ' ').title()}")
    axes[0].set_xlabel("Risky skill count")
    axes[0].set_ylabel("")

    sns.barplot(data=plot_df, y=category_name, x="risky_share", hue=category_name, dodge=False, palette="mako", legend=False, ax=axes[1])
    axes[1].set_title(f"Risky Skill Share by {category_name.replace('_', ' ').title()}")
    axes[1].set_xlabel("Risky skill share")
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].set_ylabel("")

    save_figure(fig, out_dir / filename)


def plot_cluster_selection(cluster_eval_df: pd.DataFrame, selection: dict[str, int], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    sns.lineplot(data=cluster_eval_df, x="k", y="inertia", marker="o", linewidth=2.4, color="#4C72B0", ax=axes[0])
    axes[0].axvline(selection["elbow_k"], linestyle="--", color="#C44E52", linewidth=1.6)
    axes[0].axvline(selection["selected_k"], linestyle=":", color="#55A868", linewidth=1.8)
    axes[0].set_title("Elbow Curve for KMeans Model Selection")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))

    sns.lineplot(data=cluster_eval_df, x="k", y="silhouette", marker="o", linewidth=2.4, color="#DD8452", ax=axes[1])
    axes[1].axvline(selection["best_silhouette_k"], linestyle="--", color="#8172B2", linewidth=1.6)
    axes[1].axvline(selection["selected_k"], linestyle=":", color="#55A868", linewidth=1.8)
    axes[1].set_title("Silhouette Scores Across Candidate k")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle(
        f"K Selection Summary: elbow={selection['elbow_k']}, best silhouette={selection['best_silhouette_k']}, selected={selection['selected_k']}",
        y=1.02,
        fontsize=16,
    )
    save_figure(fig, out_dir / "fig_08_cluster_selection")


def plot_cluster_overview(cluster_df: pd.DataFrame, out_dir: Path) -> None:
    plot_df = cluster_df.sort_values("size", ascending=True)
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(plot_df["cluster_label"], plot_df["size"], color=sns.color_palette("mako", len(plot_df)))
    ax.set_title("Unsupervised TF-IDF + KMeans Function Clusters")
    ax.set_xlabel("Number of skills")
    ax.set_ylabel("Cluster label (top centroid terms)")
    for bar, size in zip(bars, plot_df["size"]):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2, f"{size}", va="center", fontsize=10)
    save_figure(fig, out_dir / "fig_09_cluster_overview")


def plot_cluster_scatter(frame: pd.DataFrame, embedding: np.ndarray, cluster_df: pd.DataFrame, out_dir: Path, sample_per_cluster: int) -> None:
    plot_frame = frame[frame["function_cluster"].notna()].copy()
    if plot_frame.empty or len(embedding) == 0:
        return
    plot_frame["svd_x"] = embedding[:, 0]
    plot_frame["svd_y"] = embedding[:, 1]

    sampled_parts = []
    for cluster_id, group in plot_frame.groupby("function_cluster"):
        sampled_parts.append(group.sample(n=min(sample_per_cluster, len(group)), random_state=RANDOM_STATE))
    sampled = pd.concat(sampled_parts, ignore_index=True)

    palette = make_color_palette(sampled["function_cluster"].nunique())
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    sns.scatterplot(
        data=sampled,
        x="svd_x",
        y="svd_y",
        hue="function_cluster",
        palette=palette,
        s=28,
        linewidth=0,
        alpha=0.75,
        ax=ax,
        legend=False,
    )
    ax.set_title("Cluster Map of Skill Functions (2D Truncated SVD Projection)")
    ax.set_xlabel("Latent semantic axis 1")
    ax.set_ylabel("Latent semantic axis 2")
    save_figure(fig, out_dir / "fig_10_cluster_scatter")


def plot_popularity_vs_stars(frame: pd.DataFrame, out_dir: Path) -> None:
    sampled = frame.sample(n=min(2500, len(frame)), random_state=RANDOM_STATE).copy()
    sampled["rule_short"] = sampled["function_rule"]
    fig, ax = plt.subplots(figsize=(10.8, 7.4))
    sns.scatterplot(
        data=sampled,
        x="downloads",
        y="stars",
        hue="risk_label",
        style="has_code_files",
        s=55,
        alpha=0.72,
        ax=ax,
    )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_title("Popularity Landscape: Downloads vs. Stars")
    ax.set_xlabel("Downloads (symlog)")
    ax.set_ylabel("Stars (symlog)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save_figure(fig, out_dir / "fig_11_popularity_vs_stars")


def build_summary(
    frame: pd.DataFrame,
    function_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    cluster_eval_df: pd.DataFrame,
    cluster_selection: dict[str, int],
    top_star_df: pd.DataFrame,
    rule_risk_df: pd.DataFrame,
    cluster_risk_df: pd.DataFrame,
) -> dict[str, Any]:
    owner_skill_counts = frame.groupby("owner_handle").size()
    risk_counts = frame["risk_label"].value_counts(dropna=False).to_dict()
    summary = {
        "dataset_size": int(len(frame)),
        "owner_count": int(frame["owner_handle"].fillna("null").nunique()),
        "median_skills_per_owner": float(owner_skill_counts.median()) if len(owner_skill_counts) else 0.0,
        "created_time_range": {
            "start": frame["created_dt"].min().isoformat() if frame["created_dt"].notna().any() else None,
            "end": frame["created_dt"].max().isoformat() if frame["created_dt"].notna().any() else None,
        },
        "updated_time_range": {
            "start": frame["updated_dt"].min().isoformat() if frame["updated_dt"].notna().any() else None,
            "end": frame["updated_dt"].max().isoformat() if frame["updated_dt"].notna().any() else None,
        },
        "engagement": {
            "downloads_mean": round(float(frame["downloads"].mean()), 3),
            "downloads_median": round(float(frame["downloads"].median()), 3),
            "stars_mean": round(float(frame["stars"].mean()), 3),
            "stars_median": round(float(frame["stars"].median()), 3),
            "comments_mean": round(float(frame["comments"].mean()), 3),
            "versions_mean": round(float(frame["versions"].mean()), 3),
        },
        "content_structure": {
            "has_primary_doc_share": round(float(frame["has_primary_doc"].mean()), 4),
            "has_text_content_share": round(float(frame["has_text_content"].mean()), 4),
            "has_code_files_share": round(float(frame["has_code_files"].mean()), 4),
            "has_examples_share": round(float(frame["has_examples"].mean()), 4),
        },
        "risk_distribution": risk_counts,
        "cluster_selection": {
            **cluster_selection,
            "metrics": cluster_eval_df.to_dict(orient="records"),
        },
        "top_rule_functions": function_df.head(10).to_dict(orient="records"),
        "top_clusters": cluster_df.head(10).to_dict(orient="records"),
        "top_star_skills": top_star_df.to_dict(orient="records"),
        "top_rule_risk_categories": rule_risk_df.head(10).to_dict(orient="records"),
        "top_cluster_risk_categories": cluster_risk_df.head(10).to_dict(orient="records"),
    }
    return summary


def write_markdown_report(summary: dict[str, Any], output_dir: Path) -> None:
    top_rule = summary["top_rule_functions"][:5]
    top_clusters = summary["top_clusters"][:5]
    top_star = summary["top_star_skills"][:10]
    top_risk_categories = summary["top_rule_risk_categories"][:8]
    lines = [
        "# ClawHub Basic Information Report",
        "",
        "## Dataset Overview",
        f"- Number of skills: `{summary['dataset_size']}`",
        f"- Number of owners: `{summary['owner_count']}`",
        f"- Median skills per owner: `{summary['median_skills_per_owner']:.2f}`",
        f"- Creation window: `{summary['created_time_range']['start']}` to `{summary['created_time_range']['end']}`",
        f"- Update window: `{summary['updated_time_range']['start']}` to `{summary['updated_time_range']['end']}`",
        "",
        "## Engagement Summary",
        f"- Mean downloads: `{summary['engagement']['downloads_mean']}`",
        f"- Median downloads: `{summary['engagement']['downloads_median']}`",
        f"- Mean stars: `{summary['engagement']['stars_mean']}`",
        f"- Median stars: `{summary['engagement']['stars_median']}`",
        f"- Mean comments: `{summary['engagement']['comments_mean']}`",
        f"- Mean version count: `{summary['engagement']['versions_mean']}`",
        "",
        "## Content Structure",
        f"- Share with primary doc: `{summary['content_structure']['has_primary_doc_share']:.2%}`",
        f"- Share with any text content: `{summary['content_structure']['has_text_content_share']:.2%}`",
        f"- Share with code files: `{summary['content_structure']['has_code_files_share']:.2%}`",
        f"- Share with examples: `{summary['content_structure']['has_examples_share']:.2%}`",
        "",
        "## Risk Distribution",
    ]
    for label, count in summary["risk_distribution"].items():
        lines.append(f"- `{label}`: `{count}`")
    lines.extend(
        [
            "",
        "## Cluster Model Selection",
            f"- Elbow-selected `k`: `{summary['cluster_selection']['elbow_k']}`",
            f"- Best silhouette `k`: `{summary['cluster_selection']['best_silhouette_k']}`",
            f"- Final selected `k`: `{summary['cluster_selection']['selected_k']}`",
        ]
    )
    lines.extend(["", "## Top Rule-based Function Categories"])
    for item in top_rule:
        lines.append(f"- `{item['function']}`: `{item['count']}` skills ({item['share']:.2%})")
    lines.extend(["", "## Top Unsupervised Clusters"])
    for item in top_clusters:
        lines.append(f"- Cluster `{item['cluster_id']}` (`{item['cluster_label']}`): `{item['size']}` skills")
    lines.extend(["", "## Top 10 Star Skills"])
    for item in top_star:
        lines.append(
            f"- `{item['display_name']}` (`{item['slug']}`): `{item['stars']}` stars, `{item['downloads']}` downloads, risk=`{item['risk_label']}`"
        )
    lines.extend(["", "## Highest Risk Shares by Rule-based Category"])
    for item in top_risk_categories:
        lines.append(
            f"- `{item['function_rule']}`: `{int(item['risky_skill_count'])}` risky skills / `{int(item['skill_count'])}` total (`{item['risky_share']:.2%}`)"
        )
    lines.extend(
        [
            "",
            "## Figure Index",
            "- `fig_01_time_distribution`: time distribution of creation and update activity",
            "- `fig_02_weekly_created_updated_install`: cumulative creation, update, and current installs by week",
            "- `fig_03_engagement_distribution`: log-scale distributions of downloads, stars, comments, and versions",
            "- `fig_04_download_distribution`: standalone downloads distribution on log1p scale",
            "- `fig_04_function_distribution`: rule-based function taxonomy distribution",
            "- `fig_05_function_engagement_heatmap`: engagement medians by function category",
            "- `fig_06_owner_concentration`: owner Lorenz curve and top-owner bar chart",
            "- `fig_07_content_structure`: content coverage and file-count distribution",
            "- `fig_08_cluster_selection`: elbow and silhouette diagnostics for k selection",
            "- `fig_09_cluster_overview`: unsupervised cluster sizes and top terms",
            "- `fig_10_cluster_scatter`: 2D semantic projection of clusters",
            "- `fig_11_popularity_vs_stars`: popularity scatter plot",
            "- `fig_12_rule_category_risk`: risky count/share by rule-based category",
            "- `fig_13_cluster_risk`: risky count/share by cluster",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    config = parse_args()
    paths = ensure_dirs(config.output_dir)
    configure_plot_style()

    frame = load_dataset(config.input_path)
    frame["function_rule"] = build_rule_taxonomy(frame)
    cluster_labels, cluster_df, embedding, cluster_eval_df, cluster_selection = run_text_clustering(frame, config)
    frame["function_cluster"] = cluster_labels
    cluster_label_lookup = cluster_df.set_index("cluster_id")["cluster_label"].to_dict()
    frame["function_cluster_label"] = frame["function_cluster"].map(cluster_label_lookup)

    weekly_df = plot_time_distribution(frame, paths["figures"])
    weekly_release_df = plot_weekly_created_updated_install(frame, paths["figures"])
    plot_engagement_distribution(frame, paths["figures"])
    plot_download_distribution(frame, paths["figures"])
    function_df = plot_function_distribution(frame, paths["figures"])
    heatmap_df = plot_function_engagement_heatmap(frame, paths["figures"])
    owner_df, top_owner_df = plot_owner_concentration(frame, paths["figures"])
    feature_df = plot_content_structure(frame, paths["figures"])
    plot_cluster_selection(cluster_eval_df, cluster_selection, paths["figures"])
    plot_cluster_overview(cluster_df, paths["figures"])
    plot_cluster_scatter(frame, embedding, cluster_df, paths["figures"], config.sample_per_cluster_scatter)
    plot_popularity_vs_stars(frame, paths["figures"])
    top_star_df = build_top_star_skills(frame)
    rule_risk_df = build_category_risk_stats(frame, "function_rule", "function_rule")
    cluster_risk_df = build_category_risk_stats(frame, "function_cluster_label", "function_cluster_label")
    plot_category_risk_stats(rule_risk_df, "function_rule", paths["figures"], "fig_12_rule_category_risk")
    plot_category_risk_stats(cluster_risk_df, "function_cluster_label", paths["figures"], "fig_13_cluster_risk", top_n=10)

    summary = build_summary(
        frame,
        function_df,
        cluster_df,
        cluster_eval_df,
        cluster_selection,
        top_star_df,
        rule_risk_df,
        cluster_risk_df,
    )
    json_dump(paths["root"] / "summary.json", summary)
    write_markdown_report(summary, paths["root"])

    save_dataframe(function_df, paths["tables"] / "function_distribution.csv")
    save_dataframe(heatmap_df, paths["tables"] / "function_engagement_medians.csv")
    save_dataframe(cluster_df, paths["tables"] / "cluster_summary.csv")
    save_dataframe(cluster_eval_df, paths["tables"] / "cluster_selection_metrics.csv")
    save_dataframe(weekly_df, paths["tables"] / "weekly_activity.csv")
    save_dataframe(weekly_release_df, paths["tables"] / "weekly_created_updated_install.csv")
    save_dataframe(owner_df, paths["tables"] / "owner_skill_counts.csv")
    save_dataframe(top_owner_df, paths["tables"] / "top_owners.csv")
    save_dataframe(feature_df, paths["tables"] / "content_feature_rates.csv")
    save_dataframe(top_star_df, paths["tables"] / "top_star_skills.csv")
    save_dataframe(rule_risk_df, paths["tables"] / "function_category_risk_stats.csv")
    save_dataframe(cluster_risk_df, paths["tables"] / "cluster_risk_stats.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
