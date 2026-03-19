#!/usr/bin/env python3
"""
Safety analysis for ClawHub skills.

This script focuses on risk-related signals from the normalized dataset and
produces publication-style figures, tables, and a markdown report under the
target output directory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

CACHE_ROOT = Path(tempfile.gettempdir()) / "clawhub_safety_cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter


DEFAULT_INPUT = "data/clawhub_all_normalized.jsonl"
DEFAULT_OUTPUT_DIR = "safety"
RISK_ORDER = ["malicious", "suspicious", "clean", "pending", "error", "null"]
SCAN_ORDER = ["malicious", "suspicious", "clean", "pending", "error", "null"]
LLM_ORDER = ["malicious", "suspicious", "benign", "null"]
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze ClawHub safety signals and produce figures/tables.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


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


def save_figure(fig: plt.Figure, path_base: Path) -> None:
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def set_patch_alpha(ax: plt.Axes, alpha: float = 0.75) -> None:
    for patch in ax.patches:
        patch.set_alpha(alpha)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def ms_to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, unit="ms", utc=True, errors="coerce").dt.tz_convert(None)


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


def flatten_record(row: dict[str, Any]) -> dict[str, Any]:
    normalized = row.get("normalized") or {}
    identity = normalized.get("identity") or {}
    metadata = normalized.get("metadata") or {}
    stats = metadata.get("stats") or {}
    content = normalized.get("content") or {}
    risk = normalized.get("risk") or {}
    effectiveness = normalized.get("effectiveness") or {}
    title = safe_text(metadata.get("display_name") or content.get("title"))
    summary = safe_text(metadata.get("summary") or content.get("summary"))
    language = detect_language("\n".join(part for part in [title, summary] if part))

    errors = risk.get("errors") or []
    error_prefixes = [safe_text(item).split(":", 1)[0] for item in errors]

    return {
        "slug": identity.get("slug"),
        "owner_handle": identity.get("owner_handle"),
        "display_name": title,
        "summary": summary,
        "language": language,
        "created_at": metadata.get("created_at"),
        "updated_at": metadata.get("updated_at"),
        "downloads": float(stats.get("downloads") or 0),
        "stars": float(stats.get("stars") or 0),
        "comments": float(stats.get("comments") or 0),
        "versions": float(stats.get("versions") or 0),
        "risk_label": risk.get("label") or "null",
        "scan_status": risk.get("scan_status") or "null",
        "llm_verdict": risk.get("llm_verdict") or "null",
        "llm_confidence": risk.get("llm_confidence") or "null",
        "has_warnings": bool(risk.get("has_warnings")),
        "is_suspicious": bool(risk.get("is_suspicious")),
        "is_malware_blocked": bool(risk.get("is_malware_blocked")),
        "reason_codes": risk.get("reason_codes") or [],
        "reason_code_count": len(risk.get("reason_codes") or []),
        "error_count": len(errors),
        "error_prefixes": error_prefixes,
        "has_primary_doc": bool(content.get("has_primary_doc")),
        "has_text_content": bool(content.get("has_any_text_content")),
        "has_code_files": bool(content.get("has_code_files")),
        "has_examples": bool(content.get("has_examples")),
        "file_count": int(effectiveness.get("file_count") or 0),
        "content_file_count": int(effectiveness.get("content_file_count") or 0),
        "content_coverage": float(effectiveness.get("content_coverage") or 0.0),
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
    frame["is_high_risk"] = frame["risk_label"].isin(["suspicious", "malicious"])
    frame["log_downloads"] = np.log1p(frame["downloads"])
    frame["log_stars"] = np.log1p(frame["stars"])
    return frame


def ordered_value_counts(series: pd.Series, order: list[str], colname: str) -> pd.DataFrame:
    counts = series.value_counts(dropna=False).rename_axis(colname).reset_index(name="count")
    counts[colname] = counts[colname].astype(str)
    order_index = {value: idx for idx, value in enumerate(order)}
    counts["_sort"] = counts[colname].map(lambda x: order_index.get(x, len(order_index) + 100))
    return counts.sort_values(["_sort", "count"], ascending=[True, False]).drop(columns="_sort").reset_index(drop=True)


def plot_risk_distribution(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    risk_df = ordered_value_counts(frame["risk_label"], RISK_ORDER, "risk_label")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    sns.barplot(data=risk_df, x="risk_label", y="count", hue="risk_label", palette="colorblind", dodge=False, legend=False, ax=axes[0])
    set_patch_alpha(axes[0], 0.78)
    axes[0].set_title("Risk Label Distribution")
    axes[0].set_xlabel("Risk label")
    axes[0].set_ylabel("Number of skills")
    for patch, count in zip(axes[0].patches, risk_df["count"]):
        axes[0].text(patch.get_x() + patch.get_width() / 2, patch.get_height(), f"{int(count)}", ha="center", va="bottom", fontsize=10)

    axes[1].pie(risk_df["count"], labels=risk_df["risk_label"], autopct="%1.1f%%", startangle=90, colors=sns.color_palette("colorblind", len(risk_df)), wedgeprops={"alpha": 0.8, "linewidth": 0.8, "edgecolor": "white"})
    axes[1].set_title("Risk Label Share")

    save_figure(fig, out_dir / "fig_01_risk_distribution")
    return risk_df


def plot_scan_llm_matrix(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    matrix = frame.pivot_table(
        index="scan_status",
        columns="llm_verdict",
        values="slug",
        aggfunc="count",
        fill_value=0,
    )
    matrix = matrix.reindex(index=SCAN_ORDER, columns=LLM_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5, linecolor="white", cbar_kws={"label": "Skill count"}, ax=ax)
    ax.set_title("Scan Status vs. LLM Verdict")
    ax.set_xlabel("LLM verdict")
    ax.set_ylabel("Scan status")
    save_figure(fig, out_dir / "fig_02_scan_llm_matrix")
    return matrix.reset_index(names="scan_status")


def build_signal_consistency(frame: pd.DataFrame) -> pd.DataFrame:
    scan_flagged = frame["scan_status"].isin(["suspicious", "malicious"])
    llm_flagged = frame["llm_verdict"].isin(["suspicious", "malicious"])
    scan_clean = frame["scan_status"] == "clean"
    llm_benign = frame["llm_verdict"] == "benign"
    missing_any = (frame["scan_status"] == "null") | (frame["llm_verdict"] == "null")

    rows = [
        {"bucket": "both_flagged", "count": int((scan_flagged & llm_flagged).sum())},
        {"bucket": "scan_only_flagged", "count": int((scan_flagged & llm_benign).sum())},
        {"bucket": "llm_only_flagged", "count": int((scan_clean & llm_flagged).sum())},
        {"bucket": "benign_agreement", "count": int((scan_clean & llm_benign).sum())},
        {"bucket": "missing_any_signal", "count": int(missing_any.sum())},
    ]
    return pd.DataFrame(rows)


def plot_reason_codes(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    counter = Counter()
    for items in frame["reason_codes"]:
        counter.update(str(item) for item in items)
    reason_df = pd.DataFrame(counter.most_common(12), columns=["reason_code", "count"])
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    sns.barplot(data=reason_df, y="reason_code", x="count", hue="reason_code", palette="crest", dodge=False, legend=False, ax=ax)
    set_patch_alpha(ax, 0.8)
    ax.set_title("Top Risk Reason Codes")
    ax.set_xlabel("Number of skills")
    ax.set_ylabel("Reason code")
    save_figure(fig, out_dir / "fig_03_reason_codes")
    return reason_df


def plot_error_prefixes(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    counter = Counter()
    for items in frame["error_prefixes"]:
        counter.update(str(item) for item in items)
    error_df = pd.DataFrame(counter.most_common(12), columns=["error_prefix", "count"])
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    sns.barplot(data=error_df, y="error_prefix", x="count", hue="error_prefix", palette="blend:#d9e2ec,#486581", dodge=False, legend=False, ax=ax)
    set_patch_alpha(ax, 0.8)
    ax.set_title("Top Risk Fetch / Scan Error Sources")
    ax.set_xlabel("Occurrences")
    ax.set_ylabel("Error prefix")
    save_figure(fig, out_dir / "fig_04_error_prefixes")
    return error_df


def plot_risk_by_language(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    lang_df = (
        frame.groupby("language")
        .agg(
            skill_count=("slug", "count"),
            suspicious_count=("is_high_risk", "sum"),
        )
        .reset_index()
    )
    lang_df["high_risk_rate"] = lang_df["suspicious_count"] / lang_df["skill_count"]
    lang_df = lang_df.sort_values("skill_count", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.barplot(data=lang_df, x="language", y="skill_count", hue="language", palette="colorblind", dodge=False, legend=False, ax=axes[0])
    set_patch_alpha(axes[0], 0.78)
    axes[0].set_title("Language Distribution")
    axes[0].set_xlabel("Language")
    axes[0].set_ylabel("Number of skills")

    sns.barplot(data=lang_df, x="language", y="high_risk_rate", hue="language", palette="colorblind", dodge=False, legend=False, ax=axes[1])
    set_patch_alpha(axes[1], 0.78)
    axes[1].set_title("High-risk Rate by Language")
    axes[1].set_xlabel("Language")
    axes[1].set_ylabel("Share of suspicious or malicious skills")
    axes[1].set_ylim(0, min(1.0, max(0.05, float(lang_df["high_risk_rate"].max()) * 1.15)))

    save_figure(fig, out_dir / "fig_05_risk_by_language")
    return lang_df


def plot_content_risk_rates(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    derived = {
        "code files present": frame["has_code_files"],
        "primary doc present": frame["has_primary_doc"],
        "examples present": frame["has_examples"],
        "warnings flag present": frame["has_warnings"],
        "any fetch or scan error": frame["error_count"] > 0,
        "scan result missing": frame["scan_status"] == "null",
        "llm verdict missing": frame["llm_verdict"] == "null",
        "scan flagged suspicious": frame["scan_status"].isin(["suspicious", "malicious"]),
        "llm flagged suspicious": frame["llm_verdict"].isin(["suspicious", "malicious"]),
        "file_count >= 5": frame["file_count"] >= 5,
        "content_coverage >= 0.8": frame["content_coverage"] >= 0.8,
        "downloads >= 100": frame["downloads"] >= 100,
        "stars >= 1": frame["stars"] >= 1,
        "versions >= 3": frame["versions"] >= 3,
        "language is english": frame["language"] == "en",
        "language is chinese": frame["language"] == "zh",
    }

    rows = []
    for feature_name, mask in derived.items():
        mask = mask.fillna(False).astype(bool)
        support_true = int(mask.sum())
        support_false = int((~mask).sum())
        if support_true == 0 or support_false == 0:
            continue
        rate_true = float(frame.loc[mask, "is_high_risk"].mean())
        rate_false = float(frame.loc[~mask, "is_high_risk"].mean())
        rows.append(
            {
                "feature": feature_name,
                "support_true": support_true,
                "support_false": support_false,
                "high_risk_rate_true": rate_true,
                "high_risk_rate_false": rate_false,
                "risk_rate_diff": rate_true - rate_false,
                "risk_rate_lift": rate_true / max(rate_false, 1e-9),
            }
        )

    feature_df = pd.DataFrame(rows).sort_values("risk_rate_diff", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    plot_df = feature_df.sort_values("risk_rate_diff", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot_df))

    axes[0].hlines(y=y, xmin=plot_df["high_risk_rate_false"], xmax=plot_df["high_risk_rate_true"], color="#A0AEC0", linewidth=2.2, alpha=0.75)
    axes[0].scatter(plot_df["high_risk_rate_false"], y, s=58, color="#94A3B8", alpha=0.85, label="Feature absent")
    axes[0].scatter(plot_df["high_risk_rate_true"], y, s=74, color="#1F77B4", alpha=0.8, label="Feature present")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(plot_df["feature"])
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_xlabel("High-risk rate")
    axes[0].set_ylabel("")
    axes[0].set_title("Feature Presence vs. Absence")
    axes[0].legend(loc="lower right", frameon=True)

    bar_colors = ["#C44E52" if value > 0 else "#4C72B0" for value in plot_df["risk_rate_diff"]]
    axes[1].barh(plot_df["feature"], plot_df["risk_rate_diff"], color=bar_colors, alpha=0.72)
    axes[1].axvline(0, color="#475569", linewidth=1.1)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].set_xlabel("Risk-rate difference")
    axes[1].set_ylabel("")
    axes[1].set_title("Incremental High-risk Association")

    for ax in axes:
        ax.tick_params(axis="x", rotation=28)
        for label in ax.get_xticklabels():
            label.set_ha("right")

    save_figure(fig, out_dir / "fig_06_content_risk_rates")
    return feature_df


def plot_weekly_risk_activity(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    weekly = (
        frame.groupby(["created_week", "risk_label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=RISK_ORDER, fill_value=0)
        .sort_index()
    )
    weekly.index = weekly.index.astype(str)

    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    colors = sns.color_palette("Spectral", len(weekly.columns))
    for column, color in zip(weekly.columns, colors):
        ax.plot(weekly.index, weekly[column], marker="o", linewidth=2.1, label=column, color=color, alpha=0.8)
    ax.set_title("Weekly Creation Activity by Risk Label")
    ax.set_xlabel("Creation week")
    ax.set_ylabel("Number of created skills")
    ax.tick_params(axis="x", rotation=35)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.legend(loc="upper left", ncol=3)
    save_figure(fig, out_dir / "fig_07_weekly_risk_activity")
    return weekly.reset_index(names="created_week")


def plot_engagement_by_risk(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    keep_labels = [label for label in RISK_ORDER if label in set(frame["risk_label"])]
    sampled = frame[frame["risk_label"].isin(keep_labels)].copy()
    sampled["risk_label"] = pd.Categorical(sampled["risk_label"], categories=keep_labels, ordered=True)
    summary = (
        sampled.groupby("risk_label")
        .agg(
            count=("slug", "count"),
            downloads_median=("downloads", "median"),
            stars_median=("stars", "median"),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    sns.boxplot(data=sampled, x="risk_label", y="log_downloads", hue="risk_label", order=keep_labels, palette="colorblind", dodge=False, legend=False, ax=axes[0], showfliers=False, saturation=0.75)
    axes[0].set_title("Downloads by Risk Label")
    axes[0].set_xlabel("Risk label")
    axes[0].set_ylabel("log(1 + downloads)")
    axes[0].tick_params(axis="x", rotation=25)

    sns.boxplot(data=sampled, x="risk_label", y="log_stars", hue="risk_label", order=keep_labels, palette="colorblind", dodge=False, legend=False, ax=axes[1], showfliers=False, saturation=0.75)
    axes[1].set_title("Stars by Risk Label")
    axes[1].set_xlabel("Risk label")
    axes[1].set_ylabel("log(1 + stars)")
    axes[1].tick_params(axis="x", rotation=25)

    save_figure(fig, out_dir / "fig_08_engagement_by_risk")
    return summary


def plot_owner_risk_concentration(frame: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    owner_df = (
        frame.groupby("owner_handle")
        .agg(
            skill_count=("slug", "count"),
            high_risk_count=("is_high_risk", "sum"),
        )
        .reset_index()
    )
    owner_df["high_risk_rate"] = owner_df["high_risk_count"] / owner_df["skill_count"]
    owner_df = owner_df[owner_df["high_risk_count"] > 0].copy()
    top_owner_df = owner_df.sort_values(["high_risk_count", "high_risk_rate"], ascending=[False, False]).head(15).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    sns.barplot(data=top_owner_df, y="owner_handle", x="high_risk_count", hue="owner_handle", palette="blend:#dceefb,#2b6cb0", dodge=False, legend=False, ax=axes[0])
    set_patch_alpha(axes[0], 0.8)
    axes[0].set_title("Owners with the Most High-risk Skills")
    axes[0].set_xlabel("High-risk skill count")
    axes[0].set_ylabel("Owner")

    sns.scatterplot(data=owner_df.sample(n=min(1500, len(owner_df)), random_state=RANDOM_STATE), x="skill_count", y="high_risk_rate", s=45, alpha=0.5, color="#4C72B0", edgecolor=None, ax=axes[1])
    axes[1].set_xscale("symlog", linthresh=1)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Owner-level High-risk Rate")
    axes[1].set_xlabel("Total skill count (symlog)")
    axes[1].set_ylabel("High-risk share")

    save_figure(fig, out_dir / "fig_09_owner_risk_concentration")
    return top_owner_df


def build_summary(
    frame: pd.DataFrame,
    risk_df: pd.DataFrame,
    consistency_df: pd.DataFrame,
    reason_df: pd.DataFrame,
    error_df: pd.DataFrame,
    lang_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    top_owner_df: pd.DataFrame,
) -> dict[str, Any]:
    risk_lookup = dict(zip(risk_df["risk_label"], risk_df["count"]))
    summary = {
        "dataset_size": int(len(frame)),
        "high_risk_share": float(frame["is_high_risk"].mean()),
        "risk_distribution": risk_df.to_dict(orient="records"),
        "scan_missing_share": float((frame["scan_status"] == "null").mean()),
        "llm_missing_share": float((frame["llm_verdict"] == "null").mean()),
        "warnings_share": float(frame["has_warnings"].mean()),
        "malware_blocked_count": int(frame["is_malware_blocked"].sum()),
        "created_week_range": {
            "start": str(frame["created_week"].dropna().min()) if frame["created_week"].notna().any() else None,
            "end": str(frame["created_week"].dropna().max()) if frame["created_week"].notna().any() else None,
        },
        "top_reason_codes": reason_df.head(10).to_dict(orient="records"),
        "top_error_prefixes": error_df.head(10).to_dict(orient="records"),
        "signal_consistency": consistency_df.to_dict(orient="records"),
        "language_risk": lang_df.to_dict(orient="records"),
        "content_feature_risk": feature_df.to_dict(orient="records"),
        "top_high_risk_owners": top_owner_df.to_dict(orient="records"),
        "headline": {
            "suspicious_count": int(risk_lookup.get("suspicious", 0)),
            "malicious_count": int(risk_lookup.get("malicious", 0)),
            "clean_count": int(risk_lookup.get("clean", 0)),
            "null_count": int(risk_lookup.get("null", 0)),
        },
    }
    return summary


def write_report(summary: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# ClawHub Safety Analysis",
        "",
        "## Dataset Overview",
        f"- Number of skills: `{summary['dataset_size']}`",
        f"- High-risk share (`suspicious` + `malicious`): `{summary['high_risk_share']:.2%}`",
        f"- Missing scan-status share: `{summary['scan_missing_share']:.2%}`",
        f"- Missing LLM-verdict share: `{summary['llm_missing_share']:.2%}`",
        f"- Warning-flag share: `{summary['warnings_share']:.2%}`",
        f"- Malware-blocked count: `{summary['malware_blocked_count']}`",
        f"- Creation week range: `{summary['created_week_range']['start']}` to `{summary['created_week_range']['end']}`",
        "",
        "## Headline Counts",
        f"- `suspicious`: `{summary['headline']['suspicious_count']}`",
        f"- `malicious`: `{summary['headline']['malicious_count']}`",
        f"- `clean`: `{summary['headline']['clean_count']}`",
        f"- `null`: `{summary['headline']['null_count']}`",
        "",
        "## Top Reason Codes",
    ]
    for item in summary["top_reason_codes"][:8]:
        lines.append(f"- `{item['reason_code']}`: `{item['count']}`")
    lines.extend(["", "## Top Error Prefixes"])
    for item in summary["top_error_prefixes"][:8]:
        lines.append(f"- `{item['error_prefix']}`: `{item['count']}`")
    lines.extend(["", "## Signal Consistency"])
    for item in summary["signal_consistency"]:
        lines.append(f"- `{item['bucket']}`: `{item['count']}`")
    lines.extend(["", "## Language-level High-risk Rates"])
    for item in summary["language_risk"]:
        lines.append(
            f"- `{item['language']}`: `{item['high_risk_rate']:.2%}` high-risk ({item['suspicious_count']}` / `{item['skill_count']}`)"
        )
    lines.extend(
        [
            "",
            "## Figure Index",
            "- `fig_01_risk_distribution`: overall risk-label counts and shares",
            "- `fig_02_scan_llm_matrix`: agreement / disagreement between scan status and LLM verdict",
            "- `fig_03_reason_codes`: top risk reason codes",
            "- `fig_04_error_prefixes`: dominant fetch / moderation / scan error sources",
            "- `fig_05_risk_by_language`: volume and high-risk rate by language",
            "- `fig_06_content_risk_rates`: high-risk rate by content/safety feature",
            "- `fig_07_weekly_risk_activity`: weekly creation activity by risk label",
            "- `fig_08_engagement_by_risk`: downloads and stars by risk label",
            "- `fig_09_owner_risk_concentration`: concentration of high-risk owners",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ns = parse_args()
    output_dir = Path(ns.output_dir)
    paths = ensure_dirs(output_dir)
    configure_plot_style()

    frame = load_dataset(Path(ns.input))

    risk_df = plot_risk_distribution(frame, paths["figures"])
    scan_llm_df = plot_scan_llm_matrix(frame, paths["figures"])
    consistency_df = build_signal_consistency(frame)
    reason_df = plot_reason_codes(frame, paths["figures"])
    error_df = plot_error_prefixes(frame, paths["figures"])
    lang_df = plot_risk_by_language(frame, paths["figures"])
    feature_df = plot_content_risk_rates(frame, paths["figures"])
    weekly_df = plot_weekly_risk_activity(frame, paths["figures"])
    engagement_df = plot_engagement_by_risk(frame, paths["figures"])
    top_owner_df = plot_owner_risk_concentration(frame, paths["figures"])

    save_dataframe(risk_df, paths["tables"] / "risk_label_distribution.csv")
    save_dataframe(scan_llm_df, paths["tables"] / "scan_llm_matrix.csv")
    save_dataframe(consistency_df, paths["tables"] / "signal_consistency.csv")
    save_dataframe(reason_df, paths["tables"] / "reason_code_counts.csv")
    save_dataframe(error_df, paths["tables"] / "error_prefix_counts.csv")
    save_dataframe(lang_df, paths["tables"] / "language_risk_distribution.csv")
    save_dataframe(feature_df, paths["tables"] / "content_risk_rates.csv")
    save_dataframe(weekly_df, paths["tables"] / "weekly_risk_activity.csv")
    save_dataframe(engagement_df, paths["tables"] / "engagement_by_risk_summary.csv")
    save_dataframe(top_owner_df, paths["tables"] / "top_high_risk_owners.csv")

    summary = build_summary(frame, risk_df, consistency_df, reason_df, error_df, lang_df, feature_df, top_owner_df)
    json_dump(paths["root"] / "summary.json", summary)
    write_report(summary, paths["root"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
