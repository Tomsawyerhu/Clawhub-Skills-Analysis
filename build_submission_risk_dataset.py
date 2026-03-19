#!/usr/bin/env python3
"""
Build a submission-time binary risk dataset from normalized ClawHub records.

Positive class:
- risk.label in {"suspicious", "malicious"}
- keep all reason codes by default; optional filtering can drop selected codes

Negative class:
- risk.label == "clean"
- ranked by stars and downloads, then sampled up to the requested ratio

The exported dataset keeps popularity fields for audit/selection, but the paired
training script only uses submission-time fields for modeling.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_INPUT = "data/clawhub_all_normalized.jsonl"
DEFAULT_OUTPUT_DIR = "risk_submission_dataset"
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a binary submission-time risk dataset from ClawHub normalized records.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--negative-ratio", type=float, default=1.0, help="Number of clean samples per positive sample.")
    parser.add_argument("--min-summary-chars", type=int, default=20)
    parser.add_argument("--min-text-chars", type=int, default=40)
    parser.add_argument("--max-doc-chars", type=int, default=12000)
    parser.add_argument(
        "--drop-reason-code",
        action="append",
        default=[],
        help="Optional risk reason code to exclude from positive-label eligibility. Can be repeated.",
    )
    return parser.parse_args()


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def extract_tag_values(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, dict):
        return [safe_text(key) for key in raw_tags.keys()]
    if isinstance(raw_tags, list):
        return [safe_text(item) for item in raw_tags]
    return []


def normalize_space(text: str) -> str:
    return " ".join(safe_text(text).split())


def percentile_rank(series: pd.Series) -> pd.Series:
    if len(series) == 0:
        return pd.Series(dtype=float)
    return series.rank(method="average", pct=True)


def build_submission_components(normalized: dict[str, Any], max_doc_chars: int) -> dict[str, str]:
    metadata = normalized.get("metadata") or {}
    content = normalized.get("content") or {}
    primary_doc = content.get("primary_doc") or {}
    file_manifest = content.get("file_manifest") or []
    file_paths = [safe_text(item.get("path")) for item in file_manifest if safe_text(item.get("path"))]
    return {
        "name_text": normalize_space(safe_text(metadata.get("display_name")) or safe_text(content.get("title"))),
        "summary_text": normalize_space(safe_text(metadata.get("summary")) or safe_text(content.get("summary"))),
        "tags_text": normalize_space(" ".join(extract_tag_values(metadata.get("tags") or content.get("tags")))),
        "changelog_text": normalize_space(safe_text(content.get("changelog"))),
        "file_paths_text": normalize_space("\n".join(file_paths[:200])),
        "primary_doc_text": normalize_space(safe_text(primary_doc.get("content"))[:max_doc_chars]),
    }


def flatten_record(row: dict[str, Any], max_doc_chars: int, dropped_reason_codes: set[str]) -> dict[str, Any]:
    normalized = row.get("normalized") or {}
    identity = normalized.get("identity") or {}
    metadata = normalized.get("metadata") or {}
    stats = metadata.get("stats") or {}
    content = normalized.get("content") or {}
    risk = normalized.get("risk") or {}
    effectiveness = normalized.get("effectiveness") or {}
    primary_doc = content.get("primary_doc") or {}
    file_manifest = content.get("file_manifest") or []
    tags = extract_tag_values(metadata.get("tags") or content.get("tags"))
    directories = content.get("directories") or []

    file_paths = [safe_text(item.get("path")) for item in file_manifest if safe_text(item.get("path"))]
    script_suffixes = {".py", ".sh", ".js", ".ts", ".tsx", ".jsx", ".rb", ".go", ".rs", ".java", ".php"}
    script_file_count = sum(1 for path in file_paths if Path(path).suffix.lower() in script_suffixes)
    max_path_depth = max((len(Path(path).parts) for path in file_paths), default=0)
    remaining_reason_codes = [code for code in (risk.get("reason_codes") or []) if code not in dropped_reason_codes]
    components = build_submission_components(normalized, max_doc_chars=max_doc_chars)
    submission_text = normalize_space(
        "\n".join(
            part
            for part in [
                components["name_text"],
                components["summary_text"],
                components["tags_text"],
                components["changelog_text"],
                components["file_paths_text"],
                components["primary_doc_text"],
            ]
            if part
        )
    )

    return {
        "slug": identity.get("slug"),
        "owner_handle": identity.get("owner_handle"),
        "display_name": safe_text(metadata.get("display_name") or content.get("title")),
        "summary": safe_text(metadata.get("summary") or content.get("summary")),
        "tags": tags,
        "tags_joined": " | ".join(tags),
        "changelog": safe_text(content.get("changelog")),
        "name_text": components["name_text"],
        "summary_text": components["summary_text"],
        "tags_text": components["tags_text"],
        "changelog_text": components["changelog_text"],
        "file_paths_text": components["file_paths_text"],
        "primary_doc_text": components["primary_doc_text"],
        "primary_doc_path": primary_doc.get("path"),
        "primary_doc_chars": len(safe_text(primary_doc.get("content"))),
        "submission_text": submission_text,
        "submission_text_chars": len(submission_text),
        "title_chars": len(safe_text(metadata.get("display_name") or content.get("title")).strip()),
        "summary_chars": len(safe_text(metadata.get("summary") or content.get("summary")).strip()),
        "risk_label": risk.get("label") or "null",
        "all_reason_codes": risk.get("reason_codes") or [],
        "remaining_reason_codes": remaining_reason_codes,
        "downloads": float(stats.get("downloads") or 0),
        "stars": float(stats.get("stars") or 0),
        "comments": float(stats.get("comments") or 0),
        "versions": float(stats.get("versions") or 0),
        "has_primary_doc": bool(content.get("has_primary_doc")),
        "has_text_content": bool(content.get("has_any_text_content")),
        "has_code_files": bool(content.get("has_code_files")),
        "has_examples": bool(content.get("has_examples")),
        "file_count": int(effectiveness.get("file_count") or 0),
        "content_file_count": int(effectiveness.get("content_file_count") or 0),
        "content_coverage": float(effectiveness.get("content_coverage") or 0.0),
        "file_manifest_count": len(file_manifest),
        "directory_count": len(directories),
        "script_file_count": script_file_count,
        "max_path_depth": max_path_depth,
    }


def load_dataset(path: Path, max_doc_chars: int, dropped_reason_codes: set[str]) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(
                flatten_record(
                    json.loads(line),
                    max_doc_chars=max_doc_chars,
                    dropped_reason_codes=dropped_reason_codes,
                )
            )
    return pd.DataFrame(rows)


def apply_quality_filter(frame: pd.DataFrame, min_summary_chars: int, min_text_chars: int) -> pd.DataFrame:
    mask = (
        (frame["title_chars"] >= 4)
        & (frame["summary_chars"] >= min_summary_chars)
        & (frame["submission_text_chars"] >= min_text_chars)
        & ((frame["has_primary_doc"]) | (frame["has_text_content"]) | (frame["file_manifest_count"] >= 1))
    )
    return frame[mask].copy()


def score_clean_priority(clean_df: pd.DataFrame) -> pd.Series:
    downloads_rank = percentile_rank(clean_df["downloads"])
    stars_rank = percentile_rank(clean_df["stars"])
    comments_rank = percentile_rank(clean_df["comments"])
    versions_rank = percentile_rank(clean_df["versions"])
    return 0.5 * downloads_rank + 0.35 * stars_rank + 0.1 * comments_rank + 0.05 * versions_rank


def build_binary_dataset(frame: pd.DataFrame, negative_ratio: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    positive_mask = frame["risk_label"].isin(["suspicious", "malicious"]) & frame["remaining_reason_codes"].map(bool)
    positive_df = frame[positive_mask].copy()
    positive_df["label"] = 1
    positive_df["label_text"] = "risky"

    clean_df = frame[frame["risk_label"] == "clean"].copy()
    clean_df["clean_priority_score"] = score_clean_priority(clean_df)
    clean_df = clean_df.sort_values(["clean_priority_score", "stars", "downloads"], ascending=False).reset_index(drop=True)

    target_negative_count = min(len(clean_df), int(math.ceil(len(positive_df) * max(0.0, negative_ratio))))
    negative_df = clean_df.head(target_negative_count).copy()
    negative_df["label"] = 0
    negative_df["label_text"] = "clean"

    dataset = pd.concat([positive_df, negative_df], ignore_index=True)
    dataset = dataset.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    summary = {
        "positive_count": int(len(positive_df)),
        "negative_count": int(len(negative_df)),
        "dataset_size": int(len(dataset)),
        "positive_rate": float(len(positive_df) / len(dataset)) if len(dataset) else 0.0,
        "negative_rate": float(len(negative_df) / len(dataset)) if len(dataset) else 0.0,
        "requested_negative_ratio": float(negative_ratio),
        "achieved_negative_ratio": float(len(negative_df) / len(positive_df)) if len(positive_df) else 0.0,
        "available_clean_count": int(len(clean_df)),
        "positive_reason_counts": (
            pd.Series([code for items in positive_df["remaining_reason_codes"] for code in items]).value_counts().to_dict()
            if len(positive_df)
            else {}
        ),
        "clean_selection_priority_top10": negative_df[["slug", "stars", "downloads", "clean_priority_score"]].head(10).to_dict(orient="records"),
    }
    return dataset, summary


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in df.to_dict(orient="records"):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ns = parse_args()
    output_dir = Path(ns.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dropped_reason_codes = set(ns.drop_reason_code)

    frame = load_dataset(
        Path(ns.input),
        max_doc_chars=ns.max_doc_chars,
        dropped_reason_codes=dropped_reason_codes,
    )
    filtered = apply_quality_filter(frame, ns.min_summary_chars, ns.min_text_chars)
    dataset, summary = build_binary_dataset(filtered, ns.negative_ratio)

    write_jsonl(dataset, output_dir / "submission_risk_balanced.jsonl")
    dataset.to_csv(output_dir / "submission_risk_balanced.csv", index=False)
    write_jsonl(dataset, output_dir / "submission_risk_binary.jsonl")
    dataset.to_csv(output_dir / "submission_risk_binary.csv", index=False)

    audit = {
        "raw_count": int(len(frame)),
        "quality_filtered_count": int(len(filtered)),
        **summary,
        "dropped_reason_codes": sorted(dropped_reason_codes),
        "selection_policy": {
            "positive": "risk.label in {suspicious, malicious} and at least one retained reason code remains",
            "negative": "risk.label == clean ranked by stars/downloads/comments/versions priority",
        },
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
