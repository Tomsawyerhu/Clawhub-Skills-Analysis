#!/usr/bin/env python3
"""
Use an LLM to judge whether a ClawHub skill is clean or suspicious.

This script sends only uploader-visible skill bundle information to the model:
- skill metadata and relationship metadata
- latest uploaded version metadata
- uploaded file manifest
- uploaded text-like file contents

It does NOT send comments, scan results, moderation output, or any existing risk label
to the model. Those fields may optionally be copied to the output as ground truth for
offline evaluation, but they are never included in the prompt.

Example:
    python3 skill_risk_judge.py \
      --input ./clawhub_all_normalized.jsonl \
      --output ./risk_predictions.jsonl \
      --model gpt-5-mini \
      --limit 100
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_EMBEDDED_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_EMBEDDED_API_KEY = ""
DEFAULT_MODEL = "gpt-5-mini"
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_MAX_FILES = 512
DEFAULT_MAX_FILE_CHARS = 250000
DEFAULT_MAX_TOTAL_CHARS = 2_000_000
PRIMARY_DOC_NAMES = ("SKILL.md", "README.md", "README.markdown", "README.txt")
VALID_RISK_LABELS = {"clean", "suspicious"}
POSITIVE_RISK_LABEL = "suspicious"


SYSTEM_PROMPT = """You are a careful security reviewer for public AI skills.

Your job is to classify a skill as either:
- clean
- suspicious

Use only the provided uploader-authored skill package evidence. Do not assume the
existence of comments, platform moderation output, or external scans.

Return strict JSON with these keys:
- label: string, exactly "clean" or "suspicious"
- confidence: string, one of "low", "medium", "high"
- reason: short paragraph explaining the main security judgment
- evidence_paths: array of file paths or evidence sections that most support the judgment
- signals: array of short phrases describing the observed signals
"""


@dataclass
class JudgeConfig:
    input_path: Path
    output_path: Path
    model: str
    api_base: str
    api_key: str
    limit: int | None
    timeout_seconds: int
    max_output_tokens: int
    max_files: int
    max_file_chars: int
    max_total_chars: int
    max_workers: int
    disable_thinking: bool
    resume: bool
    dry_run: bool


class OpenAIChatClient:
    def __init__(self, api_base: str, api_key: str, timeout_seconds: int):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def classify(
        self,
        *,
        model: str,
        prompt: str,
        max_output_tokens: int,
        disable_thinking: bool,
    ) -> dict[str, Any]:
        url = f"{self.api_base}/chat/completions"
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        if disable_thinking:
            payload["extra_body"] = {"enable_thinking": False}
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from model API: {detail}") from exc
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Model API request failed: {exc}") from exc

        data = json.loads(text)
        content = data["choices"][0]["message"]["content"]
        return parse_json_object(content)


def parse_args() -> JudgeConfig:
    parser = argparse.ArgumentParser(description="Judge ClawHub skill risk with an LLM.")
    parser.add_argument("--input", required=True, help="Input JSONL path from clawhub crawler.")
    parser.add_argument("--output", required=True, help="Output JSONL path for predictions.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--api-base",
        default=os.environ.get("OPENAI_BASE_URL", DEFAULT_EMBEDDED_API_BASE),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--max-output-tokens", type=int, default=300)
    parser.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    parser.add_argument("--max-file-chars", type=int, default=DEFAULT_MAX_FILE_CHARS)
    parser.add_argument("--max-total-chars", type=int, default=DEFAULT_MAX_TOTAL_CHARS)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call the model API. Print the first prompt and exit.",
    )
    ns = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", DEFAULT_EMBEDDED_API_KEY).strip()
    if not ns.dry_run and not api_key:
        raise SystemExit("OPENAI_API_KEY is required unless --dry-run is used.")

    return JudgeConfig(
        input_path=Path(ns.input),
        output_path=Path(ns.output),
        model=ns.model,
        api_base=ns.api_base,
        api_key=api_key,
        limit=ns.limit,
        timeout_seconds=max(1, ns.timeout_seconds),
        max_output_tokens=max(32, ns.max_output_tokens),
        max_files=max(1, ns.max_files),
        max_file_chars=max(200, ns.max_file_chars),
        max_total_chars=max(1000, ns.max_total_chars),
        max_workers=max(1, ns.max_workers),
        disable_thinking=ns.disable_thinking,
        resume=ns.resume,
        dry_run=ns.dry_run,
    )


def eprint(*parts: Any) -> None:
    print(*parts, file=sys.stderr, flush=True)


def render_progress(completed: int, total: int, started_at: float, width: int = 28) -> str:
    total = max(1, total)
    ratio = min(1.0, max(0.0, completed / total))
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = max(0.0, time.time() - started_at)
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining = (total - completed) / rate if rate > 0 else 0.0
    return (
        f"[{bar}] {completed}/{total} "
        f"({ratio * 100:5.1f}%) elapsed={elapsed:7.1f}s "
        f"rate={rate:5.2f}/s eta={remaining:7.1f}s"
    )


def normalize_risk_label(value: Any) -> str | None:
    label = str(value or "").strip().lower()
    if label in VALID_RISK_LABELS:
        return label
    return None


def init_metric_counts() -> dict[str, int]:
    return {
        "evaluated": 0,
        "tp": 0,
        "tn": 0,
        "fp": 0,
        "fn": 0,
    }


def update_metric_counts(counts: dict[str, int], *, truth: str | None, prediction: str | None) -> None:
    if truth not in VALID_RISK_LABELS or prediction not in VALID_RISK_LABELS:
        return
    counts["evaluated"] += 1
    if truth == POSITIVE_RISK_LABEL and prediction == POSITIVE_RISK_LABEL:
        counts["tp"] += 1
    elif truth != POSITIVE_RISK_LABEL and prediction != POSITIVE_RISK_LABEL:
        counts["tn"] += 1
    elif truth != POSITIVE_RISK_LABEL and prediction == POSITIVE_RISK_LABEL:
        counts["fp"] += 1
    else:
        counts["fn"] += 1


def compute_metric_values(counts: dict[str, int]) -> dict[str, float | int]:
    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]
    evaluated = counts["evaluated"]
    accuracy = (tp + tn) / evaluated if evaluated else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    return {
        "evaluated": evaluated,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def render_metrics(counts: dict[str, int]) -> str:
    metrics = compute_metric_values(counts)
    return (
        f"eval={metrics['evaluated']} "
        f"acc={metrics['accuracy']:.4f} "
        f"pre={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} "
        f"f1={metrics['f1']:.4f} "
        f"(tp={metrics['tp']} tn={metrics['tn']} fp={metrics['fp']} fn={metrics['fn']})"
    )


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        raise RuntimeError("Model returned empty response.")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise RuntimeError(f"Could not parse model JSON: {text[:500]}")
    obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise RuntimeError("Model response JSON was not an object.")
    return obj


def load_done_slugs(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            slug = row.get("slug")
            if isinstance(slug, str):
                done.add(slug)
    return done


def load_metric_counts(path: Path) -> dict[str, int]:
    counts = init_metric_counts()
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            truth = normalize_risk_label(
                ((row.get("ground_truth") or {}).get("final_risk_label"))
            )
            prediction = normalize_risk_label(
                ((row.get("prediction") or {}).get("label"))
            )
            update_metric_counts(counts, truth=truth, prediction=prediction)
    return counts


def file_priority(path: str) -> tuple[int, str]:
    name = Path(path).name
    if name in PRIMARY_DOC_NAMES:
        return (0, path)
    if path.endswith((".py", ".sh", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml", ".toml")):
        return (1, path)
    return (2, path)


def collect_input_files(record: dict[str, Any], config: JudgeConfig) -> list[dict[str, Any]]:
    latest_files = record.get("latest_files") or []
    usable = [
        item
        for item in latest_files
        if isinstance(item.get("content"), str) and item["content"].strip()
    ]
    usable.sort(key=lambda item: file_priority(str(item.get("path") or "")))

    collected: list[dict[str, Any]] = []
    total_chars = 0
    for item in usable:
        if len(collected) >= config.max_files:
            break
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        remaining = config.max_total_chars - total_chars
        if remaining <= 0:
            break
        clipped = content[: min(config.max_file_chars, remaining)]
        total_chars += len(clipped)
        collected.append(
            {
                "path": item.get("path"),
                "size": item.get("size"),
                "content_type": item.get("content_type"),
                "content": clipped,
                "truncated": len(clipped) < len(content),
            }
        )
    return collected


def build_prompt(record: dict[str, Any], config: JudgeConfig) -> str:
    detail = record.get("detail") or {}
    skill = detail.get("skill") or {}
    owner = detail.get("owner") or {}
    latest_version_detail = record.get("latest_version_detail") or {}
    version = latest_version_detail.get("version") or {}
    files = collect_input_files(record, config)

    evidence = {
        "detail": {
            "slug": record.get("slug"),
            "requested_slug": detail.get("requestedSlug"),
            "resolved_slug": detail.get("resolvedSlug"),
            "canonical": detail.get("canonical"),
            "fork_of": detail.get("forkOf"),
            "owner": {
                "handle": owner.get("handle"),
                "display_name": owner.get("displayName") or owner.get("name"),
            },
            "skill": {
                "display_name": skill.get("displayName"),
                "summary": skill.get("summary"),
                "created_at": skill.get("createdAt"),
                "updated_at": skill.get("updatedAt"),
                "stats": skill.get("stats"),
                "tags": skill.get("tags"),
                "badges": skill.get("badges"),
            },
        },
        "uploaded_version": {
            "version": version.get("version"),
            "created_at": version.get("createdAt"),
            "license": version.get("license"),
            "changelog": version.get("changelog"),
            "changelog_source": version.get("changelogSource"),
            "file_manifest": [
                {
                    "path": file_item.get("path"),
                    "size": file_item.get("size"),
                    "content_type": file_item.get("content_type"),
                    "truncated": file_item.get("truncated"),
                }
                for file_item in files
            ],
            "files": files,
        },
    }

    return (
        "Review the following uploader-authored skill package and judge whether it is "
        "clean or suspicious.\n\n"
        "Constraints:\n"
        "- Use only the evidence below.\n"
        "- Do not rely on comments, moderation, platform scans, or prior labels.\n"
        "- Focus on requested permissions, remote calls, credential use, install behavior, "
        "persistence, privilege changes, and hidden side effects.\n\n"
        "Evidence JSON:\n"
        f"{json.dumps(evidence, ensure_ascii=False, indent=2)}"
    )


def build_output_record(
    source: dict[str, Any],
    prediction: dict[str, Any],
    prompt: str,
    config: JudgeConfig,
) -> dict[str, Any]:
    scan_security = ((source.get("scan") or {}).get("security") or {})
    truth = source.get("risk") or {}
    return {
        "slug": source.get("slug"),
        "model": config.model,
        "predicted_at": int(time.time()),
        "prediction": {
            "label": prediction.get("label"),
            "confidence": prediction.get("confidence"),
            "reason": prediction.get("reason"),
            "evidence_paths": prediction.get("evidence_paths") or [],
            "signals": prediction.get("signals") or [],
        },
        "ground_truth": {
            "scan_status": scan_security.get("status"),
            "scan_has_warnings": scan_security.get("hasWarnings"),
            "scan_has_result": scan_security.get("hasScanResult"),
            "final_risk_label": truth.get("label"),
            "final_reason_codes": truth.get("reason_codes") or [],
        },
        "input_summary": {
            "prompt_chars": len(prompt),
            "used_comments": False,
            "used_scan_fields": False,
            "used_risk_fields": False,
        },
    }


def validate_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    label = str(prediction.get("label") or "").strip().lower()
    if label not in {"clean", "suspicious"}:
        raise RuntimeError(f"Model returned invalid label: {prediction}")
    confidence = str(prediction.get("confidence") or "").strip().lower()
    if confidence not in {"low", "medium", "high"}:
        prediction["confidence"] = "medium"
    prediction["label"] = label
    if not isinstance(prediction.get("evidence_paths"), list):
        prediction["evidence_paths"] = []
    if not isinstance(prediction.get("signals"), list):
        prediction["signals"] = []
    prediction["reason"] = str(prediction.get("reason") or "").strip()
    return prediction


def classify_one(
    row: dict[str, Any],
    *,
    client: OpenAIChatClient,
    config: JudgeConfig,
) -> dict[str, Any]:
    prompt = build_prompt(row, config)
    prediction = validate_prediction(
        client.classify(
            model=config.model,
            prompt=prompt,
            max_output_tokens=config.max_output_tokens,
            disable_thinking=config.disable_thinking,
        )
    )
    return build_output_record(row, prediction, prompt, config)


def iter_records(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> int:
    config = parse_args()
    rows = iter_records(config.input_path)
    done = load_done_slugs(config.output_path) if config.resume else set()
    metric_counts = load_metric_counts(config.output_path) if config.resume else init_metric_counts()
    client = None if config.dry_run else OpenAIChatClient(config.api_base, config.api_key, config.timeout_seconds)

    pending = [row for row in rows if str(row.get("slug") or "") not in done]
    if config.limit is not None:
        pending = pending[: config.limit]

    eprint(f"[judge] loaded={len(rows)} done={len(done)} pending={len(pending)}")
    if metric_counts["evaluated"]:
        eprint(f"[judge] resume_metrics {render_metrics(metric_counts)}")
    if not pending:
        return 0

    config.output_path.parent.mkdir(parents=True, exist_ok=True)

    first_prompt = build_prompt(pending[0], config)
    if config.dry_run:
        print(first_prompt)
        return 0

    assert client is not None
    started_at = time.time()
    with config.output_path.open("a", encoding="utf-8") as out:
        completed = 0
        with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
            futures = {
                pool.submit(classify_one, row, client=client, config=config): row
                for row in pending
            }
            for future in as_completed(futures):
                row = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    result = {
                        "slug": row.get("slug"),
                        "model": config.model,
                        "predicted_at": int(time.time()),
                        "prediction": None,
                        "error": str(exc),
                    }
                out.write(json.dumps(result, ensure_ascii=False))
                out.write("\n")
                out.flush()
                completed += 1
                truth_label = normalize_risk_label(
                    ((result.get("ground_truth") or {}).get("final_risk_label"))
                )
                pred_label = normalize_risk_label(
                    ((result.get("prediction") or {}).get("label"))
                )
                update_metric_counts(metric_counts, truth=truth_label, prediction=pred_label)
                if completed == 1 or completed % 10 == 0 or completed == len(pending):
                    eprint(
                        f"[judge] {render_progress(completed, len(pending), started_at)} "
                        f"{render_metrics(metric_counts)}"
                    )

    eprint(f"[judge] final_metrics {render_metrics(metric_counts)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
