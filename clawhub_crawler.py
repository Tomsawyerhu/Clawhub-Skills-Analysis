#!/usr/bin/env python3
"""
Crawler for ClawHub public skills.

What it fetches per public skill:
- registry metadata
- latest version metadata
- latest text file contents
- public comments
- normalized scan/security signals
- public moderation details when available

Data is written as JSONL, one record per skill. The script is resumable:
existing slugs found in the output file are skipped on subsequent runs.

Example:
    python scripts/clawhub_crawler.py \
      --output /tmp/clawhub_skills.jsonl \
      --limit 100 \
      --max-workers 8

Notes:
- Public data only. Hidden skills and owner-only moderation details are not available.
- Comments are fetched through a public Convex query and are limited by `--comments-limit`.
- File contents are fetched only for text-like files within `--max-file-bytes`.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib import error, parse, request


CONVEX_QUERY_URL = "https://wry-manatee-359.convex.cloud/api/query"
HTTP_API_BASE = "https://wry-manatee-359.convex.site/api/v1"
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MAX_RETRIES = 4
DEFAULT_MAX_WORKERS = 12
DEFAULT_PAGE_SIZE = 200
DEFAULT_COMMENTS_LIMIT = 200
DEFAULT_MAX_FILE_BYTES = 200 * 1024
DEFAULT_REQUESTS_PER_SECOND = 4.0
TEXT_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".sh",
    ".bash",
    ".zsh",
    ".fish",
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".sql",
    ".html",
    ".htm",
    ".css",
    ".xml",
    ".csv",
}
CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".sh",
    ".bash",
    ".zsh",
    ".fish",
}
PRIMARY_DOC_CANDIDATES = (
    "SKILL.md",
    "README.md",
    "README.markdown",
    "README.txt",
    "docs/usage.md",
    "docs/README.md",
)


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int, body: str | None = None):
        super().__init__(f"HTTP {status} for {url}")
        self.url = url
        self.status = status
        self.body = body


@dataclass
class CrawlConfig:
    output: Path
    limit: int | None
    max_workers: int
    page_size: int
    requests_per_second: float
    comments_limit: int
    max_file_bytes: int
    fetch_comments: bool
    fetch_files: bool
    fetch_scan: bool
    fetch_moderation: bool
    resume: bool
    verbose: bool


class HttpClient:
    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        requests_per_second: float = DEFAULT_REQUESTS_PER_SECOND,
    ):
        self.timeout = timeout
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self.requests_per_second = requests_per_second if requests_per_second > 0 else 0.0
        self._next_request_at = 0.0

    def _wait_for_rate_limit_slot(self) -> None:
        if self.requests_per_second <= 0:
            return
        min_interval = 1.0 / self.requests_per_second
        with self._lock:
            now = time.monotonic()
            if now < self._next_request_at:
                time.sleep(self._next_request_at - now)
                now = time.monotonic()
            self._next_request_at = now + min_interval

    def _request(
        self,
        url: str,
        *,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        expected_statuses: Iterable[int] = (200,),
    ) -> tuple[int, bytes]:
        req = request.Request(url, data=body, headers=headers or {}, method=method)
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                self._wait_for_rate_limit_slot()
                with request.urlopen(req, timeout=self.timeout) as resp:
                    payload = resp.read()
                    if resp.status not in expected_statuses:
                        raise HttpError(url, resp.status, payload.decode("utf-8", errors="replace"))
                    return resp.status, payload
            except error.HTTPError as exc:
                payload = exc.read()
                if exc.code in expected_statuses:
                    return exc.code, payload
                if exc.code in {400, 401, 403, 404, 410}:
                    raise HttpError(url, exc.code, payload.decode("utf-8", errors="replace")) from exc
                last_error = HttpError(url, exc.code, payload.decode("utf-8", errors="replace"))
            except Exception as exc:  # noqa: BLE001
                last_error = exc

            sleep_for = 0.5 * (2**attempt)
            time.sleep(sleep_for)

        if isinstance(last_error, HttpError):
            raise last_error
        raise RuntimeError(f"Request failed for {url}: {last_error}")

    def get_json(self, url: str, *, expected_statuses: Iterable[int] = (200,)) -> tuple[int, Any]:
        status, payload = self._request(
            url,
            method="GET",
            headers={"Accept": "application/json"},
            expected_statuses=expected_statuses,
        )
        text = payload.decode("utf-8", errors="replace")
        return status, json.loads(text)

    def get_text(self, url: str, *, expected_statuses: Iterable[int] = (200,)) -> tuple[int, str]:
        status, payload = self._request(
            url,
            method="GET",
            headers={"Accept": "text/plain, application/json;q=0.9, */*;q=0.8"},
            expected_statuses=expected_statuses,
        )
        return status, payload.decode("utf-8", errors="replace")

    def post_json(self, url: str, obj: dict[str, Any]) -> Any:
        payload = json.dumps(obj).encode("utf-8")
        _, body = self._request(
            url,
            method="POST",
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            body=payload,
            expected_statuses=(200,),
        )
        return json.loads(body.decode("utf-8", errors="replace"))


def parse_args() -> CrawlConfig:
    parser = argparse.ArgumentParser(description="Crawl public ClawHub skill data into JSONL.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--limit", type=int, default=None, help="Only crawl the first N skills.")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument(
        "--requests-per-second",
        type=float,
        default=DEFAULT_REQUESTS_PER_SECOND,
        help="Global HTTP request rate limit across all worker threads. Set <=0 to disable.",
    )
    parser.add_argument("--comments-limit", type=int, default=DEFAULT_COMMENTS_LIMIT)
    parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fetch-comments", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fetch-files", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fetch-scan", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fetch-moderation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verbose", action="store_true")
    ns = parser.parse_args()
    return CrawlConfig(
        output=Path(ns.output),
        limit=ns.limit,
        max_workers=max(1, ns.max_workers),
        page_size=max(1, min(200, ns.page_size)),
        requests_per_second=max(0.0, float(ns.requests_per_second)),
        comments_limit=max(1, ns.comments_limit),
        max_file_bytes=max(1, ns.max_file_bytes),
        fetch_comments=ns.fetch_comments,
        fetch_files=ns.fetch_files,
        fetch_scan=ns.fetch_scan,
        fetch_moderation=ns.fetch_moderation,
        resume=ns.resume,
        verbose=ns.verbose,
    )


def eprint(*parts: Any) -> None:
    print(*parts, file=sys.stderr, flush=True)


def load_existing_slugs(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            slug = item.get("slug")
            if isinstance(slug, str):
                done.add(slug)
    return done


def json_write_line(handle: Any, item: dict[str, Any]) -> None:
    handle.write(json.dumps(item, ensure_ascii=False))
    handle.write("\n")
    handle.flush()


def strip_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [strip_none(v) for v in value]
    return value


def convex_query(client: HttpClient, path: str, args: dict[str, Any]) -> Any:
    payload = {
        "path": path,
        "format": "convex_encoded_json",
        "args": [strip_none(args)],
    }
    response = client.post_json(CONVEX_QUERY_URL, payload)
    if response.get("status") != "success":
        raise RuntimeError(f"Convex query failed for {path}: {response}")
    return response.get("value")


def enumerate_public_slugs(client: HttpClient, config: CrawlConfig) -> list[str]:
    slugs: list[str] = []
    cursor: str | None = None
    page_count = 0
    while True:
        page_count += 1
        value = convex_query(
            client,
            "skills:listPublicPageV4",
            {
                "cursor": cursor,
                "numItems": config.page_size,
                "sort": "updated",
                "dir": "desc",
            },
        )
        page = value.get("page") or []
        for item in page:
            skill = item.get("skill") or {}
            slug = skill.get("slug")
            if isinstance(slug, str):
                slugs.append(slug)
                if config.limit is not None and len(slugs) >= config.limit:
                    return slugs
        if not value.get("hasMore"):
            break
        cursor = value.get("nextCursor")
        if not cursor:
            break
        if config.verbose and page_count % 20 == 0:
            eprint(f"[index] enumerated {len(slugs)} skills so far")
    return slugs


def is_text_like_file(file_meta: dict[str, Any]) -> bool:
    content_type = str(file_meta.get("contentType") or "")
    if content_type.startswith("text/"):
        return True
    path = str(file_meta.get("path") or "")
    suffix = Path(path).suffix.lower()
    return suffix in TEXT_EXTENSIONS


def build_risk_summary(scan: dict[str, Any] | None, moderation: dict[str, Any] | None) -> dict[str, Any]:
    risk: dict[str, Any] = {
        "label": None,
        "reason_codes": [],
        "source": None,
        "is_suspicious": False,
        "is_malware_blocked": False,
        "has_warnings": False,
    }

    moderation_payload = (moderation or {}).get("moderation")
    if isinstance(moderation_payload, dict):
        risk["label"] = moderation_payload.get("verdict")
        risk["reason_codes"] = moderation_payload.get("reasonCodes") or []
        risk["source"] = "moderation"
        risk["is_suspicious"] = bool(moderation_payload.get("isSuspicious"))
        risk["is_malware_blocked"] = bool(moderation_payload.get("isMalwareBlocked"))
        return risk

    security = (scan or {}).get("security")
    if isinstance(security, dict):
        risk["label"] = security.get("status")
        risk["source"] = "scan.security"
        risk["has_warnings"] = bool(security.get("hasWarnings"))

    return risk


def file_path_sort_key(path: str) -> tuple[int, str]:
    return (path.count("/"), path)


def collect_directory_paths(paths: list[str]) -> list[str]:
    directories: set[str] = set()
    for raw_path in paths:
        current = Path(raw_path).parent
        while str(current) not in {"", "."}:
            directories.add(current.as_posix())
            current = current.parent
    return sorted(directories, key=file_path_sort_key)


def select_primary_doc(latest_files: list[dict[str, Any]]) -> dict[str, Any] | None:
    by_path = {str(item.get("path") or ""): item for item in latest_files}
    for candidate in PRIMARY_DOC_CANDIDATES:
        item = by_path.get(candidate)
        if item and item.get("content"):
            return item
    for item in latest_files:
        if item.get("content"):
            return item
    return None


def extract_comment_bodies(comments: list[dict[str, Any]]) -> list[str]:
    bodies: list[str] = []
    for item in comments:
        comment = item.get("comment") or {}
        body = comment.get("body")
        if isinstance(body, str) and body.strip():
            bodies.append(body.strip())
    return bodies


def summarize_effectiveness(record: dict[str, Any], content_summary: dict[str, Any]) -> dict[str, Any]:
    detail = record.get("detail") or {}
    skill = detail.get("skill") or {}
    stats = skill.get("stats") or {}
    latest_version_detail = record.get("latest_version_detail") or {}
    version = latest_version_detail.get("version") or {}
    risk = record.get("risk") or {}
    errors = record.get("errors") or []

    file_count = len(content_summary["file_manifest"])
    content_file_count = sum(1 for item in content_summary["file_manifest"] if item["has_content"])
    downloads = int(stats.get("downloads") or 0)
    stars = int(stats.get("stars") or 0)
    comments_count = int(stats.get("comments") or len(record.get("comments") or []))
    version_count = int(stats.get("versions") or 0)

    score = 0
    signals: list[str] = []

    if content_summary["has_primary_doc"]:
        score += 25
        signals.append("has_primary_doc")
    else:
        signals.append("missing_primary_doc")

    if content_summary["has_any_text_content"]:
        score += 15
        signals.append("has_text_content")
    else:
        signals.append("missing_text_content")

    if content_summary["has_code_files"]:
        score += 10
        signals.append("has_code_files")

    if content_summary["has_examples"]:
        score += 10
        signals.append("has_examples")

    if isinstance(version.get("changelog"), str) and version["changelog"].strip():
        score += 5
        signals.append("has_changelog")

    if file_count > 0:
        score += 5
        signals.append("has_file_manifest")

    if file_count >= 3:
        score += 5
        signals.append("multiple_files")

    if downloads > 0:
        score += 10
        signals.append("has_downloads")

    if downloads >= 50:
        score += 5
        signals.append("downloads_gte_50")

    if comments_count > 0:
        score += 5
        signals.append("has_comments")

    if stars > 0:
        score += 5
        signals.append("has_stars")

    if version_count >= 2:
        score += 5
        signals.append("multiple_versions")

    if not errors:
        score += 10
        signals.append("no_fetch_errors")
    else:
        signals.append("has_fetch_errors")

    if risk.get("label") == "clean":
        score += 10
        signals.append("risk_clean")
    if risk.get("has_warnings"):
        score -= 5
        signals.append("risk_warnings")
    if risk.get("is_suspicious"):
        score -= 10
        signals.append("risk_suspicious")
    if risk.get("is_malware_blocked"):
        score -= 25
        signals.append("risk_malware_blocked")

    score = max(0, min(100, score))
    if score >= 70:
        label = "high"
    elif score >= 40:
        label = "medium"
    else:
        label = "low"

    summary_parts: list[str] = []
    if content_summary["has_primary_doc"]:
        summary_parts.append("has primary documentation")
    if content_summary["has_any_text_content"]:
        summary_parts.append("includes text content")
    if content_summary["has_code_files"]:
        summary_parts.append("contains executable or source-like files")
    if downloads > 0:
        summary_parts.append(f"has {downloads} downloads")
    if errors:
        summary_parts.append(f"encountered {len(errors)} fetch errors")
    if risk.get("is_suspicious"):
        summary_parts.append("was marked suspicious by moderation signals")
    elif risk.get("label"):
        summary_parts.append(f"risk label is {risk['label']}")

    return {
        "label": label,
        "score": score,
        "summary": "; ".join(summary_parts) if summary_parts else "insufficient public signals",
        "signals": signals,
        "downloads": downloads,
        "stars": stars,
        "comments": comments_count,
        "version_count": version_count,
        "file_count": file_count,
        "content_file_count": content_file_count,
        "content_coverage": round(content_file_count / file_count, 4) if file_count else 0.0,
    }


def build_normalized_record(record: dict[str, Any]) -> dict[str, Any]:
    detail = record.get("detail") or {}
    skill = detail.get("skill") or {}
    owner = detail.get("owner") or {}
    latest_version_detail = record.get("latest_version_detail") or {}
    version = latest_version_detail.get("version") or {}
    latest_files = record.get("latest_files") or []
    comments = record.get("comments") or []
    scan = record.get("scan") or {}
    security = scan.get("security") or {}
    scan_moderation = scan.get("moderation") or {}
    llm_scanner = ((security.get("scanners") or {}).get("llm") or {})
    static_scan = (detail.get("latestVersion") or {}).get("staticScan") or {}
    risk = record.get("risk") or build_risk_summary(None, None)

    file_manifest: list[dict[str, Any]] = []
    file_paths: list[str] = []
    has_code_files = False
    has_examples = False
    for item in latest_files:
        path = str(item.get("path") or "")
        suffix = Path(path).suffix.lower()
        has_content = isinstance(item.get("content"), str) and bool(item["content"].strip())
        if path:
            file_paths.append(path)
            lowered = path.lower()
            if any(token in lowered for token in ("example", "examples", "sample", "samples", "demo")):
                has_examples = True
            if suffix in CODE_EXTENSIONS:
                has_code_files = True
        file_manifest.append(
            {
                "path": path,
                "size": item.get("size"),
                "content_type": item.get("content_type"),
                "has_content": has_content,
                "skip_reason": item.get("skip_reason"),
            }
        )

    primary_doc = select_primary_doc(latest_files)
    comment_bodies = extract_comment_bodies(comments)
    content_summary = {
        "title": skill.get("displayName"),
        "summary": skill.get("summary"),
        "tags": skill.get("tags") or [],
        "changelog": version.get("changelog"),
        "directories": collect_directory_paths(file_paths),
        "file_manifest": file_manifest,
        "has_primary_doc": primary_doc is not None,
        "has_any_text_content": any(item["has_content"] for item in file_manifest),
        "has_code_files": has_code_files,
        "has_examples": has_examples,
        "primary_doc": {
            "path": primary_doc.get("path"),
            "content": primary_doc.get("content"),
            "size": primary_doc.get("size"),
        }
        if primary_doc
        else None,
        "comment_bodies": comment_bodies,
    }

    return {
        "schema_version": "clawhub_skill_ml_v1",
        "identity": {
            "slug": record.get("slug"),
            "requested_slug": detail.get("requestedSlug"),
            "resolved_slug": detail.get("resolvedSlug"),
            "skill_id": skill.get("_id"),
            "owner_user_id": skill.get("ownerUserId"),
            "owner_handle": owner.get("handle"),
            "owner_display_name": owner.get("displayName") or owner.get("name"),
            "latest_version": version.get("version"),
        },
        "metadata": {
            "display_name": skill.get("displayName"),
            "summary": skill.get("summary"),
            "tags": skill.get("tags") or [],
            "created_at": skill.get("createdAt"),
            "updated_at": skill.get("updatedAt"),
            "license": version.get("license") or ((detail.get("latestVersion") or {}).get("parsed") or {}).get("license"),
            "stats": skill.get("stats") or {},
        },
        "content": content_summary,
        "risk": {
            "label": risk.get("label"),
            "source": risk.get("source"),
            "reason_codes": risk.get("reason_codes") or [],
            "has_warnings": bool(risk.get("has_warnings")),
            "is_suspicious": bool(risk.get("is_suspicious")),
            "is_malware_blocked": bool(risk.get("is_malware_blocked")),
            "scan_status": security.get("status"),
            "scan_has_result": bool(security.get("hasScanResult")),
            "llm_verdict": llm_scanner.get("verdict"),
            "llm_confidence": llm_scanner.get("confidence"),
            "static_scan_status": static_scan.get("status"),
            "moderation_status": {
                "matches_requested_version": scan_moderation.get("matchesRequestedVersion"),
                "is_pending_scan": scan_moderation.get("isPendingScan"),
                "is_hidden_by_mod": scan_moderation.get("isHiddenByMod"),
                "is_removed": scan_moderation.get("isRemoved"),
            }
            if isinstance(scan_moderation, dict)
            else None,
            "errors": record.get("errors") or [],
        },
        "effectiveness": summarize_effectiveness(record, content_summary),
    }


def fetch_latest_files(
    client: HttpClient,
    slug: str,
    version: str,
    files: list[dict[str, Any]],
    max_file_bytes: int,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for file_meta in files:
        entry = {
            "path": file_meta.get("path"),
            "size": file_meta.get("size"),
            "sha256": file_meta.get("sha256"),
            "content_type": file_meta.get("contentType"),
            "content": None,
            "skipped": False,
            "skip_reason": None,
        }
        path = str(file_meta.get("path") or "")
        size = int(file_meta.get("size") or 0)
        if not is_text_like_file(file_meta):
            entry["skipped"] = True
            entry["skip_reason"] = "non_text_file"
            collected.append(entry)
            continue
        if size > max_file_bytes:
            entry["skipped"] = True
            entry["skip_reason"] = f"file_too_large>{max_file_bytes}"
            collected.append(entry)
            continue
        url = (
            f"{HTTP_API_BASE}/skills/{parse.quote(slug, safe='')}/file?"
            f"path={parse.quote(path, safe='')}&version={parse.quote(version, safe='')}"
        )
        try:
            _, text = client.get_text(url, expected_statuses=(200,))
            entry["content"] = text
        except Exception as exc:  # noqa: BLE001
            entry["skipped"] = True
            entry["skip_reason"] = f"fetch_failed:{exc}"
        collected.append(entry)
    return collected


def fetch_skill_record(client: HttpClient, slug: str, config: CrawlConfig) -> dict[str, Any]:
    record: dict[str, Any] = {
        "slug": slug,
        "fetched_at": int(time.time()),
        "detail": None,
        "comments": [],
        "latest_version_detail": None,
        "latest_files": [],
        "scan": None,
        "moderation": None,
        "risk": None,
        "errors": [],
    }

    try:
        detail = convex_query(client, "skills:getBySlug", {"slug": slug})
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(f"detail_query_failed:{exc}")
        record["risk"] = build_risk_summary(None, None)
        return record

    record["detail"] = detail
    if not isinstance(detail, dict):
        record["errors"].append("detail_missing")
        record["risk"] = build_risk_summary(None, None)
        return record

    skill = detail.get("skill") or {}
    skill_id = skill.get("_id")
    latest_version = (detail.get("latestVersion") or {}).get("version")

    if config.fetch_comments and isinstance(skill_id, str):
        try:
            comments = convex_query(
                client,
                "comments:listBySkill",
                {"skillId": skill_id, "limit": config.comments_limit},
            )
            if isinstance(comments, list):
                record["comments"] = comments
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(f"comments_query_failed:{exc}")

    if isinstance(latest_version, str):
        version_url = (
            f"{HTTP_API_BASE}/skills/{parse.quote(slug, safe='')}/versions/"
            f"{parse.quote(latest_version, safe='')}"
        )
        try:
            _, version_detail = client.get_json(version_url, expected_statuses=(200,))
            record["latest_version_detail"] = version_detail
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(f"latest_version_detail_failed:{exc}")

        if config.fetch_files and isinstance(record["latest_version_detail"], dict):
            version_payload = record["latest_version_detail"].get("version") or {}
            files = version_payload.get("files") or []
            if isinstance(files, list):
                try:
                    record["latest_files"] = fetch_latest_files(
                        client=client,
                        slug=slug,
                        version=latest_version,
                        files=files,
                        max_file_bytes=config.max_file_bytes,
                    )
                except Exception as exc:  # noqa: BLE001
                    record["errors"].append(f"latest_files_failed:{exc}")

    if config.fetch_scan:
        scan_url = f"{HTTP_API_BASE}/skills/{parse.quote(slug, safe='')}/scan"
        try:
            _, scan = client.get_json(scan_url, expected_statuses=(200,))
            record["scan"] = scan
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(f"scan_failed:{exc}")

    if config.fetch_moderation:
        moderation_url = f"{HTTP_API_BASE}/skills/{parse.quote(slug, safe='')}/moderation"
        try:
            status, text = client.get_text(moderation_url, expected_statuses=(200, 404))
            if status == 200:
                record["moderation"] = json.loads(text)
            else:
                record["moderation"] = {
                    "available": False,
                    "status": status,
                    "message": text.strip(),
                }
        except HttpError as exc:
            if exc.status == 404:
                record["moderation"] = {
                    "available": False,
                    "status": 404,
                    "message": (exc.body or "").strip(),
                }
            else:
                record["errors"].append(f"moderation_failed:{exc}")
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(f"moderation_failed:{exc}")

    record["risk"] = build_risk_summary(record.get("scan"), record.get("moderation"))
    return record


def main() -> int:
    config = parse_args()
    config.output.parent.mkdir(parents=True, exist_ok=True)

    client = HttpClient(requests_per_second=config.requests_per_second)
    existing = load_existing_slugs(config.output) if config.resume else set()
    if existing:
        eprint(f"[resume] skipping {len(existing)} existing skills from {config.output}")

    slugs = enumerate_public_slugs(client, config)
    target_slugs = [slug for slug in slugs if slug not in existing]
    eprint(f"[crawl] enumerated={len(slugs)} pending={len(target_slugs)}")

    started = time.time()
    completed = 0
    with config.output.open("a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
            futures = {pool.submit(fetch_skill_record, client, slug, config): slug for slug in target_slugs}
            for future in as_completed(futures):
                slug = futures[future]
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001
                    record = {
                        "slug": slug,
                        "fetched_at": int(time.time()),
                        "detail": None,
                        "comments": [],
                        "latest_version_detail": None,
                        "latest_files": [],
                        "scan": None,
                        "moderation": None,
                        "risk": build_risk_summary(None, None),
                        "errors": [f"worker_failed:{exc}"],
                    }
                record["normalized"] = build_normalized_record(record)
                json_write_line(out, record)
                completed += 1
                if completed % 50 == 0 or completed == len(target_slugs):
                    elapsed = time.time() - started
                    rate = completed / elapsed if elapsed > 0 else 0.0
                    eprint(
                        f"[crawl] completed={completed}/{len(target_slugs)} "
                        f"elapsed={elapsed:.1f}s rate={rate:.2f} skills/s"
                    )

    elapsed = time.time() - started
    eprint(f"[done] wrote {len(target_slugs)} records to {config.output} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
